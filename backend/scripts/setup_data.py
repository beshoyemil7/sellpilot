"""One command: load Online Retail II into the database, build segments and train both models.

    python -m scripts.setup_data path/to/online_retail_II.csv [--reset]
"""
import argparse
import copy
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sqlalchemy import insert, select

from app.database import Base, engine
from app.ml.purchase_model.src.feature_engineering import FEATURE_COLUMNS
from app.ml.purchase_model.src.model import CustomerPurchaseMLP
from app.ml.purchase_model.src.train import ARTIFACT_DIR, select_threshold
from app.models.customer import Customer
from app.models.customer_segment import CustomerSegment
from app.models.order import Order
from app.models.order_item import OrderItem
from app.services.sales_service import (CONFIG_PATH, MODEL_PATH, SalesForecastingModel,
                                        calendar_features)
from app.services.evaluation_store import EVALUATION_PATH
from scripts.etl import build_orders, customer_features, labelled_snapshot, load_lines

SEED = 42


def fit(model, loss_fn, x, y, x_val, y_val, lr, batch, epochs=200, patience=20):
    """Adam with early stopping on validation loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, wait, train_at_best = float("inf"), None, 0, 0.0
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(x_val), y_val).item()
        if val < best:
            best, best_state, wait, train_at_best = val, copy.deepcopy(model.state_dict()), 0, total / len(x)
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return train_at_best, best


def fit_label(train_loss, val_loss):
    return "overfitting" if val_loss > train_loss * 1.25 else "ok"


def load_database(lines, orders, reset):
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with engine.begin() as con:
        if con.execute(select(Order.id).limit(1)).first():
            raise SystemExit("The database already has orders. Re-run with --reset to erase and reload it.")

        people = orders.dropna(subset=["customer"]).sort_values("date").groupby("customer")["country"].last()
        ids = {code: i for i, code in enumerate(people.index, start=1)}
        con.execute(insert(Customer), [
            {"id": ids[c], "external_id": str(c), "name": f"Customer {c}", "state": country}
            for c, country in people.items()])

        order_ids = {inv: i for i, inv in enumerate(orders["invoice"], start=1)}
        con.execute(insert(Order), [
            {"id": order_ids[r.invoice], "customer_id": None if pd.isna(r.customer) else ids[r.customer],
             "total_amount": float(r.total), "status": "completed", "state": r.country,
             "items_count": int(r.items), "created_at": r.date.to_pydatetime()}
            for r in orders.itertuples()])

        for start in range(0, len(lines), 50_000):
            con.execute(insert(OrderItem), [
                {"order_id": order_ids[r.invoice], "product_code": r.code,
                 "description": r.description if isinstance(r.description, str) else r.code,
                 "quantity": int(r.quantity), "unit_price": float(r.price)}
                for r in lines.iloc[start:start + 50_000].itertuples()])

        # Explicit ids do not advance PostgreSQL sequences.
        if engine.dialect.name == "postgresql":
            for table in ("customers", "orders"):
                con.exec_driver_sql(
                    f"SELECT setval(pg_get_serial_sequence('{table}','id'), (SELECT max(id) FROM {table}))")
    return ids


def build_segments(lines, ids):
    end = lines["date"].max().normalize() + pd.Timedelta(days=1)
    f = customer_features(lines, end)
    x = StandardScaler().fit_transform(np.log1p(f[["Recency", "Frequency", "Monetary"]].astype(float)))
    f["cluster"] = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit_predict(x)
    ranked = f.groupby("cluster")["Monetary"].mean().sort_values(ascending=False).index
    names = dict(zip(ranked, ["Champions", "Loyal", "Occasional", "Low value"]))
    with engine.begin() as con:
        con.execute(insert(CustomerSegment), [
            {"customer_id": ids[c], "cluster_id": int(k), "segment_name": names[k]}
            for c, k in f["cluster"].items()])


def train_sales(orders):
    daily = orders.set_index("date")["total"].resample("D").sum()
    daily = daily.iloc[:-1]  # the last day of the file is only half a day
    values = daily.to_numpy(dtype=np.float32)
    n = len(values) - 7
    a, b = int(n * 0.70), int(n * 0.85)
    mean, std = float(values[:a + 7].mean()), float(values[:a + 7].std())
    z = torch.tensor((values - mean) / std)
    x = torch.stack([torch.cat([z[i:i + 7], calendar_features(daily.index[i + 7].weekday(),
                                                             daily.index[i + 7].month - 1)])
                     for i in range(n)])
    y = z[7:].unsqueeze(1)

    def money_errors(pred, lo):
        err = pred - values[lo + 7:]
        mse = float(np.mean(err ** 2))
        return {"mae": float(np.abs(err).mean()), "mse": mse, "rmse": mse ** 0.5}

    runs = []
    for hidden in ((32, 32), (64, 32)):
        for lr in (0.001, 0.01):
            torch.manual_seed(SEED)
            model = SalesForecastingModel(11, hidden[0], hidden[1], 1)
            tl, vl = fit(model, torch.nn.MSELoss(), x[:a], y[:a], x[a:b], y[a:b], lr, 32)
            with torch.no_grad():
                pred = model(x[b:]).squeeze(1).numpy() * std + mean
            runs.append({"hidden": list(hidden), "lr": lr, "trainLoss": tl, "valLoss": vl,
                         "test": money_errors(pred, b), "model": model})
    best = min(runs, key=lambda r: r["valLoss"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best["model"].state_dict(), MODEL_PATH)
    torch.save({"num_inputs": 11, "num_hidden1": best["hidden"][0], "num_hidden2": best["hidden"][1],
                "window_size": 7, "sales_mean": mean, "sales_std": std}, CONFIG_PATH)

    # Baseline: same weekday last week (fairer than "same as yesterday" for a shop closed some days).
    baseline = money_errors(values[b:-7], b)
    return {
        "best": {"hidden": best["hidden"]}, "test": best["test"], "baseline": baseline,
        "improvementOverBaselinePct": (baseline["mae"] - best["test"]["mae"]) / baseline["mae"] * 100,
        "experiments": [{"hidden": "-".join(map(str, r["hidden"])), "lr": r["lr"], "trainLoss": r["trainLoss"],
                         "valLoss": r["valLoss"], "testMae": r["test"]["mae"],
                         "fit": fit_label(r["trainLoss"], r["valLoss"])} for r in runs],
    }


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p), "prAuc": average_precision_score(y, p)}


def train_purchase(lines):
    # Time-based split: train on older months, validate on the next one, test on the newest.
    end = lines["date"].max().normalize()
    snap = lambda days: labelled_snapshot(lines, end - pd.Timedelta(days=days))
    train = pd.concat([snap(d) for d in (90, 120, 150, 180)])
    val, test = snap(60), snap(30)

    scaler = StandardScaler().fit(train[FEATURE_COLUMNS].to_numpy(dtype=np.float64))
    x, xv, xt = (torch.tensor(scaler.transform(s[FEATURE_COLUMNS].to_numpy(dtype=np.float64)),
                              dtype=torch.float32) for s in (train, val, test))
    y, yv = (torch.tensor(s["target"].to_numpy(), dtype=torch.float32) for s in (train, val))
    y_val, y_test = val["target"].to_numpy(), test["target"].to_numpy()
    weight = (len(y) - y.sum()) / y.sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)

    runs = []
    for hidden in ((32, 16), (64, 32)):
        for lr in (0.001, 0.01):
            torch.manual_seed(SEED)
            model = CustomerPurchaseMLP(6, list(hidden))
            tl, vl = fit(model, loss_fn, x, y, xv, yv, lr, 512)
            with torch.no_grad():
                pv = torch.sigmoid(model(xv)).numpy()
                pt = torch.sigmoid(model(xt)).numpy()
            chosen = select_threshold(y_val, pv)
            runs.append({"hidden": list(hidden), "lr": lr, "trainLoss": tl, "valLoss": vl, "model": model,
                         "threshold": chosen["threshold"], "valF1": chosen["validation_f1"],
                         "valPrAuc": average_precision_score(y_val, pv), "test": metrics(y_test, pt, chosen["threshold"])})
    best = max(runs, key=lambda r: r["valPrAuc"])

    logistic = LogisticRegression(class_weight="balanced", max_iter=2000).fit(x.numpy(), y.numpy())
    lv = logistic.predict_proba(xv.numpy())[:, 1]
    lt = logistic.predict_proba(xt.numpy())[:, 1]
    log_test = metrics(y_test, lt, select_threshold(y_val, lv)["threshold"])

    # Same files and layout that src/predict.py loads.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": FEATURE_COLUMNS, "scaler": scaler}, ARTIFACT_DIR / "feature_scaler.joblib")
    model_config = {"hidden_sizes": best["hidden"], "dropout": 0.0}
    torch.save({"features": FEATURE_COLUMNS, "input_size": 6, "model_config": model_config,
                "state_dict": best["model"].state_dict()}, ARTIFACT_DIR / "customer_purchase_mlp.pt")
    (ARTIFACT_DIR / "training_config.json").write_text(json.dumps({
        "features": FEATURE_COLUMNS, "model_type": "mlp", "threshold": best["threshold"],
        "artifact": "Member3_Customer_Purchase_Prediction/models/customer_purchase_mlp.pt"}, indent=2))

    return {
        "best": {"hidden": best["hidden"]}, "test": best["test"], "logisticRegression": log_test,
        "positiveRate": float(y_test.mean()),
        "experiments": [{"hidden": "-".join(map(str, r["hidden"])), "lr": r["lr"], "trainLoss": r["trainLoss"],
                         "valLoss": r["valLoss"], "valF1": r["valF1"],
                         "fit": fit_label(r["trainLoss"], r["valLoss"])} for r in runs],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--reset", action="store_true", help="erase existing tables first")
    args = parser.parse_args()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("Cleaning data...")
    lines = load_lines(args.csv)
    orders = build_orders(lines)
    print(f"Loading {len(orders):,} orders into the database...")
    ids = load_database(lines, orders, args.reset)
    print("Segmenting customers...")
    build_segments(lines, ids)
    print("Training models...")
    report = {"forecasting": train_sales(orders), "purchase": train_purchase(lines), "plots": []}
    EVALUATION_PATH.write_text(json.dumps(report, indent=2, default=float))
    print("Done. Start the API with: uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
