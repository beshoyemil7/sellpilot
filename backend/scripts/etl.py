"""Clean Online Retail II into order lines, orders and customers (pandas only)."""
from collections import defaultdict

import pandas as pd

KEY = ["customer", "code", "quantity", "price"]


def load_lines(path):
    df = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str}).drop_duplicates()
    df = df.rename(columns={"Invoice": "invoice", "StockCode": "code", "Description": "description",
                            "Quantity": "quantity", "InvoiceDate": "date", "Price": "price",
                            "Customer ID": "customer", "Country": "country"})
    df["date"] = pd.to_datetime(df["date"])
    # Real products only: drops postage, fees, manual adjustments and test rows.
    df = df[df["code"].str.match(r"^\d{5}")].copy()
    df["customer"] = df["customer"].astype("Int64")

    cancelled = df["invoice"].str.startswith("C")
    sales = df[~cancelled & (df["quantity"] > 0) & (df["price"] > 0)]

    # Remove sales that were later cancelled exactly (same customer, product, quantity, price).
    open_sales = defaultdict(list)
    known = sales.dropna(subset=["customer"]).sort_values("date")
    for row in known[KEY + ["date"]].itertuples():
        open_sales[(row.customer, row.code, row.quantity, row.price)].append((row.date, row.Index))
    drop = []
    returns = df[cancelled].dropna(subset=["customer"]).sort_values("date")
    for row in returns[KEY + ["date"]].itertuples():
        stack = open_sales.get((row.customer, row.code, -row.quantity, row.price))
        if stack and stack[-1][0] <= row.date:
            drop.append(stack.pop()[1])
    sales = sales.drop(index=drop).copy()
    sales["value"] = sales["quantity"] * sales["price"]
    return sales


def build_orders(lines):
    return lines.groupby("invoice", as_index=False).agg(
        customer=("customer", "first"), country=("country", "first"), date=("date", "min"),
        total=("value", "sum"), items=("quantity", "sum"))


def customer_features(lines, cutoff):
    """The six model features from purchases strictly before the cutoff."""
    past = lines[(lines["date"] < cutoff) & lines["customer"].notna()]
    f = past.groupby("customer").agg(
        last=("date", "max"), Frequency=("invoice", "nunique"), Monetary=("value", "sum"),
        TotalQuantity=("quantity", "sum"), ProductDiversity=("code", "nunique"))
    f["Recency"] = (cutoff.normalize() - f["last"].dt.normalize()).dt.days.clip(lower=0)
    f["AvgOrderValue"] = f["Monetary"] / f["Frequency"]
    return f[["Recency", "Frequency", "Monetary", "AvgOrderValue", "TotalQuantity", "ProductDiversity"]]


def labelled_snapshot(lines, cutoff, horizon=30):
    f = customer_features(lines, cutoff)
    window = lines[(lines["date"] >= cutoff) & (lines["date"] < cutoff + pd.Timedelta(days=horizon))]
    f["target"] = f.index.isin(window["customer"].dropna().unique()).astype(int)
    return f
