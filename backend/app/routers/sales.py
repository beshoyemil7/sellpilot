
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func

from datetime import date, timedelta

from app.database import get_db
from app.models.order import Order
from app.models.order_item import OrderItem
from app.services.sales_service import forecast_sales as run_sales_forecast

router = APIRouter(prefix="/sales", tags=["Sales"])


# Get Daily Sales
@router.get("/daily")
def get_daily_sales(
    days: int = Query(default=3650, ge=1, le=3650),
    db: Session = Depends(get_db)
):
    results = (
        db.query(
            func.date(Order.created_at).label("date"),
            func.sum(Order.total_amount).label("revenue"),
            func.count(Order.id).label("orders")
        )
        .filter(Order.created_at.isnot(None))
        .group_by(func.date(Order.created_at))
        .all()
    )

    if not results:
        return []

    # SQLite returns text and PostgreSQL returns dates
    by_day = {date.fromisoformat(str(r.date)): r for r in results}
    last = max(by_day)
    # The window ends at the newest sale, not today: the data is historical
    start = max(min(by_day), last - timedelta(days=days - 1))

    output = []
    day = start
    while day <= last:
        row = by_day.get(day)
        revenue = float(row.revenue or 0) if row else 0.0
        output.append({"date": day.isoformat(), "sales": revenue, "revenue": revenue,
                       "orders": row.orders if row else 0})
        day += timedelta(days=1)

    return output


# Get Sales Summary
@router.get("/summary")
def get_sales_summary(db: Session = Depends(get_db)):

    total_revenue = db.query(
        func.sum(Order.total_amount)
    ).scalar() or 0

    total_orders = db.query(
        func.count(Order.id)
    ).scalar() or 0

    average_order_value = (
        total_revenue / total_orders if total_orders > 0 else 0
    )

    return {
        "total_revenue": float(total_revenue),
        "total_orders": total_orders,
        "average_order_value": float(average_order_value)
    }


# Get Sales Forecast
@router.get("/forecast")
def forecast_sales_endpoint(
    days: int = Query(default=14, ge=1, le=90),
    db: Session = Depends(get_db)
):
    try:
        result = run_sales_forecast(db, days)

        forecast = result["forecast"]

        return [
            {
                "date": item["date"],
                "sales": float(item["predicted_sales"])
            }
            for item in forecast
        ]

    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Sales forecasting error: {str(e)}"
        )

@router.get("/top-states")
def get_top_states(db: Session = Depends(get_db)):
    # "state" holds the country in this dataset
    total = func.sum(Order.total_amount)
    rows = db.query(Order.state, total).group_by(Order.state).order_by(total.desc()).limit(8).all()
    return [{"name": name or "Unknown", "sales": float(value or 0)} for name, value in rows]


@router.get("/top-categories")
def get_top_categories(db: Session = Depends(get_db)):
    # The dataset has no categories, so this ranks products
    total = func.sum(OrderItem.quantity * OrderItem.unit_price)
    rows = (
        db.query(func.max(OrderItem.description), total)
        .group_by(OrderItem.product_code)
        .order_by(total.desc())
        .limit(8)
        .all()
    )
    return [{"name": name, "sales": float(value or 0)} for name, value in rows]
