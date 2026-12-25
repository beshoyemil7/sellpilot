
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.customer import Customer
from app.models.order import Order
from app.models.order_item import OrderItem

from app.schemas.prediction import PurchasePredictionRequest
from app.services.purchase_service import get_purchase_prediction

router = APIRouter(prefix="/predictions", tags=["Predictions"])


def customer_features_from_db(db: Session, customer_id: str):
    customer = db.query(Customer).filter(Customer.external_id == customer_id.strip()).first()
    if not customer:
        raise HTTPException(404, "Customer not found")

    frequency, monetary, last = db.query(
        func.count(Order.id), func.sum(Order.total_amount), func.max(Order.created_at)
    ).filter(Order.customer_id == customer.id).one()
    if not frequency:
        raise HTTPException(422, "This customer has no orders yet")

    quantity, diversity = db.query(
        func.sum(OrderItem.quantity), func.count(func.distinct(OrderItem.product_code))
    ).join(Order, Order.id == OrderItem.order_id).filter(Order.customer_id == customer.id).one()

    newest = db.query(func.max(Order.created_at)).scalar()
    return {
        "Recency": float((newest.date() - last.date()).days),
        "Frequency": float(frequency),
        "Monetary": float(monetary),
        "AvgOrderValue": float(monetary) / frequency,
        "TotalQuantity": float(quantity or 0),
        "ProductDiversity": float(diversity or 0),
    }


@router.post("/purchase")
def predict_purchase(request: PurchasePredictionRequest, db: Session = Depends(get_db)):

    feature_names = [
        "Recency",
        "Frequency",
        "Monetary",
        "AvgOrderValue",
        "TotalQuantity",
        "ProductDiversity"
    ]

    features = customer_features_from_db(db, request.customer_id) if request.customer_id else {}

    for name in [] if features else feature_names:
        value = getattr(request, name)

        if value is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Missing feature: {name}. "
                    "The purchase model requires all six features."
                )
            )

        features[name] = float(value)

    try:
        result = get_purchase_prediction(features)

        probability = float(result["probability"])
        predicted_class = int(result["predicted_class"])
        threshold = float(result["threshold"])

        return {
            "probability": probability,
            "predicted_class": predicted_class,
            "threshold": threshold,
            "willPurchase": predicted_class == 1
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
