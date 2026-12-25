import json

from fastapi import APIRouter, HTTPException

from app.services.evaluation_store import EVALUATION_PATH

router = APIRouter(prefix="/evaluation", tags=["Model Evaluation"])


@router.get("/")
def get_evaluation():
    if not EVALUATION_PATH.is_file():
        raise HTTPException(503, "No results yet. Run: python -m scripts.setup_data <csv>")
    return json.loads(EVALUATION_PATH.read_text())
