"""Local care API for synthetic data. Run with one worker."""
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot")
sessions = {}


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Order(Input):
    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C[0-9]{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: str
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: str
    weather: str
    items_count: int = Field(gt=0)
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(gt=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool


class Ticket(Input):
    text: str = Field(min_length=1, max_length=2000)


class Ask(Input):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    load_model("v2")
    return {"status": "ok", "model_version": "v2"}


@app.post("/predict-risk")
def risk(order: Order):
    try:
        p = predict_one(order.model_dump(mode="json"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"probability": p, "threshold": RISK_THRESHOLD, "flagged": p >= RISK_THRESHOLD}


@app.post("/triage")
def triage(ticket: Ticket):
    try:
        category, confidence = classify_ticket(ticket.text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(request: Ask):
    result = run_agent(request.message, sessions.setdefault(request.session_id, Memory()))
    return {"answer": result["answer"], "trace": result["trace"]}
