"""Rebuilt pricing service: batched scikit-learn scoring behind FastAPI.

Same request/response contract as naive_pricing_service.py, one model call per
request instead of 18 per item.
"""
import collections
import hashlib
import json
import logging
import os
import pathlib
import time
import uuid
import warnings

from fastapi import FastAPI, Request
import joblib
import numpy as np
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, REGISTRY,
    generate_latest, multiprocess,
)
from pydantic import BaseModel, Field, ValidationError
from starlette.requests import ClientDisconnect

MARKUP_MIN, MARKUP_MAX, MARKUP_STEPS = 0.08, 0.25, 18
GRID = np.linspace(MARKUP_MIN, MARKUP_MAX, MARKUP_STEPS)
MODEL_PATH = "pricing_model.pkl"
MAX_ITEMS = 2000

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("pricing")

# The scaler was fitted on a DataFrame; every ndarray call would warn otherwise.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

SAVED = joblib.load(MODEL_PATH)
MODEL, SCALER = SAVED["model"], SAVED["scaler"]
COL = {name: i for i, name in enumerate(SAVED["feature_columns"])}
# The expectation a retrained artifact with different features must fail against.
# Order is never assumed: everything else fills by COL.
assert set(COL) == {"star_rating", "lead_time_days", "is_mobile", "is_returning",
                    "markup_shown"}, f"feature_columns are not {COL}"
MODEL_SHA = hashlib.sha256(pathlib.Path(MODEL_PATH).read_bytes()).hexdigest()[:12]


LATENCY = Histogram("pricing_request_seconds", "Handler time, excluding queue and network.",
                    buckets=(.001, .002, .005, .01, .02, .04, .08, .16, .32, 1.0))
REQUESTS = Counter("pricing_requests_total", "Requests by outcome.", ["outcome"])
ITEMS = Counter("pricing_items_total", "Items priced.")
MARKUPS = Counter("pricing_markup_total", "Chosen markups.", ["markup"])


class Item(BaseModel):
    inventory_id: str = Field(min_length=1, max_length=128)
    star_rating: float = Field(strict=True, allow_inf_nan=False)
    base_fare_usd: float = Field(strict=True, gt=0, lt=1e7, allow_inf_nan=False)


class Context(BaseModel):
    device_type: str
    user_segment: str
    lead_time_days: float = Field(strict=True, ge=0, allow_inf_nan=False)


class PriceRequest(BaseModel):
    context: Context
    items: list[Item] = Field(max_length=MAX_ITEMS)


def feature_matrix(stars, context: Context, markups):
    """Model input rows, filled by the artifact's own column order.

    The one place features are laid out: price_items and the optimizer comparison
    both score through this, so the two cannot drift apart.
    """
    stars, markups = np.broadcast_arrays(stars, markups)
    X = np.empty((stars.size, len(COL)))
    X[:, COL["star_rating"]] = stars
    X[:, COL["lead_time_days"]] = context.lead_time_days
    X[:, COL["is_mobile"]] = context.device_type == "mobile"
    X[:, COL["is_returning"]] = context.user_segment == "returning_user"
    X[:, COL["markup_shown"]] = markups
    return X


def price_items(context: Context, items: list[Item]) -> list[dict]:
    """Revenue-maximizing markup per item. One predict_proba for the whole request."""
    n = len(items)
    if n == 0:
        return []
    stars = np.array([i.star_rating for i in items], float)
    fares = np.array([i.base_fare_usd for i in items], float)
    uniq, inv = np.unique(stars, return_inverse=True)
    k = len(uniq)

    X = feature_matrix(np.repeat(uniq, MARKUP_STEPS), context, np.tile(GRID, k))
    p = MODEL.predict_proba(SCALER.transform(X))[:, 1].reshape(k, MARKUP_STEPS)
    rev = p[inv] * fares[:, None] * GRID  # (p * fare) * markup, same order as naive
    if not np.isfinite(rev).all():
        # A NaN price is worse than no price: refuse rather than serve one.
        raise ValueError(f"non-finite revenue for {n} items")

    best = rev.argmax(axis=1)  # first maximum, matching the naive strict > update
    markup = GRID[best].tolist()
    price = np.round(fares * (1 + GRID[best]), 2).tolist()
    expected = np.round(rev[np.arange(n), best], 4).tolist()
    return [
        {"inventory_id": it.inventory_id, "markup": m, "price_usd": pr, "expected_revenue": er}
        for it, m, pr, er in zip(items, markup, price, expected)
    ]


# Keep this block last in the file: Task 2 appends the FastAPI app below it.
_WARM = price_items(
    Context(device_type="mobile", user_segment="returning_user", lead_time_days=5),
    [Item(inventory_id="warmup", star_rating=4, base_fare_usd=100)],
)[0]["markup"]
assert MARKUP_MIN <= _WARM <= MARKUP_MAX, _WARM
log.info(json.dumps({
    "event": "startup", "model_sha256": MODEL_SHA, "features": list(SAVED["feature_columns"]),
    "coef": MODEL.coef_[0].tolist(), "intercept": float(MODEL.intercept_[0]),
    "grid_points": MARKUP_STEPS, "pid": os.getpid(),
}))


app = FastAPI()


def finalize(resp, rid, t0, outcome, prices=(), distinct=0):
    """The one place a request is accounted for: metrics, log line, request id."""
    dt = time.perf_counter() - t0
    LATENCY.observe(dt)
    REQUESTS.labels(outcome).inc()
    if prices:
        ITEMS.inc(len(prices))
        # one label lookup per distinct markup, not per item: a 250-item response
        # shares a handful of values and instrumentation must not become the hot path.
        for m, c in collections.Counter(p["markup"] for p in prices).items():
            MARKUPS.labels(f"{m:.4f}").inc(c)  # %.2f would fold a finer grid onto shared labels
    resp.headers["x-request-id"] = rid
    log.info(json.dumps({
        "event": "request", "request_id": rid, "status": resp.status_code, "outcome": outcome,
        "items": len(prices), "distinct_stars": distinct, "duration_ms": round(dt * 1000, 3),
        "pid": os.getpid(),
    }))
    return resp


@app.get("/")
async def health():
    """What this worker actually loaded. Not a claim about any other worker."""
    return {"status": "ok", "model_sha256": MODEL_SHA, "features": list(SAVED["feature_columns"]),
            "grid_points": MARKUP_STEPS, "pid": os.getpid()}


@app.get("/metrics")
async def metrics():
    # With `uvicorn --workers N` on one port a scrape lands on an arbitrary worker, so
    # multiprocess mode is what makes the numbers whole-service rather than per-worker.
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    else:
        registry = REGISTRY
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


@app.post("/price")
async def price(request: Request):
    t0 = time.perf_counter()
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    try:
        body = await request.body()
    except ClientDisconnect:
        # The caller hit its own deadline and hung up. That is its degradation policy
        # working, not a server fault, so it gets its own outcome and no stack trace:
        # counting it as `error` would page the wrong team during an overload.
        return finalize(Response(status_code=499), rid, t0, "client_disconnect")
    try:
        parsed = PriceRequest.model_validate_json(body)
    except ValidationError as e:
        detail = e.errors(include_url=False, include_input=False)
        return finalize(JSONResponse({"detail": detail}, 422), rid, t0, "invalid")

    # No server-side pricing fallback: a scoring failure raises and `unhandled` turns it
    # into a 500. Degradation is the caller's decision, made against its own deadline.
    prices = price_items(parsed.context, parsed.items)
    return finalize(JSONResponse({"prices": prices}), rid, t0, "ok", prices,
                    distinct=len({i.star_rating for i in parsed.items}))


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    """Every server-side failure lands here, as JSON rather than an HTML traceback.

    One line, no traceback: Starlette re-raises after this so uvicorn logs the stack once
    anyway, and a scoring outage is now the common 500 -- two tracebacks per failed request
    is log amplification exactly when it is least affordable.
    """
    REQUESTS.labels("error").inc()
    log.info(json.dumps({
        "event": "request", "request_id": request.headers.get("x-request-id"), "status": 500,
        "outcome": "error", "error": type(exc).__name__, "pid": os.getpid(),
    }))
    return JSONResponse({"detail": "internal error"}, 500)
