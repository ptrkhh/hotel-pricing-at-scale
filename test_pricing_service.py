"""Equivalence and correctness tests against the unmodified naive service.

Run from the project root: the naive service loads pricing_model.pkl by relative path.
Contract (design section 1): markup and price_usd exactly, expected_revenue within 1e-4.
"""
import asyncio
import collections
import copy
import json
import logging
import os
import random
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import benchmark
import naive_pricing_service
import pricing_service as ps
from pricing_service import app

# pytest resets warning filters per test, so re-apply the scaler feature-name filter here
pytestmark = pytest.mark.filterwarnings("ignore:X does not have valid feature names")


_oracle = naive_pricing_service.app.test_client()


def naive_prices(payload: dict) -> list[dict]:
    """The oracle: the unmodified Flask service, compared on parsed JSON."""
    r = _oracle.post("/price", json=payload)
    assert r.status_code == 200, r.data
    return r.get_json()["prices"]


def assert_contract_equal(got: list[dict], want: list[dict]) -> None:
    assert [g["inventory_id"] for g in got] == [w["inventory_id"] for w in want]
    for g, w in zip(got, want):
        assert g["markup"] == w["markup"], g["inventory_id"]
        assert g["price_usd"] == w["price_usd"], g["inventory_id"]
        assert g["expected_revenue"] == pytest.approx(w["expected_revenue"], abs=1e-4), g["inventory_id"]


def priced(payload: dict) -> list[dict]:
    return ps.price_items(ps.Context(**payload["context"]), [ps.Item(**i) for i in payload["items"]])


def test_matches_naive_benchmark_payload():
    payload = benchmark.build_payload(250)
    assert_contract_equal(priced(payload), naive_prices(payload))


def test_matches_naive_random_contexts():
    rng = random.Random(0)
    contexts = [
        {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5},
        {"device_type": "desktop", "user_segment": "new_user", "lead_time_days": 0},
        {"device_type": "tablet", "user_segment": "returning_user", "lead_time_days": 21.5},
        {"device_type": "smart_fridge", "user_segment": "whatever", "lead_time_days": 90},
        # all-zero probabilities: every grid revenue underflows, first-tie wins
        {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 1_000_000},
    ]
    for ctx in contexts:
        items = [
            {
                "inventory_id": f"INV{i % 5:03d}",  # duplicate ids price independently
                "star_rating": rng.choice([1, 2, 3, 4, 5, 3.5, 4.7]),
                "base_fare_usd": rng.choice([1e-6, 0.01, round(rng.uniform(60, 250), 2), 9_999_999.0]),
            }
            for i in range(12)
        ]
        payload = {"context": ctx, "items": items}
        assert_contract_equal(priced(payload), naive_prices(payload))


def test_interior_optimum_is_found(monkeypatch):
    """Tripling the markup coefficient moves optima inside the range: 0.25 is computed, not assumed."""
    model = copy.deepcopy(ps.MODEL)
    model.coef_[0][ps.COL["markup_shown"]] *= 3
    monkeypatch.setattr(ps, "MODEL", model)

    ctx = {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5}
    items = [{"inventory_id": f"I{s}", "star_rating": s, "base_fare_usd": 100.0 + s} for s in (1, 2, 3, 4, 5)]
    got = priced({"context": ctx, "items": items})

    for g, item in zip(got, items):
        best_m, best_rev = None, -1.0
        for m in ps.GRID:
            row = {"star_rating": item["star_rating"], "lead_time_days": 5,
                   "is_mobile": 1, "is_returning": 1, "markup_shown": m}
            # order the oracle row by the artifact's own columns, the same by-name
            # filling price_items does through COL (step 4). A hard-coded order here
            # would silently pass only while the two orders happen to agree.
            x = [[row[c] for c in ps.SAVED["feature_columns"]]]
            rev = model.predict_proba(ps.SCALER.transform(x))[0][1] * item["base_fare_usd"] * m
            if rev > best_rev:
                best_m, best_rev = float(m), rev
        assert g["markup"] == best_m
        assert g["expected_revenue"] == pytest.approx(round(best_rev, 4), abs=1e-4)
    assert any(ps.MARKUP_MIN < g["markup"] < ps.MARKUP_MAX for g in got)


def test_rounding_boundary_regression():
    """I1 witness: the star-4 item lands ~2e-15 from 10.00005, so batching rounds it to
    10.0001 where the naive per-row path rounds to 10.0. Same markup, one unit in the
    last rounded place on the diagnostic field -- exactly what section 1 permits."""
    payload = {
        "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 0},
        "items": [{"inventory_id": f"I{s}", "star_rating": s, "base_fare_usd": 116.16615638600757}
                  for s in (1, 2, 3, 4, 5)],
    }
    oracle = [  # verified against the Flask service
        {"inventory_id": "I1", "markup": 0.25, "price_usd": 145.21, "expected_revenue": 4.6387},
        {"inventory_id": "I2", "markup": 0.25, "price_usd": 145.21, "expected_revenue": 6.1151},
        {"inventory_id": "I3", "markup": 0.25, "price_usd": 145.21, "expected_revenue": 7.9092},
        {"inventory_id": "I4", "markup": 0.25, "price_usd": 145.21, "expected_revenue": 10.0},
        {"inventory_id": "I5", "markup": 0.25, "price_usd": 145.21, "expected_revenue": 12.3213},
    ]
    assert naive_prices(payload) == oracle
    got = priced(payload)
    assert_contract_equal(got, oracle)
    assert got[3]["expected_revenue"] == 10.0001  # documented divergence


def test_price_rounding_matches_numpy():
    """price_usd uses numpy rounding. Python's round() disagrees at half-cent boundaries."""
    fares = [4898.46, 430.98, 2789.18]  # each lands on a .005 boundary at markup 0.25
    payload = {
        "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 30},
        "items": [{"inventory_id": f"F{i}", "star_rating": 4.0, "base_fare_usd": f}
                  for i, f in enumerate(fares)],
    }
    want = naive_prices(payload)
    assert [w["price_usd"] for w in want] == [6123.08, 538.72, 3486.48]
    # the trap: Python's round() would give these instead
    assert [round(f * 1.25, 2) for f in fares] == [6123.07, 538.73, 3486.47]
    assert_contract_equal(priced(payload), want)


client = TestClient(app)

CTX = '{"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5}'
ITEM = '{"inventory_id": "INV1", "star_rating": 4, "base_fare_usd": 150}'


def body(items, ctx=CTX):
    return ('{"context": %s, "items": %s}' % (ctx, items)).encode()


def post(raw):
    return client.post("/price", content=raw, headers={"content-type": "application/json"})


INVALID = [
    ("malformed_json", b"{not json"),
    ("missing_context", b'{"items": []}'),
    ("items_not_list", body('{"a": 1}')),
    ("fare_zero", body('[{"inventory_id":"A","star_rating":4,"base_fare_usd":0}]')),
    ("fare_string", body('[{"inventory_id":"A","star_rating":4,"base_fare_usd":"150"}]')),
    ("fare_bool", body('[{"inventory_id":"A","star_rating":4,"base_fare_usd":true}]')),
    ("fare_overflow", body('[{"inventory_id":"A","star_rating":4,"base_fare_usd":1e308}]')),
    ("star_nan", body('[{"inventory_id":"A","star_rating":NaN,"base_fare_usd":150}]')),
    ("lead_negative", body("[]", ctx=CTX.replace(": 5", ": -1"))),
    ("empty_id", body('[{"inventory_id":"","star_rating":4,"base_fare_usd":150}]')),
    ("too_many_items", body(json.dumps([json.loads(ITEM)] * (ps.MAX_ITEMS + 1)))),
]


@pytest.mark.parametrize("name,raw", INVALID, ids=[n for n, _ in INVALID])
def test_validation_422(name, raw):
    r = post(raw)
    assert r.status_code == 422, r.text
    assert r.json()["detail"]


def test_validation_422_detail_carries_the_item_index():
    """The README tells callers to debug from the loc path, so pin that it survives
    errors(include_url=False, include_input=False)."""
    good = '{"inventory_id":"A","star_rating":4,"base_fare_usd":150}'
    bad = '{"inventory_id":"B","star_rating":4,"base_fare_usd":0}'
    r = post(body(f"[{good},{bad}]"))
    assert r.status_code == 422, r.text
    assert r.json()["detail"][0]["loc"][:2] == ["items", 1]


def test_prices_valid_request():
    payload = {
        "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5},
        "items": [
            {"inventory_id": "INV1", "star_rating": 4, "base_fare_usd": 150.0},
            {"inventory_id": "INV2", "star_rating": 2, "base_fare_usd": 99.95},
        ],
    }
    r = client.post("/price", json=payload)
    assert r.status_code == 200
    assert_contract_equal(r.json()["prices"], naive_prices(payload))


def test_empty_items():
    r = client.post("/price", json={"context": json.loads(CTX), "items": []})
    assert r.status_code == 200 and r.json() == {"prices": []}


PAYLOAD = {
    "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5},
    "items": [
        {"inventory_id": "INV00001", "star_rating": 4, "base_fare_usd": 150.0},
        {"inventory_id": "INV00002", "star_rating": 2, "base_fare_usd": 60.55},
    ],
}


# raise_server_exceptions=False makes TestClient behave like a real server: return the
# 500 the exception handler produced instead of re-raising into the test.
quiet = TestClient(app, raise_server_exceptions=False)

def sample(name, **labels):
    """Counter/histogram value from the default registry, 0.0 when never incremented."""
    return REGISTRY.get_sample_value(name, labels or None) or 0.0


SCORING_FAILURES = [
    ("model_error", lambda X: (_ for _ in ()).throw(RuntimeError("model down"))),
    ("non_finite", lambda X: np.full((len(X), 2), np.nan)),
]


@pytest.mark.parametrize("name,predict", SCORING_FAILURES, ids=[n for n, _ in SCORING_FAILURES])
def test_scoring_failure_returns_500_and_prices_nothing(monkeypatch, name, predict):
    """No server-side default markup: a wrong price is worse than a missing one, and
    the caller has its own deadline-driven fallback. It must see the failure to use it,
    and the failure must be visible as `error` with nothing counted as priced."""
    before_outcome = sample("pricing_requests_total", outcome="error")
    before_items = sample("pricing_items_total")

    monkeypatch.setattr(ps.MODEL, "predict_proba", predict)
    r = quiet.post("/price", json=PAYLOAD)

    assert r.status_code == 500
    assert r.json() == {"detail": "internal error"}
    assert sample("pricing_requests_total", outcome="error") == before_outcome + 1
    assert sample("pricing_items_total") == before_items  # nothing priced, nothing counted


# --- observability -----------------------------------------------------------

def test_health_reports_the_artifact_this_worker_loaded():
    r = client.get("/")  # health lives at the root; there is no separate /health
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok"
    assert h["model_sha256"] == ps.MODEL_SHA
    # the order the matrix is actually filled in, not a hard-coded feature list
    assert h["features"] == list(ps.SAVED["feature_columns"])
    assert h["grid_points"] == ps.MARKUP_STEPS
    assert h["pid"] == os.getpid()


def test_metrics_endpoint_exposes_prometheus_text():
    client.post("/price", json=PAYLOAD)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert "pricing_requests_total" in body
    assert 'pricing_request_seconds_bucket{le="0.04"}' in body  # the p99 budget boundary


@pytest.mark.parametrize(
    "outcome,send",
    [
        ("ok", lambda: client.post("/price", json=PAYLOAD)),
        ("invalid", lambda: post(b"{not json")),
    ],
    ids=["ok", "invalid"],
)
def test_request_outcome_counter(outcome, send):
    before = sample("pricing_requests_total", outcome=outcome)
    send()
    assert sample("pricing_requests_total", outcome=outcome) == before + 1


def test_markup_counter_aggregates_per_response():
    """250 items share a handful of markups; the counter is bumped once per distinct value."""
    payload = benchmark.build_payload(250)
    prices = priced(payload)
    counts = collections.Counter(p["markup"] for p in prices)
    before = {m: sample("pricing_markup_total", markup=f"{m:.4f}") for m in counts}
    client.post("/price", json=payload)
    for m, c in counts.items():
        assert sample("pricing_markup_total", markup=f"{m:.4f}") == before[m] + c


def test_request_id_is_echoed_and_generated():
    r = client.post("/price", json=PAYLOAD, headers={"x-request-id": "abc123"})
    assert r.headers["x-request-id"] == "abc123"
    r = client.post("/price", json=PAYLOAD)
    assert r.headers["x-request-id"]


def test_request_log_line_is_json_with_the_debugging_fields(caplog):
    with caplog.at_level(logging.INFO, logger="pricing"):
        client.post("/price", json=benchmark.build_payload(250))
    line = json.loads(caplog.records[-1].getMessage())
    assert line["event"] == "request"
    assert (line["status"], line["outcome"], line["items"]) == (200, "ok", 250)
    assert line["distinct_stars"] == 4  # build_payload draws from [2, 3, 4, 5]
    assert line["duration_ms"] >= 0 and line["pid"] == os.getpid()
    assert line["request_id"]


def test_client_disconnect_is_not_counted_as_a_server_error():
    """A caller that hits its 30 ms deadline and hangs up is executing its own
    degradation policy. Observed 9 times in the overload runs: if that lands in
    `outcome="error"` with a stack trace, overload pages the wrong team and the
    logs fill up exactly when they are least affordable."""
    sent = []

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/price", "raw_path": b"/price", "query_string": b"",
        "root_path": "", "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 5001),
    }
    before_error = sample("pricing_requests_total", outcome="error")
    before_disconnect = sample("pricing_requests_total", outcome="client_disconnect")

    asyncio.run(app(scope, receive, send))

    assert sample("pricing_requests_total", outcome="error") == before_error
    assert sample("pricing_requests_total", outcome="client_disconnect") == before_disconnect + 1
    assert sent[0]["status"] == 499


def test_unhandled_error_returns_json_not_an_html_traceback(monkeypatch):
    """A 500 is fine; a 500 as an HTML traceback page is not -- the caller parses JSON."""
    def boom(*a, **k):
        raise MemoryError("out of memory")

    monkeypatch.setattr(ps.PriceRequest, "model_validate_json", boom)
    before = sample("pricing_requests_total", outcome="error")
    r = quiet.post("/price", json=PAYLOAD)
    assert r.status_code == 500
    assert r.json() == {"detail": "internal error"}
    assert sample("pricing_requests_total", outcome="error") == before + 1


# --- open-loop benchmark client ----------------------------------------------

def test_client_accepts_a_real_service_response():
    payload = benchmark.build_payload(250)
    data = client.post("/price", json=payload).json()
    assert benchmark.validate_prices(data, payload["items"]) is None


def test_client_prices_locally_when_the_server_500s(monkeypatch):
    """The whole degradation story after removing the server-side default markup: the
    server refuses, the caller sees http_500 inside its deadline and prices locally."""
    monkeypatch.setattr(ps.MODEL, "predict_proba", lambda X: (_ for _ in ()).throw(RuntimeError()))
    items, out = PAYLOAD["items"], []

    async def drive():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport) as ac:
            await benchmark.attempt(ac, "http://server/price", json.dumps(PAYLOAD).encode(),
                                    items, time.monotonic(), 5.0, 0.15, out)

    asyncio.run(drive())
    assert out[0][2] == "http_500"
    assert benchmark.validate_prices({"prices": benchmark.local_fallback(items, 0.15)},
                                     items) is None


def good_body(items):
    return {"prices": [{"inventory_id": i["inventory_id"], "markup": 0.25,
                        "price_usd": 1.0, "expected_revenue": 0.1} for i in items]}


def _mutate(items, field, value):
    body = good_body(items)
    body["prices"][-1][field] = value
    return body


BAD_BODIES = [  # one case per branch of validate_prices; more literals test nothing new
    ("wrong_count", lambda items: {"prices": good_body(items)["prices"][:-1]}, "wrong_count"),
    ("nan_revenue", lambda items: _mutate(items, "expected_revenue", float("nan")), "non_numeric"),
    ("bool_markup", lambda items: _mutate(items, "markup", True), "non_numeric"),
    ("markup_high", lambda items: _mutate(items, "markup", 0.9), "markup_out_of_range"),
]


@pytest.mark.parametrize("name,make,reason", BAD_BODIES, ids=[n for n, _, _ in BAD_BODIES])
def test_client_rejects_untrustworthy_bodies(name, make, reason):
    items = [{"inventory_id": f"I{i}", "star_rating": 4, "base_fare_usd": 100.0} for i in range(3)]
    assert benchmark.validate_prices(make(items), items) == reason


def test_client_checks_duplicate_ids_positionally():
    """Duplicate IDs are priced independently and returned in order, so a set/dict
    comparison would miss a server that reordered them."""
    items = [{"inventory_id": "A", "star_rating": 4, "base_fare_usd": 100.0},
             {"inventory_id": "B", "star_rating": 4, "base_fare_usd": 100.0},
             {"inventory_id": "A", "star_rating": 4, "base_fare_usd": 100.0}]
    body = good_body(items)
    assert benchmark.validate_prices(body, items) is None
    body["prices"][0], body["prices"][1] = body["prices"][1], body["prices"][0]
    assert benchmark.validate_prices(body, items) == "id_mismatch"


def test_local_fallback_shape():
    items = [{"inventory_id": "A", "star_rating": 4, "base_fare_usd": 100.0}]
    got = benchmark.local_fallback(items, 0.15)
    assert got == [{"inventory_id": "A", "markup": 0.15, "price_usd": 115.0,
                    "expected_revenue": 0.0}]
    assert benchmark.validate_prices({"prices": got}, items) is None
