"""
Real-time pricing service, v0 (works, but not built for scale).

Given a search event (customer context + a list of inventories to price),
this finds the revenue-maximizing markup for each inventory by searching
across the tested markup range and picking whichever maximizes predicted
expected revenue: P(book) * base_fare * markup.

This is what a data scientist handed off after finishing the modeling work.
It has not been load-tested and was never built with production traffic
(or the actual item volume per search) in mind.

Run with: python naive_pricing_service.py
Then: POST http://localhost:5001/price with a JSON body like:
{
  "context": {"device_type": "mobile", "user_segment": "returning_user", "lead_time_days": 5},
  "items": [
    {"inventory_id": "INV00001", "star_rating": 4, "base_fare_usd": 150.0},
    ...
  ]
}
"""
import joblib
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)

MARKUP_MIN, MARKUP_MAX, MARKUP_STEPS = 0.08, 0.25, 18


@app.route("/price", methods=["POST"])
def price():
    # Load the model fresh on every request.
    saved = joblib.load("pricing_model.pkl")
    model = saved["model"]
    scaler = saved["scaler"]
    feature_columns = saved["feature_columns"]

    body = request.json
    context = body["context"]
    items = body["items"]

    is_mobile = 1 if context["device_type"] == "mobile" else 0
    is_returning = 1 if context["user_segment"] == "returning_user" else 0
    lead_time_days = context["lead_time_days"]

    markup_grid = np.linspace(MARKUP_MIN, MARKUP_MAX, MARKUP_STEPS)

    results = []
    for item in items:
        best_markup = None
        best_revenue = -1.0
        best_price = None

        # Try every candidate markup, one model call at a time.
        for markup in markup_grid:
            row = {
                "star_rating": item["star_rating"],
                "lead_time_days": lead_time_days,
                "is_mobile": is_mobile,
                "is_returning": is_returning,
                "markup_shown": markup,
            }
            feature_vector = [[row[col] for col in feature_columns]]
            scaled = scaler.transform(feature_vector)
            p_book = model.predict_proba(scaled)[0][1]

            expected_revenue = p_book * item["base_fare_usd"] * markup
            if expected_revenue > best_revenue:
                best_revenue = expected_revenue
                best_markup = float(markup)
                best_price = item["base_fare_usd"] * (1 + markup)

        results.append({
            "inventory_id": item["inventory_id"],
            "markup": best_markup,
            "price_usd": round(best_price, 2),
            "expected_revenue": round(best_revenue, 4),
        })

    print(f"Priced {len(items)} items")  # "logging"

    return jsonify({"prices": results})


if __name__ == "__main__":
    app.run(port=5001)
