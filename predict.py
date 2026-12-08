"""Predict arrival-delay risk from schedule-known inputs using model.json.

Pure standard library: the same arithmetic runs in the browser demo
(index.html), so Python and web predictions match exactly.
"""
import json
import math
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_model(path=None):
    return json.loads(Path(path or ROOT / "model.json").read_text())


def build_features(model, airline, origin, dest, flight_date,
                   dep_time, arr_time, distance_miles, duration_min):
    """dep_time / arr_time: 'HH:MM' local scheduled times."""
    d = date.fromisoformat(flight_date)
    dep_h, dep_m = map(int, dep_time.split(":"))
    arr_h, arr_m = map(int, arr_time.split(":"))
    dep_hour = dep_h + dep_m / 60.0
    dow = d.isoweekday()  # BTS DayOfWeek: 1=Mon .. 7=Sun
    g = model["global_rate"]
    f = {
        "month": float(d.month),
        "day_of_week": float(dow),
        "is_weekend": 1.0 if dow >= 6 else 0.0,
        "dep_hour_sin": math.sin(2 * math.pi * dep_hour / 24),
        "dep_hour_cos": math.cos(2 * math.pi * dep_hour / 24),
        "arr_hour": arr_h + arr_m / 60.0,
        "distance": float(distance_miles),
        "scheduled_duration": float(duration_min),
        "rate_airline": model["rate_airline"].get(airline, g),
        "rate_origin": model["rate_origin"].get(origin, g),
        "rate_dest": model["rate_dest"].get(dest, g),
        "rate_route": model["rate_route"].get(f"{origin}|{dest}", g),
        "rate_dep_hour": model["rate_dep_hour"].get(str(dep_h), g),
    }
    for a in model["airlines"]:
        f[f"airline_{a}"] = 1.0 if airline == a else 0.0
    for o in model["origins"]:
        f[f"origin_{o}"] = 1.0 if origin == o else 0.0
    for dst in model["dests"]:
        f[f"dest_{dst}"] = 1.0 if dest == dst else 0.0
    return f


def predict(model, airline, origin, dest, flight_date,
            dep_time, arr_time, distance_miles, duration_min):
    feats = build_features(model, airline, origin, dest, flight_date,
                           dep_time, arr_time, distance_miles, duration_min)
    logit = model["clf_intercept"]
    delay = model["reg_intercept"]
    contributions = {}
    for name in model["feature_names"]:
        z = (feats.get(name, 0.0) - model["means"][name]) / model["stds"][name]
        c = model["clf_coef"][name] * z
        logit += c
        contributions[name] = c
        delay += model["reg_coef"][name] * z
    prob = 1.0 / (1.0 + math.exp(-logit))
    top = sorted(contributions.items(), key=lambda kv: -abs(kv[1]))[:5]
    return {
        "delay_probability_over_15min": round(prob, 4),
        "expected_arrival_delay_minutes": round(delay, 1),
        "risk_band": ("high" if prob >= 0.35 else
                      "medium" if prob >= 0.20 else "low"),
        "top_factors": [{"feature": k, "contribution": round(v, 3)}
                        for k, v in top],
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--airline", required=True, help="IATA code, e.g. AA")
    p.add_argument("--origin", required=True, help="IATA code, e.g. JFK")
    p.add_argument("--dest", required=True, help="IATA code, e.g. LAX")
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--dep", required=True, help="scheduled departure HH:MM")
    p.add_argument("--arr", required=True, help="scheduled arrival HH:MM")
    p.add_argument("--distance", required=True, type=float, help="miles")
    p.add_argument("--duration", required=True, type=float,
                   help="scheduled duration minutes")
    a = p.parse_args()
    print(json.dumps(predict(load_model(), a.airline.upper(),
                             a.origin.upper(), a.dest.upper(), a.date,
                             a.dep, a.arr, a.distance, a.duration), indent=2))
