import unittest

from predict import build_features, load_model, predict

MODEL = load_model()
BASE = dict(airline="AA", origin="JFK", dest="LAX", flight_date="2025-06-15",
            dep_time="07:00", arr_time="10:20", distance_miles=2475,
            duration_min=380)


class TestPredict(unittest.TestCase):
    def test_probability_in_range(self):
        r = predict(MODEL, **BASE)
        self.assertGreaterEqual(r["delay_probability_over_15min"], 0.0)
        self.assertLessEqual(r["delay_probability_over_15min"], 1.0)
        self.assertIn(r["risk_band"], {"low", "medium", "high"})

    def test_evening_riskier_than_morning_same_route(self):
        morning = predict(MODEL, **BASE)["delay_probability_over_15min"]
        evening = predict(MODEL, **{**BASE, "dep_time": "19:00",
                                    "arr_time": "22:20"})
        self.assertGreater(evening["delay_probability_over_15min"], morning)

    def test_changed_inputs_change_output(self):
        a = predict(MODEL, **BASE)
        b = predict(MODEL, airline="NK", origin="ORD", dest="MCO",
                    flight_date="2025-06-20", dep_time="19:45",
                    arr_time="23:30", distance_miles=1005, duration_min=165)
        self.assertNotEqual(a["delay_probability_over_15min"],
                            b["delay_probability_over_15min"])
        self.assertGreater(b["delay_probability_over_15min"], 0.30)

    def test_unknown_airport_falls_back(self):
        r = predict(MODEL, **{**BASE, "origin": "XXX", "dest": "YYY"})
        self.assertGreaterEqual(r["delay_probability_over_15min"], 0.0)

    def test_no_leakage_features(self):
        feats = build_features(MODEL, **BASE)
        for banned in ("DepDelay", "TaxiOut", "WheelsOff", "CarrierDelay",
                       "WeatherDelay", "LateAircraftDelay", "ArrDelay"):
            self.assertNotIn(banned, feats)
            self.assertNotIn(banned, MODEL["feature_names"])

    def test_metrics_recorded(self):
        m = MODEL["metrics"]["classification_delayed_over_15min"]
        self.assertGreater(m["model"]["roc_auc"],
                           m["baseline_always_train_rate"]["roc_auc"])


if __name__ == "__main__":
    unittest.main()
