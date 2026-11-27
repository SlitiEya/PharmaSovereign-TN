
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score
class TunisianTelemetryAnomalyEngine:
    """
    Pharmaceutical cold-chain anomaly detection.
    Isolation Forest + Rolling Z-Scores + Temperature Forecasting.
    """
    def __init__(
        self,
        contamination=0.08,
        random_state=42,
        rolling_window=12,
        z_score_threshold=3.0,
    ):
        if not 0 < contamination <= 0.5:
            raise ValueError("contamination must be between 0 and 0.5.")

        if rolling_window < 2:
            raise ValueError("rolling_window must be at least 2.")

        if z_score_threshold <= 0:
            raise ValueError("z_score_threshold must be positive.")

        self.model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=random_state,
        )
        self.random_state = random_state
        self.rolling_window = rolling_window
        self.z_score_threshold = z_score_threshold
        self.is_fitted = False

    @staticmethod
    def _validate_numeric_array(values, name):
        try:
            array = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric values.") from exc

        if array.ndim != 1 or len(array) == 0:
            raise ValueError(f"{name} must be a non-empty one-dimensional array.")

        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite values.")

        return array

    @staticmethod
    def _validate_temperature_range(min_temp_c, max_temp_c):
        if not np.isfinite(min_temp_c) or not np.isfinite(max_temp_c):
            raise ValueError("Temperature limits must be finite.")

        if min_temp_c >= max_temp_c:
            raise ValueError("min_temp_c must be lower than max_temp_c.")

    def rolling_z_scores(self, values):
        values = self._validate_numeric_array(values, "values")
        scores = np.zeros(len(values), dtype=float)

        for i in range(len(values)):
            start = max(0, i - self.rolling_window)
            history = values[start:i]

            if len(history) < 2:
                continue

            mean = np.mean(history)
            std = np.std(history)

            if std > 0:
                scores[i] = (values[i] - mean) / std
            elif not np.isclose(values[i], mean):
                scores[i] = (
                    np.inf if values[i] > mean else -np.inf
                )

        return scores

    def _build_features(self, temperatures, humidities=None):
        temperatures = self._validate_numeric_array(
            temperatures, "temperatures"
        )

        if humidities is None:
            humidities = np.full(len(temperatures), 45.0)
        else:
            humidities = self._validate_numeric_array(
                humidities, "humidities"
            )

        if len(temperatures) != len(humidities):
            raise ValueError(
                "Temperature and humidity arrays must have equal lengths."
            )

        changes = np.zeros(len(temperatures))
        if len(temperatures) > 1:
            changes[1:] = np.diff(temperatures)

        temp_z = self.rolling_z_scores(temperatures)
        humidity_z = self.rolling_z_scores(humidities)

        # Keep model features finite when the historical standard deviation is zero.
        temp_z = np.nan_to_num(temp_z, nan=0.0, posinf=10.0, neginf=-10.0)
        humidity_z = np.nan_to_num(
            humidity_z, nan=0.0, posinf=10.0, neginf=-10.0
        )

        return np.column_stack([
            temperatures,
            humidities,
            changes,
            temp_z,
            humidity_z,
        ])

    def fit_reference(self, temperatures, humidities=None):
        features = self._build_features(temperatures, humidities)

        if len(features) < 10:
            raise ValueError(
                "At least 10 reference readings are required."
            )

        self.model.fit(features)
        self.is_fitted = True
        return self

    def analyze_readings(
        self,
        readings,
        min_temp_c=2.0,
        max_temp_c=8.0,
    ):
        self._validate_temperature_range(min_temp_c, max_temp_c)

        if not readings:
            return []

        temperatures = []
        humidities = []

        for index, item in enumerate(readings):
            if "temperature_c" not in item:
                raise ValueError(
                    f"Reading {index} is missing temperature_c."
                )

            temperature = self._validate_numeric_array(
                [item["temperature_c"]], f"temperature_c at reading {index}"
            )[0]

            humidity_value = item.get("humidity_pct")
            humidity = 45.0 if humidity_value is None else (
                self._validate_numeric_array(
                    [humidity_value], f"humidity_pct at reading {index}"
                )[0]
            )

            if not 0 <= humidity <= 100:
                raise ValueError(
                    f"Humidity at reading {index} must be between 0 and 100."
                )

            temperatures.append(float(temperature))
            humidities.append(float(humidity))

        features = self._build_features(temperatures, humidities)

        if self.is_fitted:
            predictions = self.model.predict(features)
        else:
            predictions = np.ones(len(readings))

        temp_z = self.rolling_z_scores(temperatures)
        humidity_z = self.rolling_z_scores(humidities)

        results = []

        for i, temperature in enumerate(temperatures):
            humidity = humidities[i]

            threshold_breach = (
                temperature < min_temp_c
                or temperature > max_temp_c
            )

            temp_anomaly = abs(temp_z[i]) >= self.z_score_threshold
            humidity_anomaly = (
                abs(humidity_z[i]) >= self.z_score_threshold
            )
            isolation_anomaly = predictions[i] == -1

            is_anomaly = bool(
                threshold_breach
                or temp_anomaly
                or humidity_anomaly
                or isolation_anomaly
            )

            if threshold_breach:
                severity = "CRITICAL"
                reason = "Storage temperature limit exceeded"
                anomaly_type = "TEMPERATURE_EXCURSION"
            elif temp_anomaly:
                severity = "HIGH"
                reason = "Unusual temperature variation"
                anomaly_type = "TEMPERATURE_PATTERN"
            elif humidity_anomaly:
                severity = "HIGH"
                reason = "Unusual humidity variation"
                anomaly_type = "HUMIDITY_PATTERN"
            elif isolation_anomaly:
                severity = "HIGH"
                reason = "IsolationForest detected unusual telemetry"
                anomaly_type = "ML_ANOMALY"
            else:
                severity = "LOW"
                reason = "Telemetry within expected statistical range"
                anomaly_type = "NORMAL"

            results.append({
                "temperature_c": round(temperature, 2),
                "humidity_pct": round(humidity, 2),
                "rolling_temp_z_score": (
                    round(float(temp_z[i]), 3)
                    if np.isfinite(temp_z[i])
                    else float(temp_z[i])
                ),
                "rolling_humidity_z_score": (
                    round(float(humidity_z[i]), 3)
                    if np.isfinite(humidity_z[i])
                    else float(humidity_z[i])
                ),
                "is_anomaly": is_anomaly,
                "anomaly_type": anomaly_type,
                "severity": severity,
                "reason": reason,
            })

        return results

    def fit_and_evaluate_synthetic_benchmark(self, n_samples=500):
        if n_samples < 10:
            raise ValueError("n_samples must be at least 10.")

        rng = np.random.default_rng(self.random_state)

        reference_temp = rng.normal(5.0, 0.5, n_samples)
        reference_humidity = rng.normal(45.0, 4.0, n_samples)

        self.fit_reference(reference_temp, reference_humidity)

        test_temp = rng.normal(5.0, 0.5, n_samples)
        test_humidity = rng.normal(45.0, 4.0, n_samples)

        y_true = np.zeros(n_samples, dtype=int)
        anomaly_count = max(1, int(n_samples * 0.08))

        indices = rng.choice(
            n_samples,
            size=anomaly_count,
            replace=False,
        )

        for idx in indices:
            y_true[idx] = 1

            if rng.random() < 0.5:
                test_temp[idx] = rng.choice([
                    rng.uniform(9.0, 12.0),
                    rng.uniform(-1.0, 1.0),
                ])
            else:
                test_humidity[idx] = rng.uniform(65.0, 85.0)

        features = self._build_features(test_temp, test_humidity)
        isolation = self.model.predict(features) == -1

        threshold = (
            (test_temp < 2.0) | (test_temp > 8.0)
        )

        temp_z = self.rolling_z_scores(test_temp)
        humidity_z = self.rolling_z_scores(test_humidity)

        statistical = (
            (np.abs(temp_z) >= self.z_score_threshold)
            | (np.abs(humidity_z) >= self.z_score_threshold)
        )

        combined = isolation | threshold | statistical

        def evaluate(predictions):
            return {
                "detected": int(np.sum(predictions)),
                "precision": round(
                    float(precision_score(
                        y_true, predictions, zero_division=0
                    )), 4
                ),
                "recall": round(
                    float(recall_score(
                        y_true, predictions, zero_division=0
                    )), 4
                ),
                "f1_score": round(
                    float(f1_score(
                        y_true, predictions, zero_division=0
                    )), 4
                ),
            }

        return {
            "domain": "Pharmaceutical Cold Chain",
            "samples": n_samples,
            "injected_anomalies": int(y_true.sum()),
            "isolation_forest": evaluate(isolation),
            "temperature_threshold": evaluate(threshold),
            "combined_detection": evaluate(combined),
            "evaluation_note": (
                "Synthetic benchmark only; validate on real labeled telemetry."
            ),
        }

    def forecast_temperature(
        self,
        temperatures,
        horizon_steps=3,
        min_temp_c=2.0,
        max_temp_c=8.0,
    ):
        values = self._validate_numeric_array(
            temperatures, "temperatures"
        )
        self._validate_temperature_range(min_temp_c, max_temp_c)

        if len(values) < 3:
            raise ValueError("At least 3 readings are required.")

        if not isinstance(horizon_steps, int) or horizon_steps < 1:
            raise ValueError("horizon_steps must be a positive integer.")

        x = np.arange(len(values))
        slope, intercept = np.polyfit(x, values, 1)

        future_x = np.arange(
            len(values),
            len(values) + horizon_steps,
        )

        forecasts = slope * future_x + intercept

        return {
            "forecast_temperatures_c": [
                round(float(v), 2) for v in forecasts
            ],
            "trend_per_step": round(float(slope), 3),
            "risk_of_temperature_excursion": bool(
                np.any(forecasts < min_temp_c)
                or np.any(forecasts > max_temp_c)
            ),
        }


if __name__ == "__main__":
    engine = TunisianTelemetryAnomalyEngine()

    print("=== PHARMASOVEREIGN ML EVALUATION ===")
    print(engine.fit_and_evaluate_synthetic_benchmark())

    print("\n=== TEMPERATURE FORECAST ===")
    print(engine.forecast_temperature(
        [5.2, 5.4, 5.3, 5.8, 6.1]
    ))
