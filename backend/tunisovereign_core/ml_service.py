
import numpy as np
from django.db import transaction

from .models import ColdChainReading, PharmaAnomaly
from .ml_anomaly import TunisianTelemetryAnomalyEngine


def _fit_demo_reference(engine):
    """
    Fit IsolationForest on a reproducible synthetic normal baseline.
    This is a demonstration baseline, not real historical training.
    """
    rng = np.random.default_rng(42)

    reference_temperatures = rng.normal(5.0, 0.5, 300)
    reference_humidities = rng.normal(45.0, 4.0, 300)

    engine.fit_reference(
        reference_temperatures,
        reference_humidities,
    )


def analyze_shipment_cold_chain(shipment_id):
    """
    Analyze shipment telemetry.

    Only actual temperature-limit breaches are persisted as
    TEMP_EXCURSION. Statistical ML and humidity flags remain
    available in the returned analysis results.
    """

    readings = list(
        ColdChainReading.objects
        .filter(shipment_id=shipment_id)
        .select_related("shipment__batch__medicine")
        .order_by("recorded_at")
    )

    if not readings:
        return {
            "shipment_id": str(shipment_id),
            "readings_analyzed": 0,
            "anomalies_created": 0,
            "message": "No cold-chain readings found.",
        }

    medicine = readings[0].shipment.batch.medicine
    min_temp = float(medicine.min_storage_temp_c)
    max_temp = float(medicine.max_storage_temp_c)

    payload = [
        {
            "temperature_c": float(reading.temperature_c),
            "humidity_pct": (
                float(reading.humidity_pct)
                if reading.humidity_pct is not None
                else 45.0
            ),
        }
        for reading in readings
    ]

    engine = TunisianTelemetryAnomalyEngine()
    _fit_demo_reference(engine)

    results = engine.analyze_readings(
        payload,
        min_temp_c=min_temp,
        max_temp_c=max_temp,
    )

    # Persist only actual temperature-limit breaches.
    episodes = []
    current_episode = []

    for reading, result in zip(readings, results):
        if result["anomaly_type"] == "TEMPERATURE_EXCURSION":
            current_episode.append((reading, result))
        elif current_episode:
            episodes.append(current_episode)
            current_episode = []

    if current_episode:
        episodes.append(current_episode)

    created = 0
    existing = 0

    with transaction.atomic():
        for episode in episodes:
            episode_readings = [item[0] for item in episode]

            already_exists = PharmaAnomaly.objects.filter(
                shipment_id=shipment_id,
                anomaly_type=(
                    PharmaAnomaly.AnomalyType.TEMPERATURE_EXCURSION
                ),
                reading__in=episode_readings,
            ).exists()

            if already_exists:
                existing += 1
                continue

            def excursion_distance(item):
                temperature = float(item[0].temperature_c)
                return max(
                    temperature - max_temp,
                    min_temp - temperature,
                    0.0,
                )

            peak_reading, peak_result = max(
                episode,
                key=excursion_distance,
            )

            description = (
                "Temperature storage limit exceeded. "
                f"{len(episode)} consecutive readings outside limits. "
                f"Peak temperature: {peak_reading.temperature_c} C. "
                f"Allowed range: {min_temp} to {max_temp} C. "
                f"Detection reason: {peak_result['reason']}."
            )

            PharmaAnomaly.objects.create(
                batch=peak_reading.shipment.batch,
                shipment=peak_reading.shipment,
                reading=peak_reading,
                anomaly_type=(
                    PharmaAnomaly.AnomalyType.TEMPERATURE_EXCURSION
                ),
                severity=peak_result["severity"],
                description=description,
                detection_score=None,
            )

            created += 1

    temperature_excursions = sum(
        1 for result in results
        if result["anomaly_type"] == "TEMPERATURE_EXCURSION"
    )

    humidity_flags = sum(
        1 for result in results
        if result["anomaly_type"] == "HUMIDITY_PATTERN"
    )

    ml_flags = sum(
        1 for result in results
        if result["anomaly_type"] == "ML_ANOMALY"
    )

    return {
        "shipment_id": str(shipment_id),
        "medicine": medicine.name,
        "allowed_temperature_range_c": [min_temp, max_temp],
        "readings_analyzed": len(readings),
        "anomalous_readings": sum(
            1 for result in results if result["is_anomaly"]
        ),
        "temperature_excursion_readings": temperature_excursions,
        "humidity_statistical_flags": humidity_flags,
        "isolation_forest_flags": ml_flags,
        "excursion_episodes": len(episodes),
        "anomalies_created": created,
        "existing_episodes_skipped": existing,
        "model_calibration": "synthetic_demo_reference",
        "results": results,
    }
