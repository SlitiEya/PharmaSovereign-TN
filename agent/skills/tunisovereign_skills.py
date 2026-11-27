
import hashlib
import json
import math
from dataclasses import dataclass


@dataclass
class DarjaDialectParserSkill:
    """Parses Tunisian Darja requests related to pharmaceutical products."""

    skill_name: str = "DarjaDialectParserSkill"

    def execute(
        self,
        raw_darja_text: str,
        default_governorate: str = "Tunis",
    ) -> dict:
        text = raw_darja_text.lower()

        urgent_words = [
            "urgent", "urgentement", "fuit", "maach",
            "habtet", "urgent", "tawa", "insuline",
            "dwa", "dwe", "medicament", "medicament",
        ]

        urgent = any(word in text for word in urgent_words)

        governorates = [
            "Tunis", "Sfax", "Sousse", "Kairouan",
            "Kasserine", "Gafsa", "Tozeur", "Beja",
            "Nabeul", "Monastir", "Gabes",
            "Sidi Bouzid",
        ]

        governorate = default_governorate

        for name in governorates:
            if name.lower() in text:
                governorate = name.replace(" ", "_")
                break

        if any(word in text for word in ["lot", "batch", "serial", "trace"]):
            intent = "BATCH_TRACEABILITY_QUERY"
        elif urgent:
            intent = "URGENT_MEDICINE_REQUEST"
        else:
            intent = "MEDICINE_STATUS_QUERY"

        return {
            "skill": self.skill_name,
            "detected_dialect": "ar-TN (Tunisian Darja)",
            "governorate": governorate,
            "intent_type": intent,
            "is_urgent": urgent,
            "raw_excerpt": raw_darja_text[:120],
        }


@dataclass
class TelemetryAnomalySkill:
    """Checks pharmaceutical cold-chain temperature readings."""

    skill_name: str = "TelemetryAnomalySkill"

    def execute(
        self,
        temp_c: float,
        min_temp_c: float = 2.0,
        max_temp_c: float = 8.0,
        humidity_pct: float = None,
    ) -> dict:

        values = [temp_c, min_temp_c, max_temp_c]

        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Temperature values must be finite numbers.")

        if min_temp_c >= max_temp_c:
            raise ValueError("Minimum temperature must be below maximum.")

        temp_c = float(temp_c)

        is_anomaly = temp_c < min_temp_c or temp_c > max_temp_c

        if is_anomaly:
            severity = "CRITICAL"
            reason = "Pharmaceutical cold-chain temperature limit exceeded."
            confidence = 0.99
        elif temp_c <= min_temp_c + 0.5 or temp_c >= max_temp_c - 0.5:
            severity = "MEDIUM"
            reason = "Temperature is close to the permitted limit."
            confidence = 0.5
        else:
            severity = "LOW"
            reason = "Temperature is within the permitted range."
            confidence = 0.05

        return {
            "skill": self.skill_name,
            "temperature_c": round(temp_c, 2),
            "allowed_range_c": [min_temp_c, max_temp_c],
            "humidity_pct": humidity_pct,
            "is_anomaly": is_anomaly,
            "severity": severity,
            "anomaly_confidence": confidence,
            "diagnosis": reason,
        }


@dataclass
class ZKContractSettlementSkill:
    """Creates a SHA-256 integrity fingerprint for a pharmaceutical batch event."""

    skill_name: str = "ZKContractSettlementSkill"

    def execute(
        self,
        batch_number: str,
        serial_number: str,
        medicine_code: str,
        event_type: str,
        timestamp: str,
        location: str = "",
    ) -> dict:

        fields = {
            "batch_number": batch_number,
            "serial_number": serial_number,
            "medicine_code": medicine_code,
            "event_type": event_type,
            "timestamp": timestamp,
            "location": location,
        }

        if not all(
            isinstance(value, str) and value.strip()
            for key, value in fields.items()
            if key != "location"
        ):
            raise ValueError("Required traceability fields cannot be empty.")

        canonical_data = json.dumps(
            fields,
            sort_keys=True,
            separators=(",", ":"),
        )

        fingerprint = hashlib.sha256(
            canonical_data.encode("utf-8")
        ).hexdigest()

        return {
            "skill": self.skill_name,
            "batch_number": batch_number,
            "serial_number": serial_number,
            "integrity_hash": "0x" + fingerprint,
            "algorithm": "SHA-256",
            "network_status": "NOT_SUBMITTED",
            "description": (
                "Batch event fingerprint generated. "
                "No blockchain transaction has been submitted."
            ),
        }
