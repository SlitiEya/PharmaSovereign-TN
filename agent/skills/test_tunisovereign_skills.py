
import unittest

from agent.skills.tunisovereign_skills import (
    DarjaDialectParserSkill,
    TelemetryAnomalySkill,
    ZKContractSettlementSkill,
)


class TestDarjaDialectParserSkill(unittest.TestCase):

    def test_urgent_request_in_sfax(self):
        skill = DarjaDialectParserSkill()

        result = skill.execute(
            "Urgent, fama manque insuline fi Sfax"
        )

        self.assertEqual(result["intent_type"], "URGENT_MEDICINE_REQUEST")
        self.assertEqual(result["governorate"], "Sfax")
        self.assertTrue(result["is_urgent"])


class TestTelemetryAnomalySkill(unittest.TestCase):

    def test_normal_temperature(self):
        skill = TelemetryAnomalySkill()

        result = skill.execute(5.0)

        self.assertFalse(result["is_anomaly"])
        self.assertEqual(result["severity"], "LOW")

    def test_critical_temperature(self):
        skill = TelemetryAnomalySkill()

        result = skill.execute(9.5)

        self.assertTrue(result["is_anomaly"])
        self.assertEqual(result["severity"], "CRITICAL")

    def test_invalid_temperature_range(self):
        skill = TelemetryAnomalySkill()

        with self.assertRaises(ValueError):
            skill.execute(5.0, 8.0, 2.0)


class TestZKContractSettlementSkill(unittest.TestCase):

    def test_integrity_hash_generation(self):
        skill = ZKContractSettlementSkill()

        result = skill.execute(
            batch_number="BATCH-TN-001",
            serial_number="SERIAL-001",
            medicine_code="INSULIN-TN",
            event_type="TEMPERATURE_CHECK",
            timestamp="2026-11-18T10:00:00",
            location="Sfax",
        )

        self.assertEqual(result["algorithm"], "SHA-256")
        self.assertTrue(result["integrity_hash"].startswith("0x"))
        self.assertEqual(len(result["integrity_hash"]), 66)
        self.assertEqual(result["network_status"], "NOT_SUBMITTED")

    def test_missing_required_field(self):
        skill = ZKContractSettlementSkill()

        with self.assertRaises(ValueError):
            skill.execute(
                batch_number="",
                serial_number="SERIAL-001",
                medicine_code="INSULIN-TN",
                event_type="TEMPERATURE_CHECK",
                timestamp="2026-11-18T10:00:00",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
