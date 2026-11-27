from django.db import transaction
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import ColdChainReading


@receiver(post_save, sender=ColdChainReading)
def analyze_new_cold_chain_reading(sender, instance, created, **kwargs):
    """
    Trigger ML analysis after a new cold-chain reading is committed.
    """
    if not created:
        return

    shipment_id = instance.shipment_id

    def run_ml_analysis():
        from .ml_service import analyze_shipment_cold_chain

        try:
            result = analyze_shipment_cold_chain(shipment_id)
            print(
                f"[ML] Shipment {shipment_id}: "
                f"{result.get('anomalies_created', 0)} anomaly(ies) created."
            )
        except Exception as exc:
            print(f"[ML ERROR] Shipment {shipment_id}: {exc}")

    transaction.on_commit(run_ml_analysis)
