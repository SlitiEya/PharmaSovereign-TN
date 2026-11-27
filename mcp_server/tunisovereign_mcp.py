
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("PharmaSovereign-MCP-Server")


# RESOURCE 1: Cold-chain policy
@mcp.resource("pharmasovereign://cold-chain/policy")
def get_cold_chain_policy() -> dict:
    """Returns the standard cold-chain storage policy."""
    return {
        "medicine_category": "Temperature-sensitive medicines",
        "min_temperature_c": 2.0,
        "max_temperature_c": 8.0,
        "excursion_severity": "CRITICAL",
        "description": (
            "Standard example policy. Actual limits must be "
            "retrieved from the medicine record."
        ),
    }


# RESOURCE 2: Pharmaceutical traceability policy
@mcp.resource("pharmasovereign://traceability/policy")
def get_traceability_policy() -> dict:
    """Returns the standard pharmaceutical batch traceability policy."""
    return {
        "required_fields": [
            "batch_number",
            "serial_number",
            "medicine_code",
        ],
        "validation_rule": (
            "All required fields must be provided and non-empty."
        ),
        "description": (
            "Every pharmaceutical batch must have complete traceability "
            "information before its distribution can be validated."
        ),
    }


# TOOL 1: Evaluate cold-chain temperature
@mcp.tool()
def evaluate_cold_chain(
    temperature_c: float,
    min_temperature_c: float = 2.0,
    max_temperature_c: float = 8.0,
) -> dict:
    """Evaluates whether a pharmaceutical shipment respects its temperature limits."""

    if min_temperature_c >= max_temperature_c:
        raise ValueError("Minimum temperature must be below maximum.")

    excursion = (
        temperature_c < min_temperature_c
        or temperature_c > max_temperature_c
    )

    if excursion:
        status = "TEMPERATURE_EXCURSION"
        severity = "CRITICAL"
    else:
        status = "NORMAL"
        severity = "LOW"

    return {
        "temperature_c": temperature_c,
        "allowed_range_c": [min_temperature_c, max_temperature_c],
        "status": status,
        "is_anomaly": excursion,
        "severity": severity,
    }


# TOOL 2: Check pharmaceutical batch traceability
@mcp.tool()
def check_batch_traceability(
    batch_number: str,
    serial_number: str,
    medicine_code: str,
) -> dict:
    """Validates that the minimum batch traceability fields are provided."""

    fields = {
        "batch_number": batch_number,
        "serial_number": serial_number,
        "medicine_code": medicine_code,
    }

    missing_fields = [
        name for name, value in fields.items()
        if not isinstance(value, str) or not value.strip()
    ]

    return {
        "is_valid": len(missing_fields) == 0,
        "batch_number": batch_number,
        "serial_number": serial_number,
        "medicine_code": medicine_code,
        "missing_fields": missing_fields,
        "message": (
            "Traceability information is complete."
            if not missing_fields
            else "Some traceability fields are missing."
        ),
    }


# PROMPT: Pharmaceutical auditor
@mcp.prompt()
def pharmaceutical_auditor_system_prompt(
    medicine_name: str,
    destination: str,
) -> str:
    """Provides the system instructions for the pharmaceutical auditor."""

    return (
        f"You are the PharmaSovereign pharmaceutical auditor for {medicine_name}, "
        f"destined for {destination}, Tunisia. "
        "Check batch traceability, verify cold-chain telemetry, "
        "identify temperature excursions, and report risks accurately. "
        "Never claim that a blockchain transaction or Zero-Knowledge proof "
        "exists unless it has actually been generated and verified."
    )


if __name__ == "__main__":
    mcp.run()
