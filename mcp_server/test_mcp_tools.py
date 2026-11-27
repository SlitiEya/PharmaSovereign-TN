
import asyncio

from tunisovereign_mcp import mcp


async def main():
    print("=== TEST 1: COLD CHAIN ===")

    temperature_result = await mcp.call_tool(
        "evaluate_cold_chain",
        {
            "temperature_c": 9.5,
            "min_temperature_c": 2.0,
            "max_temperature_c": 8.0,
        },
    )
    print(temperature_result)

    print("\n=== TEST 2: BATCH TRACEABILITY ===")

    traceability_result = await mcp.call_tool(
        "check_batch_traceability",
        {
            "batch_number": "BATCH-TN-001",
            "serial_number": "SERIAL-001",
            "medicine_code": "INSULIN-TN",
        },
    )
    print(traceability_result)


if __name__ == "__main__":
    asyncio.run(main())
