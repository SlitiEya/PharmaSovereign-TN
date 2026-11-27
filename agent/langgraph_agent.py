
import os
import sys
from typing import TypedDict, List

from langgraph.graph import StateGraph, START, END

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from agent.skills.tunisovereign_skills import (
    DarjaDialectParserSkill,
    TelemetryAnomalySkill,
    ZKContractSettlementSkill,
)

from mcp_server.tunisovereign_mcp import (
    evaluate_cold_chain,
    check_batch_traceability,
)


class PharmaAgentState(TypedDict, total=False):
    thread_id: str
    darja_input: str
    governorate: str
    batch_number: str
    serial_number: str
    medicine_code: str
    medicine_name: str
    temperature_c: float
    min_temperature_c: float
    max_temperature_c: float
    humidity_pct: float
    event_timestamp: str
    origin: str
    destination: str

    parsed_intent: dict
    anomaly_report: dict
    mcp_allocation: dict
    zk_receipt: dict
    skills_trace: List[str]
    final_explanation: str


def intake_node(state: PharmaAgentState) -> dict:
    skill = DarjaDialectParserSkill()

    result = skill.execute(
        state.get("darja_input", ""),
        default_governorate=state.get("governorate", "Tunis"),
    )

    return {
        "parsed_intent": result,
        "skills_trace": [skill.skill_name],
    }


def telemetry_node(state: PharmaAgentState) -> dict:
    skill = TelemetryAnomalySkill()

    result = skill.execute(
        temp_c=state.get("temperature_c", 5.0),
        min_temp_c=state.get("min_temperature_c", 2.0),
        max_temp_c=state.get("max_temperature_c", 8.0),
        humidity_pct=state.get("humidity_pct"),
    )

    return {
        "anomaly_report": result,
        "skills_trace": state.get("skills_trace", [])
        + [skill.skill_name],
    }


def mcp_validation_node(state: PharmaAgentState) -> dict:
    temperature = state.get("temperature_c", 5.0)

    temperature_result = evaluate_cold_chain(
        temperature_c=temperature,
        min_temperature_c=state.get("min_temperature_c", 2.0),
        max_temperature_c=state.get("max_temperature_c", 8.0),
    )

    traceability_result = check_batch_traceability(
        batch_number=state.get("batch_number", ""),
        serial_number=state.get("serial_number", ""),
        medicine_code=state.get("medicine_code", ""),
    )

    return {
        "mcp_allocation": {
            "cold_chain": temperature_result,
            "traceability": traceability_result,
        },
        "skills_trace": state.get("skills_trace", [])
        + [
            "FastMCP::evaluate_cold_chain",
            "FastMCP::check_batch_traceability",
        ],
    }


def settlement_node(state: PharmaAgentState) -> dict:
    skill = ZKContractSettlementSkill()

    receipt = skill.execute(
        batch_number=state.get("batch_number", ""),
        serial_number=state.get("serial_number", ""),
        medicine_code=state.get("medicine_code", ""),
        event_type=state.get("anomaly_report", {}).get(
            "severity", "UNKNOWN"
        ),
        timestamp=state.get("event_timestamp", "NOT_PROVIDED"),
        location=state.get("destination", ""),
    )

    return {
        "zk_receipt": receipt,
        "skills_trace": state.get("skills_trace", [])
        + [skill.skill_name],
    }


def explanation_node(state: PharmaAgentState) -> dict:
    intent = state.get("parsed_intent", {})
    anomaly = state.get("anomaly_report", {})
    mcp_result = state.get("mcp_allocation", {})
    trace = mcp_result.get("traceability", {})

    explanation = (
        f"[PharmaSovereign | Thread {state.get('thread_id', 'N/A')}] "
        f"Medicine: {state.get('medicine_name', 'Unknown')}. "
        f"Batch: {state.get('batch_number', 'Unknown')}. "
        f"Governorate: {intent.get('governorate', 'Unknown')}. "
        f"Intent: {intent.get('intent_type', 'Unknown')}. "
        f"Temperature status: {anomaly.get('severity', 'Unknown')}. "
        f"Traceability valid: {trace.get('is_valid', False)}. "
        "Integrity fingerprint generated; no blockchain transaction "
        "has been submitted."
    )

    return {"final_explanation": explanation}


def build_pharma_agent():
    graph = StateGraph(PharmaAgentState)

    graph.add_node("intake", intake_node)
    graph.add_node("telemetry", telemetry_node)
    graph.add_node("mcp_validation", mcp_validation_node)
    graph.add_node("settlement", settlement_node)
    graph.add_node("explanation", explanation_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "telemetry")
    graph.add_edge("telemetry", "mcp_validation")
    graph.add_edge("mcp_validation", "settlement")
    graph.add_edge("settlement", "explanation")
    graph.add_edge("explanation", END)

    return graph.compile()


pharma_agent = build_pharma_agent()


def run_sovereign_agent_loop(initial_state: dict) -> dict:
    """Runs the pharmaceutical LangGraph workflow."""

    result = pharma_agent.invoke(initial_state)

    return {
        **result,
        "parsed_intent": result.get("parsed_intent", {}),
        "anomaly_report": result.get("anomaly_report", {}),
        "mcp_allocation": result.get("mcp_allocation", {}),
        "zk_receipt": result.get("zk_receipt", {}),
        "skills_trace": result.get("skills_trace", []),
        "final_explanation": result.get("final_explanation", ""),
    }
