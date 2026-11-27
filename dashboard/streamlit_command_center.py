
import os
import sys

import streamlit as st
import pandas as pd

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from agent.langgraph_agent import run_sovereign_agent_loop
from backend.tunisovereign_core.ml_anomaly import (
    TunisianTelemetryAnomalyEngine,
)


st.set_page_config(
    page_title="PharmaSovereign Tunisia",
    layout="wide",
)

st.title("PharmaSovereign Tunisia — Pharmaceutical Command Center")

st.caption(
    "Pharmaceutical traceability, cold-chain monitoring, "
    "ML anomaly detection and LangGraph orchestration"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Domain", "Pharmaceutical")
col2.metric("Agent Architecture", "LangGraph")
col3.metric("MCP Server", "FastMCP")
col4.metric("ML Engine", "Isolation Forest")

st.divider()

st.subheader("1. Pharmaceutical Traceability & Cold-Chain Agent")

with st.form("pharma_agent_form"):

    c1, c2 = st.columns(2)

    medicine_name = c1.text_input(
        "Medicine name",
        "Insulin",
    )

    medicine_code = c2.text_input(
        "Medicine code",
        "INS-001",
    )

    c3, c4 = st.columns(2)

    batch_number = c3.text_input(
        "Batch number",
        "BATCH-001",
    )

    serial_number = c4.text_input(
        "Serial number",
        "SN-001",
    )

    c5, c6 = st.columns(2)

    governorate = c5.selectbox(
        "Governorate",
        [
            "Tunis",
            "Sfax",
            "Sousse",
            "Kairouan",
            "Kasserine",
            "Gafsa",
            "Tozeur",
            "Beja",
            "Nabeul",
            "Monastir",
            "Gabes",
            "Sidi Bouzid",
        ],
    )

    destination = c6.text_input(
        "Shipment destination",
        "Sfax",
    )

    darja_text = st.text_area(
        "Pharmaceutical request (Tunisian Darja / French)",
        "Urgent, fama manque insuline fi Sfax",
    )

    c7, c8, c9 = st.columns(3)

    temperature = c7.number_input(
        "Cold-chain temperature (°C)",
        min_value=-20.0,
        max_value=50.0,
        value=5.0,
        step=0.1,
    )

    min_temperature = c8.number_input(
        "Minimum permitted temperature (°C)",
        value=2.0,
        step=0.1,
    )

    max_temperature = c9.number_input(
        "Maximum permitted temperature (°C)",
        value=8.0,
        step=0.1,
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=45.0,
        step=1.0,
    )

    submitted = st.form_submit_button(
        "Run PharmaSovereign Agent",
        use_container_width=True,
    )


if submitted:

    if not all([
        medicine_name.strip(),
        medicine_code.strip(),
        batch_number.strip(),
        serial_number.strip(),
        destination.strip(),
        darja_text.strip(),
    ]):
        st.error("Please complete all required fields.")

    elif min_temperature >= max_temperature:
        st.error(
            "Minimum temperature must be below maximum temperature."
        )

    else:
        with st.spinner("Executing pharmaceutical LangGraph workflow..."):

            from datetime import datetime, timezone

            initial_state = {
                "thread_id": "pharma-dashboard-001",
                "darja_input": darja_text,
                "governorate": governorate,
                "batch_number": batch_number,
                "serial_number": serial_number,
                "medicine_code": medicine_code,
                "medicine_name": medicine_name,
                "temperature_c": temperature,
                "min_temperature_c": min_temperature,
                "max_temperature_c": max_temperature,
                "humidity_pct": humidity,
                "event_timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "destination": destination,
            }

            try:
                result = run_sovereign_agent_loop(initial_state)

                st.success(result["final_explanation"])

                st.subheader("2. Agent Analysis")

                a1, a2, a3 = st.columns(3)

                a1.json(result["parsed_intent"])
                a2.json(result["anomaly_report"])
                a3.json(result["mcp_allocation"])

                st.subheader("3. Integrity Fingerprint")

                st.code(
                    result["zk_receipt"]["integrity_hash"],
                    language="text",
                )

                st.caption(
                    "SHA-256 fingerprint only. "
                    "No blockchain transaction has been submitted."
                )

                st.subheader("4. Execution Trace")

                for index, skill in enumerate(
                    result["skills_trace"],
                    start=1,
                ):
                    st.write(f"{index}. {skill}")

            except Exception as exc:
                st.error(f"Agent execution failed: {exc}")


st.divider()

st.subheader("5. ML Anomaly Detection Benchmark")

engine = TunisianTelemetryAnomalyEngine()

try:
    metrics = engine.fit_and_evaluate_synthetic_benchmark()

    st.dataframe(
        pd.DataFrame([metrics]),
        use_container_width=True,
    )

except Exception as exc:
    st.error(f"ML benchmark failed: {exc}")
