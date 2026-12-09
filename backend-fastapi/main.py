from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import time

app = FastAPI(title="NeuroTwin-AI Digital Twin & RAG Diagnostic Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Indexed OEM Maintenance Knowledge Base (RAG Grounding Store)
OEM_MANUAL_KB = {
    "healthy": {
        "fault_title": "Nominal Operating State",
        "severity": "HEALTHY",
        "rul_hours": 1420,
        "root_cause": "All 4 sensor modalities (triaxial vibration, acoustic harmonics, phase current, casing IR temp) are within baseline envelope.",
        "action": "No maintenance required. Continue edge-level duty-cycled monitoring."
    },
    "bearing_wear": {
        "fault_title": "Early-Stage Drive-End Bearing Micro-Spalling",
        "severity": "MODERATE",
        "rul_hours": 68,
        "root_cause": "High-frequency acoustic emission spike (>64 dB) paired with 45-50 Hz triaxial vibration harmonics indicates inner-race surface fatigue.",
        "action": "1. Schedule bearing lubrication/replacement within 48 operating hours. 2. Inspect shaft radial play. 3. Avoid sustained peak-RPM loads."
    },
    "shaft_imbalance": {
        "fault_title": "1x RPM Rotor / Coupling Mass Imbalance",
        "severity": "HIGH",
        "rul_hours": 34,
        "root_cause": "Dominant 10 Hz radial oscillation across X/Y axes (0.85g+) with secondary current ripple indicates rotor mass eccentricity or loose mounting fastener.",
        "action": "1. Torque base mounting bolts to OEM spec. 2. Check coupling alignment and remove debris/buildup on rotor/impeller."
    },
    "electrical_overload": {
        "fault_title": "Phase Current Surge & Winding Harmonic Ripple",
        "severity": "CRITICAL",
        "rul_hours": 12,
        "root_cause": "Non-invasive CT clamp detected >65% current surge (4.0A+) with 2x line ripple and rapid +9°C thermal climb.",
        "action": "1. Reduce mechanical load immediately. 2. Inspect stator phase insulation resistance and terminal tightness. 3. Check supply voltage balance."
    },
    "thermal_stress": {
        "fault_title": "Thermal Dissipation / Lubrication Degradation",
        "severity": "HIGH",
        "rul_hours": 24,
        "root_cause": "IR casing temperature exceeded 63°C (+22°C above baseline) without proportional current surge, indicating blocked cooling airflow or grease breakdown.",
        "action": "1. Clear cooling fins/air vents. 2. Verify ambient ventilation. 3. Flush and replenish high-temp bearing grease."
    }
}

class TelemetryPacket(BaseModel):
    device_id: str = "NeuroTwin-Node-01"
    machine_profile: str = "EV Hub Motor / Industrial Drive"
    vib_rms: float
    acoustic_db: float
    current_amp: float
    temp_c: float
    reconstruction_mse: float
    edge_latency_ms: float
    fft_bins: Optional[List[float]] = None

latest_state = {
    "timestamp": time.time(),
    "telemetry": {
        "device_id": "NeuroTwin-Node-01",
        "machine_profile": "EV Hub Motor / Industrial Drive",
        "vib_rms": 0.14,
        "acoustic_db": 51.8,
        "current_amp": 2.41,
        "temp_c": 41.2,
        "reconstruction_mse": 0.0018,
        "edge_latency_ms": 3.4,
        "fft_bins": [0.12, 0.04, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01]
    },
    "diagnosis": OEM_MANUAL_KB["healthy"],
    "health_score": 98
}

def rag_diagnose(pkt: TelemetryPacket):
    # Multi-modal signature attribution + RAG manual retrieval
    if pkt.reconstruction_mse <= 0.0065:
        key = "healthy"
        health = max(92, min(99, int(100 - pkt.reconstruction_mse * 1000)))
    elif pkt.temp_c > 58.0 and pkt.current_amp < 3.2:
        key = "thermal_stress"
        health = 46
    elif pkt.current_amp >= 3.5:
        key = "electrical_overload"
        health = 28
    elif pkt.vib_rms >= 0.55:
        key = "shaft_imbalance"
        health = 41
    else:
        key = "bearing_wear"
        health = 58
    return OEM_MANUAL_KB[key], health

@app.post("/api/telemetry")
def ingest_telemetry(pkt: TelemetryPacket):
    diag, health = rag_diagnose(pkt)
    latest_state["timestamp"] = time.time()
    latest_state["telemetry"] = pkt.model_dump()
    latest_state["diagnosis"] = diag
    latest_state["health_score"] = health
    return {"status": "ok", "health_score": health, "fault": diag["fault_title"]}

@app.get("/api/state")
def get_state():
    return latest_state

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    with open("../digital-twin-ui/index.html", "r", encoding="utf-8") as f:
        return f.read()