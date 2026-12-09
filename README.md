# NeuroTwin-AI: Edge-AI Predictive Maintenance & Digital Twin

**Non-invasive, domain-agnostic predictive maintenance system combining sub-8ms TinyML edge anomaly detection on ESP32-S3 with a FastAPI digital twin and RAG-powered repair diagnostics.**

![Status](https://img.shields.io/badge/Status-Software_Digital_Twin_Ready-brightgreen)
![Edge AI](https://img.shields.io/badge/TinyML-ESP32--S3_INT8-blue)
![Backend](https://img.shields.io/badge/Backend-FastAPI_%7C_MQTT-009688)
![Diagnostics](https://img.shields.io/badge/GenAI-RAG_Pipeline-orange)

---

### Overview
Industrial motors, EVs, and household appliances fail silently before catastrophic breakdown. **NeuroTwin-AI** eliminates intrusive rewiring by using non-invasive magnetic/clamp sensors (vibration, acoustic, current, and thermal) paired with quantized on-device neural networks to detect early-stage anomalies in real time and generate actionable repair guidance.

### System Architecture
```text
[Multi-Sensor Edge Node] ──► [ESP32-S3 INT8 TinyML (<8ms)] ──► [MQTT Broker]
                                                                    │
[RAG Repair Diagnostics] ◄── [FastAPI Digital Twin Engine] ◄────────┘
                                        │
                            [React Digital Twin UI]
