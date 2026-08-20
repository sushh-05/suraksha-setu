# Suraksha Setu — AI-Based Crowd Collision Early-Warning System

**Detecting the collision, not just the crowd.**

Suraksha Setu is a low-cost, AI-powered early-warning system that detects dangerous crowd collisions *before* they happen — not just crowd density after the fact. Built under the **Sovereign Technology for India — Artificial Intelligence & Deep Tech** theme.

## Problem

India's crowd safety failures aren't a technology gap — they're a design gap.

- **Maha Kumbh Mela 2025**: 2,700 AI cameras correctly detected crowd surges, yet a stampede still killed dozens because alerts arrived faster than police could physically respond.
- **New Delhi Railway Station, Feb 2025**: 18 dead, zero AI monitoring present. Two crowds collided head-on on a single footbridge after a dropped headload caused panic.

Every deployed system in India measures density alone (headcount vs. threshold). None publicly model movement *direction*. Collision, not crowd size, is the actual physical mechanism behind most fatal crushes.

## Our Approach

Suraksha Setu fuses **density** and **movement divergence** into a single, transparent, explainable risk score — flagging the exact zone where a collision is forming, before the incident happens.

```
risk_z = density_z × divergence_z
```

- **Density (density_z)**: number of people detected in zone z.
- **Divergence (divergence_z)**: mean opposition between movement vectors of tracked individuals in a zone. Aligned vectors (same direction) → low divergence (safe). Opposing vectors (colliding flows) → high divergence (dangerous).

## System Architecture

**1. Physical Layer**
Fixed CCTV / Pi cameras mounted at choke points (staircases, gates, corridors). Raw video stays local — never transmitted off-device.

**2. Edge Device Pipeline (Raspberry Pi 5, runs per camera)**
1. Video capture — `cv2.VideoCapture`, 0.5–1 FPS (avoids thermal throttling)
2. Person detection — YOLOv8n (NCNN-optimized for CPU-only edge deployment)
3. Tracking — ByteTrack via Ultralytics, assigns persistent `track_id` + centroid
4. Movement vector — Δx, Δy per `track_id` between frames
5. Zone assignment — centroid checked against `zone_config.json` polygons
6. Risk scoring — per-zone `risk_z = density_z × divergence_z`
7. MQTT publish — lightweight JSON (<1KB) to topic `suraksha/<camera_id>/zones`

**3. Transport Layer**
Mosquitto MQTT broker on a central machine. Only a tiny JSON risk summary is transmitted — raw video never leaves the edge device.

**4. Backend + Dashboard**
- MQTT Subscriber (`paho-mqtt`, subscribes to `suraksha/+/zones`)
- Risk Engine — rolling window per zone, alert threshold logic
- Alert Generator — rule-based zone → suggested action text
- **Streamlit Dashboard**: live zone heatmap (green/yellow/red), time-series risk chart, alert log (timestamp, camera_id, zone_id, risk), suggested actions (e.g. "Hold entry Gate A", "Redirect to Exit B")

## Current Status: Proof of Concept

- Detection & tracking pipeline validated on the open Roboflow crowd/head dataset (19,241 YOLO-annotated images).
- Risk-scoring formula validated on team-recorded, staged bidirectional-flow webcam footage (no public collision-labeled video dataset exists).
- Full pipeline — detection → tracking → risk scoring → MQTT → dashboard — built and tested end-to-end locally.
- **Not yet done**: Raspberry Pi 5 field deployment, live non-staged crowd testing, multi-camera/multi-node integration at a real venue.

## Tech Stack

| Component | Technology |
|---|---|
| Detection | YOLOv8n (Ultralytics, NCNN export) |
| Tracking | ByteTrack |
| Edge Hardware (target) | Raspberry Pi 5 |
| Messaging | MQTT (Mosquitto broker, `paho-mqtt`) |
| Dashboard | Streamlit |
| Language | Python |

## Repository Structure

```
suraksha-setu/
├── edge/
│   ├── pipeline_init.py       # YOLOv8n + ByteTrack detection/tracking
│   ├── risk_engine.py         # density × divergence scoring
│   ├── zone_config.json       # zone polygon definitions
│   └── mqtt_publisher.py      # publishes JSON risk payload
├── backend/
│   ├── mqtt_subscriber.py     # subscribes to suraksha/+/zones
│   └── alert_generator.py     # rule-based alert logic
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── data/
│   └── (sample staged test footage / dataset references)
├── docs/
│   ├── architecture-diagram.png
│   └── demo-video-link.md
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
# Clone the repo
git clone https://github.com/<your-username>/suraksha-setu.git
cd suraksha-setu

# Install dependencies
pip install -r requirements.txt

# Export YOLOv8n to NCNN format for edge deployment
yolo export model=yolov8n.pt format=ncnn imgsz=640

# Run detection + tracking on sample/staged footage
python edge/pipeline_init.py --source data/sample_video.mp4

# Start the Mosquitto broker locally, then run the dashboard
streamlit run dashboard/app.py
```

## Team — Team Sapphire

- **Anushila Biswas** — Project Lead: system architecture, density × divergence risk formula, 3-layer integration coordination
- **T. Sushmitha Mani** — Backend & UI: MQTT subscriber pipeline, Streamlit dashboard, alert-threshold logic
- **Priyanka Kumari** — AI Pipeline: YOLOv8n fine-tuning, ByteTrack integration, dataset preparation

## Roadmap

- [x] Dataset validation (Roboflow, 19,241 images)
- [x] Risk formula validated on staged footage
- [x] End-to-end local pipeline (detection → risk scoring → MQTT → dashboard)
- [ ] Raspberry Pi 5 hardware deployment
- [ ] Real-world, non-staged crowd field testing
- [ ] Multi-camera / multi-node deployment
- [ ] Pilot partnership with an event authority

## License

This project is submitted as part of the Ideas of India hackathon under the Sovereign Technology for India theme. License to be finalized post-hackathon.
