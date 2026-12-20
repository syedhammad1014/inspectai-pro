![InspectAI Pro Poster](poster.jpg)

# InspectAI Pro — Industrial Quality Inspection AI

**By Syed Hammad Ali, Artificial Intelligence Engineer**

Factories lose money when defective products reach customers. InspectAI Pro inspects product images in milliseconds and returns **PASS** or **DEFECT** with confidence and a recommended action — ready to integrate into a production line, warehouse, or quality-control dashboard.

## Why industry needs this
- Manual inspection is slow, expensive, and inconsistent
- Automated inspection runs 24/7 with consistent decisions
- Early defect rejection reduces returns, recalls, and customer complaints
- API-first design plugs into cameras, dashboards, and MES/ERP systems

## Real tested results
Trained and evaluated on 2,000 product images (1,500 train / 500 held-out test):

| Metric | Result |
|---|---:|
| Accuracy | **95.0%** |
| Precision | **98.7%** |
| Recall | **91.2%** |
| F1 Score | **94.8%** |
| ROC-AUC | **98.6%** |

Confusion matrix: 247 true PASS, 228 true DEFECT, 3 false alarms, 22 missed defects. Full details in `metrics.json`. 6/6 automated tests pass.

> Honest note: training images are synthetically generated product surfaces with realistic noise and defect variation, so the full pipeline runs offline and reproducibly. The same feature + model pipeline accepts real factory camera images via the `/inspect` endpoint; retraining on a factory's own labelled images is the production step.

## Features
- Image upload inspection API (`POST /inspect`)
- PASS / DEFECT decision, defect probability, confidence, recommended action
- Live metrics endpoint (`GET /metrics`), health check (`GET /health`)
- Web UI for manual inspection
- Docker + docker-compose deployment
- Automated tests (pytest)

## Tech stack
Python, FastAPI, Scikit-learn (RandomForest), NumPy, Pillow, Docker

## Run it
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# open http://127.0.0.1:8000
```
Or with Docker:
```bash
docker compose up --build
```

## Test it
```bash
pip install -r requirements-dev.txt
pytest -q
python scripts/train.py
```

## Author
Syed Hammad Ali — Artificial Intelligence Engineer | ML, Computer Vision, NLP & Generative AI
CS @ UET Mardan, graduating September 2027. Open to remote roles worldwide.
GitHub: https://github.com/syedhammad1014 · LinkedIn: https://www.linkedin.com/in/syed-hammad-ali-shah-620286417
