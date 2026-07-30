---
title: "EduMatch: A Predictive Analytics Platform for Targeted Student Attrition Mitigation"
emoji: 🐨
colorFrom: yellow
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
python_version: '3.11'
app_file: app.py
pinned: false
---
# EduMatch: Predictive Student Retention Pipeline With Advisor Decision Dashboard

This repository hosts the Streamlit application for the EduMatch predictive analytics framework.
https://the-edumatch-app-jfjmgyjicvukktsptdtoxt.streamlit.app/

## Layout

- `the-edumatch-app.py` — Streamlit presentation layer (form inputs and result rendering).
- `edumatch_core.py` — framework-agnostic analytics: model loading, feature encoding, risk labelling and the TF-IDF regulation retrieval engine.

## Tests

```bash
pip install -r requirements-dev.txt
pytest --cov=edumatch_core --cov-report=term-missing
```
