# RETINA AI: Predict Student Dropout Risk with Deep Learning

## Overview
This repository contains the codebase for predicting student dropout risk (Low, Medium, High) using a multimodal dataset combining tabular academic data, time-series attendance, and counsellor notes (NLP).

## Structure
- `data/raw/`: Place the original Kaggle datasets here.
- `data/processed/`: Engineered features and cleaned data.
- `notebooks/`: Jupyter notebooks for exploratory data analysis (EDA).
- `src/`: Core Python modules for data loading, model architecture (Tabular, LSTM, NLP models), and training pipelines.

## Getting Started
1. Install requirements: `pip install -r requirements.txt`
2. Download datasets and place them in `data/raw/`.
3. Check `notebooks/` for initial EDA and baseline models.
