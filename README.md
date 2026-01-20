# Hinglish Voice Intent Classification System

An NLP-based intent classification system for Indian voice assistant queries
written in Hinglish (Hindi + English).

## Features
- Intent classification for Hinglish text
- Trained using TF-IDF + Logistic Regression
- FastAPI backend for inference
- Lightweight HTML frontend for demo

## Supported Intents
- Greeting
- Booking
- Query
- Complaint
- Goodbye

## Tech Stack
- Python
- scikit-learn
- FastAPI
- HTML / CSS

## Run Locally

```bash
pip install -r requirements.txt
python src/train.py
uvicorn src.app:app --reload
