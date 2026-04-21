# Sentiment Analysis API

FastAPI backend for the **SentimentAI Dashboard**.  
Exposes a single `POST /analyze` endpoint that returns full sentiment, emotion, keyword, and flag analysis.

---

## Quick Start (Local)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the server
```bash
uvicorn main:app --reload
```

Server starts at → **http://localhost:8000**

### 3. Open API docs
Visit → **http://localhost:8000/docs**

---

## API Reference

### `POST /analyze`

**Request body:**
```json
{
  "text": "I absolutely love this new app! It works perfectly."
}
```

**Response:**
```json
{
  "sentiment": "positive",
  "confidence": 88,
  "compound": 0.764,
  "emotions": {
    "joy": 82,
    "anger": 3,
    "fear": 5,
    "sadness": 3,
    "surprise": 18,
    "disgust": 2
  },
  "keywords": ["love", "perfectly"],
  "topics": ["Technology"],
  "toxicity": "low",
  "sarcasm": false,
  "language": "English",
  "summary": "This text expresses positive sentiment with 88% confidence (compound: +0.764). Main topics: Technology."
}
```

### `GET /health`
Returns server status and whether VADER is loaded.

---

## Deploy on Render (Free)

1. Push this folder to a GitHub repo
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo
4. Set these fields:

| Field | Value |
|-------|-------|
| Runtime | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |

5. Click **Deploy** — your API will be live at `https://your-app.onrender.com`

---

## Connect to the HTML Dashboard

In the HTML file, the `API_URL` is already set to your Render URL:
```js
const API_URL = 'https://sentiment-api-dthw.onrender.com/analyze';
```

To use your own deployment, open the HTML file and change this line to your new Render URL.

---

## Project Structure

```
sentiment-api/
├── main.py           ← FastAPI app (all logic here)
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

---

## Tech Stack

- **FastAPI** — modern Python web framework
- **Uvicorn** — ASGI server
- **VADER Sentiment** — rule-based NLP for social media text
- **Pydantic** — request/response validation

---

## Author

BCA Final Year Project — PRG Science College, Dhule, Maharashtra
