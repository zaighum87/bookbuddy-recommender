# BookBuddy Recommendation Backend

---

## Project Overview
Backend recommendation service for BookBuddy app that provides personalized book recommendations using a hybrid model.

---

## Architecture
### Components:
1. FastAPI Server
2. Firebase Realtime DB
3. Hybrid Recommendation Model:
   - Content-based filtering (TF-IDF)
   - Collaborative filtering (SVD, fallback to popularity-based if insufficient data)
   - Distance-based recommendations (user location)
   
---

## Recommendation Logic
1. Checks user interactions for collaborative filtering
2. Uses user preferences for content similarity
3. Considers distance from user location
4. Falls back to popularity-based recommendations if no user data exists

---

## API Endpoints
### GET /
- Root endpoint
- Returns server status and Firebase initialization status

### GET /health
- Health check endpoint
- Returns:
```json
{
  "status": "ok",
  "firebase_connected": true,
  "books_count": 17,
  "interactions_count": 113,
  "available_books_count": 16
}
```

### POST /recommend
- Get book recommendations
- Request body:
```json
{
  "user_id": "7rq4KtkwefV1tWYhOG2TRPCmfkk2",
  "user_preferences": ["Technology", "Mystery", "Romance"],
  "user_lat": 32.2054376,
  "user_lon": 74.1927316,
  "top_n": 10
}
```
- Response:
```json
{
  "recommendations": [...],
  "mode": "fallback_no_collaborative",
  "source": "backend",
  "reason": null
}
```

### POST /refresh-model
- Refresh collaborative filtering model with latest interactions from Firebase
- Response:
```json
{
  "message": "Model refreshed successfully",
  "collaborative_status": { ... }
}
```

---

## Environment Variables
| Variable Name               | Description                                         |
|------------------------------|-----------------------------------------------------|
| `FIREBASE_SERVICE_ACCOUNT_JSON` | JSON string of Firebase service account credentials |
| `FIREBASE_DATABASE_URL`        | Firebase Realtime Database URL (optional, has default) |

---

## Deployment Instructions (Render)
1. Push backend to GitHub
2. Create a new Web Service on Render
3. Connect your GitHub repo
4. Set environment variables:
   - `FIREBASE_SERVICE_ACCOUNT_JSON`: Paste entire content of firebase-service-account.json (as a single string, remove any newlines if needed)
   - `FIREBASE_DATABASE_URL`: Your Firebase DB URL
5. Render will automatically detect Procfile and deploy!

---

## Local Development
### Backend Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Add your `firebase-service-account.json`
3. Run: `uvicorn main:app --host 0.0.0.0 --port 8000 --reload`

---

## File Structure
```
book-recommender/
├── main.py             # FastAPI entrypoint
├── recommender.py      # Recommendation engine
├── requirements.txt    # Dependencies
├── Procfile            # Render deployment config
├── runtime.txt         # Python version
├── .gitignore
├── README.md
├── models/             # Trained models
│   ├── svd_model.pkl
│   ├── user_encoder.pkl
│   ├── book_encoder.pkl
│   └── tfidf_vectorizer.pkl
└── data/               # Dataset files
    ├── books.csv
    └── final_books.csv
```
