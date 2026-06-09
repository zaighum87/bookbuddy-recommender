from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import os
import json
import firebase_admin
from firebase_admin import credentials, db

from recommender import BookRecommender


app = FastAPI(
    title="BookBuddy Recommendation API",
    version="1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)

# Initialize Firebase Admin SDK
firebase_initialized = False
try:
    # Try to load from environment variable first (Render)
    firebase_service_account_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
    firebase_database_url = os.getenv("FIREBASE_DATABASE_URL", "https://bookbuddy-2af27-default-rtdb.firebaseio.com")
    
    if firebase_service_account_json:
        # Parse JSON string
        service_account_info = json.loads(firebase_service_account_json)
        cred = credentials.Certificate(service_account_info)
    elif os.path.exists("firebase-service-account.json"):
        # Fallback to local file for development
        cred = credentials.Certificate("firebase-service-account.json")
    else:
        raise FileNotFoundError("No Firebase credentials found")
    
    firebase_admin.initialize_app(cred, {
        "databaseURL": firebase_database_url
    })
    firebase_initialized = True
    print("Firebase Admin SDK initialized successfully")
except Exception as e:
    print(f"Warning: Failed to initialize Firebase Admin SDK: {e}")

recommender = BookRecommender()


class RecommendRequest(BaseModel):
    user_id: Optional[str] = None
    book_id: Optional[str] = None
    book_title: Optional[str] = None
    user_lat: Optional[float] = None
    user_lon: Optional[float] = None
    user_preferences: Optional[List[str]] = None
    top_n: Optional[int] = 10


@app.get("/")
def home():
    return {
        "message": "BookBuddy Recommendation API is running",
        "firebase_initialized": firebase_initialized
    }


@app.get("/health")
def health():
    firebase_books_count = 0
    available_books_count = 0
    interactions_count = 0
    if firebase_initialized:
        firebase_books = db.reference("/books").get() or {}
        firebase_books_count = len(firebase_books)
        for book_data in firebase_books.values():
            if book_data.get("status") in ["available"] and not book_data.get("isEbook"):
                available_books_count += 1
        
        interactions = db.reference("/interactions").get() or {}
        interactions_count = len(interactions)
    
    return {
        "status": "ok",
        "pretrained_models_loaded": recommender.pretrained_models_loaded,
        "firebase_connected": firebase_initialized,
        "firebase_books_count": firebase_books_count,
        "available_books_count": available_books_count,
        "interactions_count": interactions_count
    }


@app.post("/recommend")
def recommend_books(request: RecommendRequest):
    # Run recommender
    recommendations, mode, model_status = recommender.recommend(
        user_id=request.user_id,
        book_id=request.book_id,
        book_title=request.book_title,
        user_lat=request.user_lat,
        user_lon=request.user_lon,
        user_preferences=request.user_preferences,
        top_n=request.top_n
    )
    
    reason = None
    if len(recommendations) == 0:
        firebase_books = db.reference("/books").get() or {}
        available_books = 0
        for book_data in firebase_books.values():
            if book_data.get("status") in ["available"] and not book_data.get("isEbook"):
                available_books += 1
        
        reason = "No available books after filtering" if available_books == 0 else "Could not generate recommendations"
    
    return {
        "recommendations": recommendations,
        "mode": mode,
        "source": "backend",
        "reason": reason,
        "model_status": model_status
    }


@app.post("/refresh-model")
def refresh_model():
    recommender.refresh_collaborative_model()
    return {
        "message": "Model refreshed successfully",
        "collaborative_status": {
            "enabled": recommender.collab_enabled,
            "users_count": len(recommender.dynamic_users),
            "books_count": len(recommender.dynamic_books),
            "interactions_count": recommender.dynamic_interactions_count
        }
    }