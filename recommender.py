import math
import joblib
import pandas as pd
import numpy as np
import os

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import firebase_admin
from firebase_admin import db


class BookRecommender:
    def __init__(self):
        # Load pretrained models
        print("=== Loading Pretrained Models ===")
        self.svd_model = joblib.load("models/svd_model.pkl")
        print("  - Pretrained SVD model loaded")
        self.user_encoder = joblib.load("models/user_encoder.pkl")
        print("  - User encoder loaded")
        self.book_encoder = joblib.load("models/book_encoder.pkl")
        print("  - Book encoder loaded")
        self.tfidf = joblib.load("models/tfidf_vectorizer.pkl")
        print("  - Pretrained TF-IDF vectorizer loaded")
        self.pretrained_models_loaded = True
        print("=== Pretrained Models Loaded Successfully ===\n")

        # Check if Firebase is initialized
        self.firebase_initialized = firebase_admin._apps is not None and len(firebase_admin._apps) > 0

        # Collaborative filtering dynamic model
        self.collab_enabled = False
        self.dynamic_user_encoder = None
        self.dynamic_book_encoder = None
        self.dynamic_svd = None
        self.dynamic_interaction_matrix = None
        self.user_factors = None
        self.book_factors = None
        self.dynamic_books = set()
        self.dynamic_users = set()
        self.dynamic_interactions_count = 0

        # Popularity data
        self.use_firebase_popularity = False
        self.firebase_book_popularity = {}

        # Initialize everything
        self.refresh_collaborative_model()

    def get_distance(self, lat1, lon1, lat2, lon2):
        R = 6371

        d_lat = math.radians(lat2 - lat1)
        d_lon = math.radians(lon2 - lon1)

        a = (
            math.sin(d_lat / 2) ** 2
            + math.cos(math.radians(lat1))
            * math.cos(math.radians(lat2))
            * math.sin(d_lon / 2) ** 2
        )

        c = 2 * math.atan2(
            math.sqrt(a),
            math.sqrt(1 - a)
        )

        return R * c

    def distance_score(self, distance_km):
        if distance_km <= 2:
            return 1.0
        elif distance_km <= 5:
            return 0.8
        elif distance_km <= 10:
            return 0.6
        elif distance_km <= 20:
            return 0.3
        else:
            return 0.1

    def build_interaction_matrix(self, interactions):
        if not interactions:
            return pd.DataFrame(columns=["user_id", "book_id", "interaction_score"])

        # Convert Firebase interactions to list of dicts
        interaction_list = []
        for interaction_id, interaction_data in interactions.items():
            interaction_list.append(interaction_data)

        df = pd.DataFrame(interaction_list)

        if df.empty:
            return pd.DataFrame(columns=["user_id", "book_id", "interaction_score"])

        # Keep only necessary columns
        df = df[["userId", "bookId", "score", "decayWeight", "timestamp"]].copy()
        df = df.rename(columns={"userId": "user_id", "bookId": "book_id"})

        # Apply decay weight
        df["decayWeight"] = df["decayWeight"].fillna(1.0)
        df["final_score"] = df["score"] * df["decayWeight"]

        # Group by user + book and sum
        grouped = df.groupby(["user_id", "book_id"], as_index=False).agg({
            "final_score": "sum"
        })
        grouped = grouped.rename(columns={"final_score": "interaction_score"})

        return grouped

    def refresh_collaborative_model(self):
        print("\n=== Refreshing Collaborative Filtering Model ===")

        firebase_books, firebase_users, firebase_interactions = self.get_firebase_data()

        if firebase_books:
            print(f"Firebase books loaded: {len(firebase_books)}")
        if firebase_interactions:
            print(f"Firebase interactions loaded: {len(firebase_interactions)}")

        # Reset state
        self.collab_enabled = False
        self.use_firebase_popularity = False
        self.firebase_book_popularity = {}
        self.dynamic_interactions_count = 0
        self.dynamic_users = set()
        self.dynamic_books = set()

        # Calculate Firebase popularity first (even if collab is disabled)
        if firebase_interactions and len(firebase_interactions) > 0:
            self._calculate_firebase_popularity(firebase_interactions)

        if not firebase_interactions or len(firebase_interactions) < 20:
            print("Not enough interactions for collaborative filtering (needs >= 20), using fallback mode")
            if firebase_books:
                self.dynamic_books = set(firebase_books.keys())
            return

        # Build interaction matrix
        interaction_df = self.build_interaction_matrix(firebase_interactions)

        if interaction_df.empty:
            print("No valid interactions found, using fallback mode")
            if firebase_books:
                self.dynamic_books = set(firebase_books.keys())
            return

        # Check minimum conditions
        n_users = interaction_df["user_id"].nunique()
        n_books = interaction_df["book_id"].nunique()
        n_interactions = len(interaction_df)

        print(f"Interaction data: {n_users} users, {n_books} books, {n_interactions} interactions")

        if n_users < 5 or n_books < 10 or n_interactions < 20:
            print("Not enough data for collaborative filtering, using fallback mode")
            self.collab_enabled = False
            if firebase_books:
                self.dynamic_books = set(firebase_books.keys())
            return

        # Encode users and books
        self.dynamic_user_encoder = LabelEncoder()
        self.dynamic_book_encoder = LabelEncoder()

        user_ids_encoded = self.dynamic_user_encoder.fit_transform(interaction_df["user_id"])
        book_ids_encoded = self.dynamic_book_encoder.fit_transform(interaction_df["book_id"])

        self.dynamic_users = set(interaction_df["user_id"].unique())
        self.dynamic_books = set(interaction_df["book_id"].unique())
        if firebase_books:
            self.dynamic_books = self.dynamic_books.intersection(set(firebase_books.keys()))

        # Create CSR matrix
        interaction_matrix = csr_matrix(
            (interaction_df["interaction_score"], (user_ids_encoded, book_ids_encoded)),
            shape=(len(self.dynamic_user_encoder.classes_), len(self.dynamic_book_encoder.classes_))
        )

        self.dynamic_interaction_matrix = interaction_matrix

        # Train SVD
        n_components = min(50, len(self.dynamic_book_encoder.classes_) - 1)
        self.dynamic_svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.user_factors = self.dynamic_svd.fit_transform(interaction_matrix)
        self.book_factors = self.dynamic_svd.components_.T

        self.collab_enabled = True
        self.dynamic_interactions_count = n_interactions
        print(f"Collaborative filtering ENABLED: {n_users} users, {n_books} books, {n_interactions} interactions")
        print(f"Popularity source: {'Firebase interactions' if self.use_firebase_popularity else 'Goodreads ratings'}")
        print("=== Refresh Complete ===\n")

    def _calculate_firebase_popularity(self, firebase_interactions):
        try:
            # Build interaction df to calculate popularity
            interaction_list = []
            for interaction_id, interaction_data in firebase_interactions.items():
                interaction_list.append(interaction_data)

            df = pd.DataFrame(interaction_list)
            if df.empty or "bookId" not in df.columns or "score" not in df.columns:
                return

            df = df[["bookId", "score", "decayWeight"]].copy()
            df["decayWeight"] = df["decayWeight"].fillna(1.0)
            df["final_score"] = df["score"] * df["decayWeight"]
            book_popularity = df.groupby("bookId")["final_score"].sum().to_dict()

            # Normalize
            if book_popularity:
                min_score = min(book_popularity.values())
                max_score = max(book_popularity.values())
                if max_score > min_score:
                    self.firebase_book_popularity = {
                        book_id: (score - min_score) / (max_score - min_score)
                        for book_id, score in book_popularity.items()
                    }
                    self.use_firebase_popularity = True
                    print(f"Firebase popularity calculated for {len(self.firebase_book_popularity)} books")
        except Exception as e:
            print(f"Error calculating Firebase popularity: {e}")

    def get_collaborative_scores(self, user_id, candidate_book_ids):
        if not self.collab_enabled:
            return {book_id: None for book_id in candidate_book_ids}

        if user_id not in self.dynamic_users:
            return {book_id: None for book_id in candidate_book_ids}

        try:
            user_idx = self.dynamic_user_encoder.transform([user_id])[0]
            user_vec = self.user_factors[user_idx]

            scores = {}
            for book_id in candidate_book_ids:
                if book_id in self.dynamic_book_encoder.classes_:
                    book_idx = self.dynamic_book_encoder.transform([book_id])[0]
                    book_vec = self.book_factors[book_idx]
                    score = np.dot(user_vec, book_vec)
                    scores[book_id] = score
                else:
                    scores[book_id] = None

            # Normalize scores to [0, 1]
            valid_scores = [s for s in scores.values() if s is not None]
            if valid_scores:
                min_score = min(valid_scores)
                max_score = max(valid_scores)
                if max_score > min_score:
                    for book_id in scores:
                        if scores[book_id] is not None:
                            scores[book_id] = (scores[book_id] - min_score) / (max_score - min_score)

            return scores
        except Exception as e:
            print(f"Error getting collaborative scores: {e}")
            return {book_id: None for book_id in candidate_book_ids}

    def get_firebase_data(self):
        if not self.firebase_initialized:
            print("Warning: Firebase not initialized")
            return None, None, None

        try:
            books_ref = db.reference("/books")
            users_ref = db.reference("/users")
            interactions_ref = db.reference("/interactions")

            books = books_ref.get() or {}
            users = users_ref.get() or {}
            interactions = interactions_ref.get() or {}

            return books, users, interactions
        except Exception as e:
            print(f"Warning: Error fetching Firebase data: {e}")
            return None, None, None

    def normalize_title(self, title):
        if not title:
            return ""
        return title.lower().strip()

    def normalize_author(self, author):
        if not author:
            return ""
        return author.lower().strip()

    def compute_firebase_tfidf_scores(self, app_books_list, target_book_idx):
        """Compute TF-IDF scores directly on Firebase books when no model match"""
        try:
            # Create corpus from Firebase books
            corpus = []
            for book in app_books_list:
                text_parts = [
                    book.get("title", ""),
                    book.get("author", ""),
                    book.get("category", ""),
                    book.get("condition", ""),
                    book.get("language", ""),
                    book.get("locationName", "")
                ]
                corpus.append(" ".join(text_parts))

            # Create TF-IDF vectorizer
            tfidf_vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)

            # Compute cosine similarity for target book
            cosine_sim = cosine_similarity(tfidf_matrix)
            scores = cosine_sim[target_book_idx]

            return scores
        except Exception as e:
            print(f"Error computing Firebase TF-IDF scores: {e}")
            return [0.3] * len(app_books_list)

    def recommend(
        self,
        user_id=None,
        book_id=None,
        book_title=None,
        user_lat=None,
        user_lon=None,
        user_preferences=None,
        top_n=10
    ):
        print("=== Recommendation request received ===")
        print(f"User ID: {user_id}")
        print(f"User preferences: {user_preferences}")
        print(f"User location: {user_lat}, {user_lon}")

        # Get Firebase data
        firebase_books, firebase_users, firebase_interactions = self.get_firebase_data()

        if firebase_books is None:
            print("Firebase not initialized, returning empty list")
            return [], "fallback_no_firebase", {}

        print(f"Got {len(firebase_books)} total books from Firebase")

        # Process Firebase books
        app_books_list = []
        app_books_dict = {}
        for book_key, book_data in firebase_books.items():
            if book_data.get("status") not in ["available"]:
                continue
            if book_data.get("isEbook"):
                continue

            book = {
                "id": book_key,
                "title": book_data.get("title", ""),
                "author": book_data.get("author", ""),
                "cover": book_data.get("cover", ""),
                "condition": book_data.get("condition", "good"),
                "category": book_data.get("category", ""),
                "status": book_data.get("status", "available"),
                "availableForRent": book_data.get("availableForRent", False),
                "availableForExchange": book_data.get("availableForExchange", False),
                "availableForSale": book_data.get("availableForSale", False),
                "ownerId": book_data.get("ownerId", ""),
                "location": book_data.get("location"),
                "locationName": book_data.get("locationName", ""),
                "rentPrice": book_data.get("rentPrice"),
                "sellPrice": book_data.get("sellPrice"),
                "description": book_data.get("description", ""),
                "publishedYear": book_data.get("publishedYear"),
                "pages": book_data.get("pages"),
                "isbn": book_data.get("isbn"),
                "language": book_data.get("language", "English"),
                "quantity": book_data.get("quantity", 1),
                "createdAt": book_data.get("createdAt"),
            }
            app_books_list.append(book)
            app_books_dict[book_key] = book

        print(f"After filtering: {len(app_books_list)} available physical books")

        if not app_books_list:
            print("No available books found in Firebase, returning empty list")
            return [], "fallback_no_books", {}

        # --------------------------
        # Step 1: Determine user's state for mode
        # --------------------------
        has_interactions = False
        if user_id:
            interactions = firebase_interactions or {}
            user_interactions = [
                i for i in interactions.values()
                if i.get("userId") == user_id
            ]
            has_interactions = len(user_interactions) > 0
        
        has_preferences = user_preferences is not None and len(user_preferences) > 0
        has_location = user_lat is not None and user_lon is not None

        # --------------------------
        # Step 2: Calculate all scores for each Firebase book
        # --------------------------
        candidate_book_ids = [b["id"] for b in app_books_list]

        # 2a: Content Score
        # Find target book
        target_book_idx = 0
        if book_id and book_id in app_books_dict:
            for idx, book in enumerate(app_books_list):
                if book["id"] == book_id:
                    target_book_idx = idx
                    break
        elif book_title:
            best_match_idx = 0
            for idx, book in enumerate(app_books_list):
                similarity = self.normalize_title(book["title"]).find(self.normalize_title(book_title))
                if similarity >= 0:
                    best_match_idx = idx
                    break
            target_book_idx = best_match_idx
        else:
            if user_preferences:
                for idx, book in enumerate(app_books_list):
                    if book["category"] in user_preferences:
                        target_book_idx = idx
                        break
        
        content_scores = self.compute_firebase_tfidf_scores(app_books_list, target_book_idx)
        
        # 2b: Collaborative Score
        collab_scores = self.get_collaborative_scores(user_id, candidate_book_ids)
        
        # 2c: Popularity Score
        # Calculate popularity score from Firebase interactions
        popularity_scores = {}
        if self.use_firebase_popularity:
            for book_id in candidate_book_ids:
                popularity_scores[book_id] = self.firebase_book_popularity.get(book_id, None)
        else:
            for book_id in candidate_book_ids:
                popularity_scores[book_id] = None
        
        # 2d: Distance Score
        distance_scores = {}
        for book in app_books_list:
            if has_location and book.get("location"):
                try:
                    book_lat = book["location"]["latitude"]
                    book_lon = book["location"]["longitude"]
                    distance_km = self.get_distance(user_lat, user_lon, book_lat, book_lon)
                    book["distance_km"] = distance_km
                    book["distance"] = f"{distance_km:.1f} km"
                    dist_score = self.distance_score(distance_km)
                    distance_scores[book["id"]] = dist_score
                except Exception as e:
                    distance_scores[book["id"]] = None
                    book["distance"] = "0 km"
            else:
                distance_scores[book["id"]] = None
                book["distance"] = "0 km"
        
        # 2e: Recent Books Score
        recent_scores = {}
        if len(app_books_list) > 0:
            # Get all createdAt timestamps
            timestamps = []
            for book in app_books_list:
                ts = book.get("createdAt")
                if ts and isinstance(ts, (int, float)):
                    timestamps.append(ts)
            
            if timestamps:
                min_ts = min(timestamps)
                max_ts = max(timestamps)
                if max_ts > min_ts:
                    for book in app_books_list:
                        ts = book.get("createdAt")
                        if ts and isinstance(ts, (int, float)):
                            recent_scores[book["id"]] = (ts - min_ts) / (max_ts - min_ts)
                        else:
                            recent_scores[book["id"]] = None
                else:
                    for book in app_books_list:
                        recent_scores[book["id"]] = 1.0  # All same age
            else:
                for book in app_books_list:
                    recent_scores[book["id"]] = None
        
        # 2f: Preferences Score (match user preferences to book category)
        preferences_scores = {}
        for book in app_books_list:
            if has_preferences and book["category"]:
                if book["category"] in user_preferences:
                    preferences_scores[book["id"]] = 1.0
                else:
                    preferences_scores[book["id"]] = 0.0
            else:
                preferences_scores[book["id"]] = None
        
        # 2g: Pretrained Model Score (placeholder for now)
        # For now, we'll set this to None for all books
        pretrained_model_used = False
        matched_to_pretrained_count = 0
        pretrained_scores = {}
        for book in app_books_list:
            pretrained_scores[book["id"]] = None
        
        # --------------------------
        # Step 3: Apply all scores to books
        # --------------------------
        for idx, book in enumerate(app_books_list):
            book["pretrained_model_used"] = pretrained_model_used
            book["pretrained_model_score"] = pretrained_scores[book["id"]]
            book["preferences_score"] = preferences_scores[book["id"]]
            book["content_score"] = float(content_scores[idx])
            book["collaborative_score"] = collab_scores.get(book["id"], None)
            book["popularity_score"] = popularity_scores[book["id"]]
            book["recent_books_score"] = recent_scores[book["id"]]
            book["distance_score"] = distance_scores[book["id"]]
        
        # --------------------------
        # Step 4: Determine mode and calculate hybrid scores
        # --------------------------
        mode = "fallback_no_collaborative"
        if self.collab_enabled and has_interactions:
            mode = "full_hybrid"
        elif not has_interactions and has_preferences:
            mode = "fallback_new_user"
        elif not has_preferences:
            mode = "fallback_no_preferences"
        elif not has_location:
            mode = "fallback_no_location"
        
        # Calculate hybrid score for each book
        for book in app_books_list:
            # Collect available scores
            scores = []
            weights = []
            
            if book.get("pretrained_model_score") is not None:
                scores.append(book["pretrained_model_score"])
                weights.append(0.20)
            
            if mode == "full_hybrid" and book.get("collaborative_score") is not None:
                scores.append(book["collaborative_score"])
                weights.append(0.30)
            
            if book.get("content_score") is not None:
                scores.append(book["content_score"])
                weights.append(0.25)
            
            if book.get("popularity_score") is not None:
                scores.append(book["popularity_score"])
                weights.append(0.15)
            
            if book.get("distance_score") is not None:
                scores.append(book["distance_score"])
                weights.append(0.10)
            
            if mode == "fallback_new_user" and book.get("preferences_score") is not None:
                scores.append(book["preferences_score"])
                weights.append(0.30)
            
            if mode == "fallback_no_preferences" and book.get("recent_books_score") is not None:
                scores.append(book["recent_books_score"])
                weights.append(0.25)
            
            # Normalize weights if sum isn't 1
            total_weight = sum(weights)
            if total_weight > 0:
                normalized_weights = [w / total_weight for w in weights]
                hybrid_score = sum(s * w for s, w in zip(scores, normalized_weights))
            else:
                # If no valid scores, use content score
                hybrid_score = book.get("content_score", 0.0)
            
            book["hybrid_score"] = hybrid_score
        
        # Sort by hybrid score descending and take top_n
        app_books_list.sort(key=lambda x: x["hybrid_score"], reverse=True)
        final_books = app_books_list[:top_n]
        
        # Prepare model_status
        model_status = {
            "pretrained_models_loaded": self.pretrained_models_loaded,
            "firebase_books_used": True,
            "collaborative_enabled": self.collab_enabled,
            "matched_to_pretrained_books": matched_to_pretrained_count,
        }
        
        print(f"Returning {len(final_books)} final recommendations (mode: {mode})")
        print(f"Model status: {model_status}")
        
        return final_books, mode, model_status
