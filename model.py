# =============================================================================
# model.py — Core Recommendation Engine
# =============================================================================
# This file handles:
#   1. Loading and preprocessing the TMDB dataset
#   2. Feature engineering (combining genres, cast, keywords, etc.)
#   3. Vectorization using CountVectorizer (Bag of Words)
#   4. Cosine Similarity calculation
#   5. Recommendation function
# =============================================================================

import pandas as pd
import numpy as np
import ast
import os
import pickle
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────────────────
# TMDB API config (optional — for fetching posters)
# ─────────────────────────────────────────────────────────────
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")  # Set your key as an env variable
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# ─────────────────────────────────────────────────────────────
# Helper functions to parse JSON-like list columns
# ─────────────────────────────────────────────────────────────

def parse_list_column(text):
    """Convert stringified list-of-dicts → plain list of names."""
    try:
        items = ast.literal_eval(text)
        return [item["name"] for item in items]
    except Exception:
        return []


def parse_top_cast(text, top_n=5):
    """Extract only the top N cast members."""
    try:
        cast = ast.literal_eval(text)
        return [member["name"] for member in cast[:top_n]]
    except Exception:
        return []


def parse_director(text):
    """Extract director name from crew column."""
    try:
        crew = ast.literal_eval(text)
        for member in crew:
            if member.get("job") == "Director":
                return [member["name"]]
        return []
    except Exception:
        return []


def clean_name(name):
    """Remove spaces from names so 'Scarlett Johansson' → 'ScarlettJohansson'.
    This ensures multi-word names are treated as a single token."""
    return name.replace(" ", "")


# ─────────────────────────────────────────────────────────────
# STEP 1: Load dataset
# ─────────────────────────────────────────────────────────────

def load_data():
    """
    Load the TMDB movies dataset.
    Returns a merged DataFrame with relevant columns.
    """
    movies_path = "data/tmdb_5000_movies.csv"
    credits_path = "data/tmdb_5000_credits.csv"

    if not os.path.exists(movies_path) or not os.path.exists(credits_path):
        raise FileNotFoundError(
            "Dataset files not found. Please run: python download_data.py"
        )

    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # Merge on movie title
    movies = movies.merge(credits, on="title")

    # Keep only the columns we need
    movies = movies[[
        "movie_id", "title", "overview", "genres",
        "keywords", "cast", "crew", "vote_average",
        "vote_count", "release_date", "runtime"
    ]]

    print(f"✅ Loaded {len(movies)} movies.")
    return movies


# ─────────────────────────────────────────────────────────────
# STEP 2: Preprocess & Feature Engineering
# ─────────────────────────────────────────────────────────────

def preprocess(movies):
    """
    Clean data and engineer the 'tags' feature used for similarity.

    The 'tags' column combines:
      - overview (plot description)
      - genres
      - keywords
      - top 5 cast members
      - director
    """
    # Drop rows with missing values in key columns
    movies = movies.dropna(subset=["overview", "genres"]).copy()

    # Parse JSON-like string columns into Python lists
    movies["genres"]   = movies["genres"].apply(parse_list_column)
    movies["keywords"] = movies["keywords"].apply(parse_list_column)
    movies["cast"]     = movies["cast"].apply(parse_top_cast)
    movies["director"] = movies["crew"].apply(parse_director)

    # Tokenize overview: split into list of words
    movies["overview"] = movies["overview"].apply(
        lambda x: x.split() if isinstance(x, str) else []
    )

    # Remove spaces inside names to avoid confusion
    # e.g. "Tom Hanks" → "TomHanks" (so it's one token, not two)
    movies["genres"]   = movies["genres"].apply(lambda x: [clean_name(i) for i in x])
    movies["keywords"] = movies["keywords"].apply(lambda x: [clean_name(i) for i in x])
    movies["cast"]     = movies["cast"].apply(lambda x: [clean_name(i) for i in x])
    movies["director"] = movies["director"].apply(lambda x: [clean_name(i) for i in x])

    # Combine all features into a single 'tags' string
    movies["tags"] = (
        movies["overview"] +
        movies["genres"] +
        movies["keywords"] +
        movies["cast"] +
        movies["director"]
    )
    movies["tags"] = movies["tags"].apply(lambda x: " ".join(x).lower())

    # Keep only what we need for the app
    result = movies[["movie_id", "title", "tags", "overview",
                      "vote_average", "vote_count", "release_date", "runtime"]]
    result = result.reset_index(drop=True)

    print(f"✅ Preprocessed {len(result)} movies.")
    return result


# ─────────────────────────────────────────────────────────────
# STEP 3: Vectorize + Compute Similarity
# ─────────────────────────────────────────────────────────────

def build_similarity(movies):
    """
    Vectorize the 'tags' column using CountVectorizer and compute
    a pairwise cosine similarity matrix.

    CountVectorizer:
      - Converts text into a matrix of token counts
      - max_features=5000 keeps the top 5000 most common words
      - stop_words='english' removes common words like 'the', 'is', etc.

    Cosine Similarity:
      - Measures the angle between two vectors
      - Value of 1 = identical, 0 = completely different
    """
    cv = CountVectorizer(max_features=5000, stop_words="english")

    # Shape: (num_movies, 5000) — each row is a movie's word-count vector
    vectors = cv.fit_transform(movies["tags"]).toarray()

    # Compute similarity between every pair of movies
    # Shape: (num_movies, num_movies)
    similarity = cosine_similarity(vectors)

    print(f"✅ Similarity matrix built: {similarity.shape}")
    return similarity


# ─────────────────────────────────────────────────────────────
# STEP 4: Recommendation Function
# ─────────────────────────────────────────────────────────────

def recommend(movie_title, movies, similarity, top_n=10):
    """
    Given a movie title, return the top N most similar movies.

    How it works:
      1. Find the index of the input movie in our DataFrame
      2. Get its similarity scores with every other movie
      3. Sort by score (descending)
      4. Return the top N results (excluding itself)

    Returns:
        List of dicts with keys: title, overview, vote_average,
        vote_count, release_date, runtime, movie_id, poster_url
    """
    # Case-insensitive title matching
    title_lower = movies["title"].str.lower()
    matches = movies[title_lower == movie_title.lower()]

    if matches.empty:
        # Try partial match if exact match fails
        matches = movies[title_lower.str.contains(movie_title.lower(), na=False)]

    if matches.empty:
        return []

    idx = matches.index[0]

    # Get (index, similarity_score) pairs, sorted by score
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip index 0 (the movie itself, similarity = 1.0)
    sim_scores = sim_scores[1 : top_n + 1]

    results = []
    for i, score in sim_scores:
        row = movies.iloc[i]
        poster = fetch_poster(int(row["movie_id"]))
        results.append({
            "title":        row["title"],
            "overview":     row["overview"],
            "vote_average": round(float(row["vote_average"]), 1),
            "vote_count":   int(row["vote_count"]),
            "release_date": str(row["release_date"])[:4],   # just the year
            "runtime":      row["runtime"],
            "movie_id":     int(row["movie_id"]),
            "poster_url":   poster,
            "similarity":   round(score * 100, 1),          # as percentage
        })

    return results


# ─────────────────────────────────────────────────────────────
# STEP 5: Fetch Poster from TMDB API (optional)
# ─────────────────────────────────────────────────────────────

def fetch_poster(movie_id):
    """
    Fetch movie poster URL from TMDB API.
    Returns None if API key is not set or request fails.
    """
    if not TMDB_API_KEY:
        return None
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        data = response.json()
        path = data.get("poster_path")
        if path:
            return TMDB_IMAGE_BASE + path
    except Exception:
        pass
    return None


# ─────────────────────────────────────────────────────────────
# STEP 6: Save / Load model artifacts
# ─────────────────────────────────────────────────────────────

def save_model(movies, similarity, path="model_artifacts"):
    """Persist the processed DataFrame and similarity matrix to disk."""
    os.makedirs(path, exist_ok=True)
    movies.to_pickle(f"{path}/movies.pkl")
    with open(f"{path}/similarity.pkl", "wb") as f:
        pickle.dump(similarity, f)
    print(f"✅ Model saved to '{path}/'")


def load_model(path="model_artifacts"):
    """Load pre-built model artifacts from disk."""
    movies_path = f"{path}/movies.pkl"
    sim_path    = f"{path}/similarity.pkl"

    if not os.path.exists(movies_path) or not os.path.exists(sim_path):
        return None, None

    movies = pd.read_pickle(movies_path)
    with open(sim_path, "rb") as f:
        similarity = pickle.load(f)

    print(f"✅ Model loaded from '{path}/'")
    return movies, similarity


# ─────────────────────────────────────────────────────────────
# Build pipeline: run everything end-to-end
# ─────────────────────────────────────────────────────────────

def build_model():
    """Full pipeline: load → preprocess → vectorize → save."""
    raw    = load_data()
    movies = preprocess(raw)
    sim    = build_similarity(movies)
    save_model(movies, sim)
    return movies, sim
