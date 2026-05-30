# =============================================================================
# app.py — Streamlit Frontend for Movie Recommendation System
# =============================================================================
# Run with:
#   streamlit run app.py
# =============================================================================

import streamlit as st
import pandas as pd
import os
from model import load_model, build_model, recommend

# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# Custom CSS Styling
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    /* Dark cinema-themed background */
    .stApp {
        background: linear-gradient(135deg, #0d0d0d 0%, #1a1a2e 50%, #0d0d0d 100%);
        color: #f0f0f0;
    }

    /* Header banner */
    .hero-banner {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
        background: linear-gradient(90deg, #e50914 0%, #b20710 100%);
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(229, 9, 20, 0.4);
    }
    .hero-banner h1 {
        font-size: 3rem;
        font-weight: 700;
        color: white;
        margin: 0;
        letter-spacing: -1px;
    }
    .hero-banner p {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
        margin: 0.5rem 0 0;
    }

    /* Movie cards */
    .movie-card {
        background: linear-gradient(145deg, #1e1e2e, #16213e);
        border: 1px solid rgba(229, 9, 20, 0.2);
        border-radius: 14px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .movie-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 28px rgba(229, 9, 20, 0.25);
        border-color: rgba(229, 9, 20, 0.5);
    }
    .movie-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.4rem;
        line-height: 1.3;
    }
    .movie-meta {
        font-size: 0.8rem;
        color: #aaa;
        margin-bottom: 0.5rem;
    }
    .movie-overview {
        font-size: 0.82rem;
        color: #ccc;
        line-height: 1.5;
        display: -webkit-box;
        -webkit-line-clamp: 4;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .rating-badge {
        display: inline-block;
        background: linear-gradient(90deg, #e50914, #ff6b35);
        color: white;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .year-badge {
        display: inline-block;
        background: rgba(255,255,255,0.1);
        color: #ccc;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
    }
    .sim-badge {
        display: inline-block;
        background: rgba(229, 9, 20, 0.15);
        color: #e50914;
        border: 1px solid rgba(229, 9, 20, 0.3);
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Search box */
    .stSelectbox > div > div {
        background: #1e1e2e;
        border: 1px solid rgba(229, 9, 20, 0.4);
        border-radius: 10px;
        color: white;
    }
    .stButton > button {
        background: linear-gradient(90deg, #e50914, #b20710);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2.5rem;
        font-size: 1rem;
        font-weight: 600;
        font-family: 'Outfit', sans-serif;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 20px rgba(229, 9, 20, 0.5);
    }

    /* Section headers */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #fff;
        margin: 1.5rem 0 1rem;
        padding-left: 0.5rem;
        border-left: 4px solid #e50914;
    }

    /* No-poster placeholder */
    .no-poster {
        width: 100%;
        aspect-ratio: 2/3;
        background: linear-gradient(145deg, #1e1e2e, #252540);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 2.5rem;
        margin-bottom: 0.8rem;
    }

    /* Divider */
    hr { border-color: rgba(255,255,255,0.08); }

    /* Streamlit default overrides */
    .block-container { padding-top: 1rem; max-width: 1300px; }
    h2, h3 { color: white; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Load Model (with caching so it only loads once)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_model():
    """Load or build model artifacts (cached across sessions)."""
    movies, similarity = load_model()
    if movies is None:
        st.info("⚙️  Building model for the first time — this may take ~30 seconds...")
        movies, similarity = build_model()
    return movies, similarity


# ─────────────────────────────────────────────────────────────
# Hero Banner
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <h1>🎬 CineMatch</h1>
    <p>AI-Powered Movie Recommendations · Content-Based Filtering</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Check for model artifacts
# ─────────────────────────────────────────────────────────────
if not os.path.exists("model_artifacts/movies.pkl"):
    st.error("⚠️  Model not built yet.")
    st.markdown("""
    **Quick Start:**
    ```bash
    python download_data.py   # Step 1: Download dataset
    python build_model.py     # Step 2: Build model
    streamlit run app.py      # Step 3: Launch app
    ```
    """)
    st.stop()

# ─────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────
with st.spinner("🎬 Loading recommendation engine..."):
    movies, similarity = get_model()

all_titles = movies["title"].sort_values().tolist()


# ─────────────────────────────────────────────────────────────
# Search UI
# ─────────────────────────────────────────────────────────────
col_search, col_n, col_btn = st.columns([4, 1.2, 1.2])

with col_search:
    selected_movie = st.selectbox(
        "🔍 Search for a movie",
        options=[""] + all_titles,
        index=0,
        placeholder="Type a movie title...",
        label_visibility="collapsed",
    )

with col_n:
    top_n = st.slider("Results", min_value=5, max_value=20, value=10, step=1)

with col_btn:
    st.write("")  # vertical align
    recommend_btn = st.button("✨ Recommend", use_container_width=True)


# ─────────────────────────────────────────────────────────────
# Show Selected Movie Details
# ─────────────────────────────────────────────────────────────
if selected_movie:
    movie_row = movies[movies["title"] == selected_movie].iloc[0]

    st.markdown('<div class="section-header">🎯 Selected Movie</div>', unsafe_allow_html=True)

    c1, c2 = st.columns([1, 3])
    with c1:
        # Try to show poster (if TMDB_API_KEY is set)
        from model import fetch_poster
        poster = fetch_poster(int(movie_row["movie_id"]))
        if poster:
            st.image(poster, use_container_width=True)
        else:
            st.markdown('<div class="no-poster">🎬</div>', unsafe_allow_html=True)

    with c2:
        st.markdown(f"### {movie_row['title']}")
        st.markdown(
            f'<span class="rating-badge">⭐ {round(float(movie_row["vote_average"]), 1)}</span>'
            f'<span class="year-badge">📅 {str(movie_row["release_date"])[:4]}</span>',
            unsafe_allow_html=True
        )
        st.markdown(f"**{int(movie_row['vote_count']):,}** votes")
        st.write("")
        st.markdown(f"**Overview:**")
        # Reconstruct overview from list-of-words (stored in 'overview' col)
        overview = movie_row.get("overview", "No overview available.")
        st.markdown(f"*{overview}*")

    st.markdown("---")


# ─────────────────────────────────────────────────────────────
# Recommendations
# ─────────────────────────────────────────────────────────────
if recommend_btn:
    if not selected_movie:
        st.warning("⚠️  Please select a movie first.")
    else:
        with st.spinner(f"🤖 Finding {top_n} movies similar to *{selected_movie}*..."):
            results = recommend(selected_movie, movies, similarity, top_n=top_n)

        if not results:
            st.error("Movie not found. Please try another title.")
        else:
            st.markdown(
                f'<div class="section-header">🍿 Top {len(results)} Recommendations for "{selected_movie}"</div>',
                unsafe_allow_html=True
            )

            # Display in a 4-column grid
            cols_per_row = 4
            for row_start in range(0, len(results), cols_per_row):
                row_results = results[row_start : row_start + cols_per_row]
                cols = st.columns(cols_per_row)

                for col, movie in zip(cols, row_results):
                    with col:
                        # Poster image
                        if movie["poster_url"]:
                            st.image(movie["poster_url"], use_container_width=True)
                        else:
                            st.markdown('<div class="no-poster">🎞</div>', unsafe_allow_html=True)

                        # Movie info card
                        st.markdown(f"""
                        <div class="movie-card">
                            <div class="movie-title">{movie['title']}</div>
                            <div style="margin-bottom:0.5rem">
                                <span class="rating-badge">⭐ {movie['vote_average']}</span>
                                <span class="year-badge">{movie['release_date']}</span>
                            </div>
                            <div style="margin-bottom:0.5rem">
                                <span class="sim-badge">🎯 {movie['similarity']}% match</span>
                            </div>
                            <div class="movie-overview">{movie['overview'][:200]}...</div>
                        </div>
                        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# How it works section (collapsed)
# ─────────────────────────────────────────────────────────────
with st.expander("🧠 How does CineMatch work?"):
    st.markdown("""
    ### Content-Based Filtering — Step by Step

    **1. Feature Engineering**
    For every movie, we combine multiple text features into a single "tags" string:
    - 📖 **Overview** — the plot description
    - 🎭 **Genres** — Action, Drama, Comedy, etc.
    - 🔑 **Keywords** — thematic tags like "based-on-novel", "space"
    - 🎬 **Top 5 Cast** — main actors (spaces removed to treat as one token)
    - 🎥 **Director** — the film's director

    **2. CountVectorizer (Bag of Words)**
    Each movie's tags string is converted into a 5000-dimensional vector
    where each dimension counts how often a specific word appears.

    **3. Cosine Similarity**
    We calculate the cosine similarity between every pair of movies.
    - Score of **1.0** = identical tags
    - Score of **0.0** = completely different

    **4. Top-N Retrieval**
    When you pick a movie, we look up its row in the similarity matrix,
    sort all other movies by score, and return the top N.

    **Formula:**
    ```
    similarity(A, B) = (A · B) / (||A|| × ||B||)
    ```

    This approach is fast, explainable, and works without any user history!
    """)

# Footer
st.markdown("---")
st.markdown(
    "<center style='color:#555; font-size:0.85rem;'>Built with ❤️ using Python · scikit-learn · Streamlit · TMDB Dataset</center>",
    unsafe_allow_html=True
)
