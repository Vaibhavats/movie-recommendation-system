# =============================================================================
# build_model.py — Preprocess Dataset & Build Model Artifacts
# =============================================================================
# Run this ONCE after downloading the data:
#   python build_model.py
#
# This will create:
#   model_artifacts/movies.pkl       ← cleaned movie DataFrame
#   model_artifacts/similarity.pkl   ← cosine similarity matrix
# =============================================================================

import time
from model import build_model

if __name__ == "__main__":
    print("=" * 55)
    print("  🎬  Movie Recommender — Build Pipeline")
    print("=" * 55)

    start = time.time()
    movies, similarity = build_model()
    elapsed = time.time() - start

    print(f"\n⏱  Finished in {elapsed:.1f} seconds.")
    print(f"📊  Movies indexed: {len(movies)}")
    print(f"🧮  Similarity matrix: {similarity.shape}")
    print("\n✅  Ready! Launch the app with:")
    print("      streamlit run app.py")
