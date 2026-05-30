# =============================================================================
# download_data.py — Auto-download TMDB 5000 Dataset
# =============================================================================
# Run this ONCE before launching the app:
#   python download_data.py
# =============================================================================

import os
import urllib.request
import zipfile

DATA_DIR = "data"

# Direct download links for the TMDB 5000 dataset files
# (These are hosted as GitHub releases in this project for reliability)
FILES = {
    "tmdb_5000_movies.csv":  "https://raw.githubusercontent.com/dsrscientist/dataset1/master/tmdb_5000_movies.csv",
    "tmdb_5000_credits.csv": "https://raw.githubusercontent.com/dsrscientist/dataset1/master/tmdb_5000_credits.csv",
}

# Fallback: Kaggle instructions
KAGGLE_NOTE = """
─────────────────────────────────────────────────────────
If automatic download fails, get the dataset manually:

1. Go to: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
2. Download both CSV files
3. Place them inside the  data/  folder:
     data/tmdb_5000_movies.csv
     data/tmdb_5000_credits.csv
─────────────────────────────────────────────────────────
"""


def download_file(url, dest_path):
    print(f"  Downloading {os.path.basename(dest_path)} ...", end=" ")
    try:
        urllib.request.urlretrieve(url, dest_path)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"done ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"FAILED — {e}")
        return False


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    all_ok = True
    for filename, url in FILES.items():
        dest = os.path.join(DATA_DIR, filename)
        if os.path.exists(dest):
            print(f"  ✅ {filename} already exists — skipping.")
            continue
        ok = download_file(url, dest)
        if not ok:
            all_ok = False

    if all_ok:
        print("\n✅ Dataset ready in 'data/' folder.")
        print("   Next step → Run:  python build_model.py")
    else:
        print(KAGGLE_NOTE)


if __name__ == "__main__":
    main()
