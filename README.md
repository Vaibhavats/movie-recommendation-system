# 🎬 CineMatch — Movie Recommendation System

> A content-based movie recommendation engine built with Python, scikit-learn, and Streamlit.
> Uses the **TMDB 5000 Movies** dataset to recommend similar films based on genres, cast, keywords, and plot.

---

## 📸 Demo Preview

```
┌──────────────────────────────────────────────────────────────┐
│  🎬 CineMatch  —  AI-Powered Movie Recommendations           │
├──────────────────────────────────────────────────────────────┤
│  🔍  [Search: "The Dark Knight"    ▼]  [Results: 10]  [✨ Go]│
├──────────────────────────────────────────────────────────────┤
│  🎯 Selected Movie                                           │
│  ┌─────────┐  The Dark Knight                               │
│  │ [poster]│  ⭐ 8.3   📅 2008                              │
│  │         │  Overview: When the menace known as the        │
│  └─────────┘  Joker wreaks havoc on Gotham City...          │
├──────────────────────────────────────────────────────────────┤
│  🍿 Top 10 Recommendations                                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │[Batman   │  │[The Dark │  │[Batman   │  │[Avengers │    │
│  │ Begins]  │  │ Knight   │  │  v Super]│  │  ]       │    │
│  │⭐7.9 2005│  │ Rises]   │  │⭐6.9 2016│  │⭐7.3 2012│    │
│  │🎯 87%    │  │⭐8.4 2012│  │🎯 72%    │  │🎯 68%    │    │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘    │
└──────────────────────────────────────────────────────────────┘
```

---

## 🗂️ Project Structure

```
movie_recommender/
│
├── app.py               ← Streamlit frontend (run this!)
├── model.py             ← ML pipeline: preprocessing, vectorization, similarity
├── build_model.py       ← One-time script to build model artifacts
├── download_data.py     ← One-time script to download the dataset
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
│
├── data/                ← (auto-created) dataset files
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
│
└── model_artifacts/     ← (auto-created) saved model files
    ├── movies.pkl        ← cleaned DataFrame
    └── similarity.pkl    ← cosine similarity matrix
```

---

## ⚙️ Step-by-Step Setup

### Step 1 — Clone / Download the project
```bash
cd movie_recommender
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Download the dataset
```bash
python download_data.py
```
> If this fails, download manually from [Kaggle TMDB dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and place both CSV files in `data/`.

### Step 4 — Build the model
```bash
python build_model.py
```
> This preprocesses the data and saves the similarity matrix. Takes ~20-30 seconds.

### Step 5 — Launch the app
```bash
streamlit run app.py
```
> Opens in your browser at `http://localhost:8501`

---

## 🌐 Bonus: Add Movie Posters (TMDB API)

1. Get a free API key at [themoviedb.org](https://www.themoviedb.org/settings/api)
2. Set it as an environment variable:

**Mac/Linux:**
```bash
export TMDB_API_KEY="your_api_key_here"
streamlit run app.py
```
**Windows (Command Prompt):**
```cmd
set TMDB_API_KEY=your_api_key_here
streamlit run app.py
```

---

## 🧠 How It Works

### Algorithm: Content-Based Filtering

Content-based filtering recommends movies **similar to what you already like**, based on their attributes — not on what other users rated.

### Pipeline

```
Raw CSV Data
    │
    ▼
Feature Engineering
    ├── overview  (plot description, tokenized)
    ├── genres    (Action, Drama, ...)
    ├── keywords  (tags like "based-on-novel")
    ├── cast      (top 5 actors)
    └── director
    │
    ▼
Combined "tags" string per movie
    │
    ▼
CountVectorizer (Bag of Words, 5000 features)
    │  Each movie → 5000-dim vector of word counts
    ▼
Cosine Similarity Matrix (4800 × 4800)
    │  similarity[i][j] = how similar movie i is to movie j
    ▼
Recommendation Function
    │  Given movie X → sort all movies by similarity[X] → top N
    ▼
Results displayed in Streamlit UI
```

### Why Cosine Similarity?

> Two movies may have different total words in their descriptions (one has a long overview, one short). Cosine similarity **ignores magnitude** and only looks at direction — i.e., the proportion of shared features — making it ideal for text comparison.

### Formula

```
               A · B
sim(A, B) = ─────────────
            ||A|| × ||B||
```

- **A · B** = dot product (sum of element-wise products)
- **||A||** = magnitude (length) of vector A
- Result: a value between 0 (no overlap) and 1 (identical)

---

## 📊 Sample Output

Query: `"The Dark Knight"`

| # | Movie | Rating | Year | Match |
|---|-------|--------|------|-------|
| 1 | Batman Begins | ⭐ 7.9 | 2005 | 87% |
| 2 | The Dark Knight Rises | ⭐ 8.4 | 2012 | 85% |
| 3 | Batman v Superman | ⭐ 6.9 | 2016 | 72% |
| 4 | The Avengers | ⭐ 7.3 | 2012 | 68% |
| 5 | Iron Man | ⭐ 7.9 | 2008 | 65% |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.9+ |
| ML Library | scikit-learn |
| Data | pandas, numpy |
| Dataset | TMDB 5000 Movies |
| Frontend | Streamlit |
| Posters | TMDB API (optional) |

---

## 💡 Ideas to Extend

- [ ] **Collaborative Filtering** — Use user ratings from MovieLens + SVD/ALS
- [ ] **Hybrid System** — Combine content + collaborative scores
- [ ] **Genre filter** — Let users filter recommendations by genre
- [ ] **Mood-based search** — "Show me something funny" → NLP intent parsing
- [ ] **Deploy to cloud** — Streamlit Community Cloud (free)

---

## 📄 Dataset Credits

- [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) — Kaggle
- [The Movie Database (TMDB)](https://www.themoviedb.org/) — for posters and metadata

---

*Built for internship assignment — demonstrating ML fundamentals, data preprocessing, and full-stack deployment.*
