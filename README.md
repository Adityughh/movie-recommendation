# 🎬 Movie Recommendation System

A collaborative filtering recommendation engine using user-user, item-item, and **SVD matrix factorization** on MovieLens 1M (stored in PostgreSQL). SVD outperformed neighborhood methods by **11% RMSE** and best handles cold-start via regularized latent factors.

## 📌 Overview

Implements and compares three recommendation algorithms on MovieLens 1M (1 million ratings, 6,000+ users, 4,000+ movies):

| Method | RMSE | Notes |
|--------|------|-------|
| User-User CF | ~0.943 | Similarity-based |
| Item-Item CF | ~0.932 | Item similarity |
| **SVD (Ours)** | **~0.873** | **Best: -11% RMSE** |

## 🏗️ Architecture

```
MovieLens 1M Dataset (PostgreSQL)
         │
         ▼
┌─────────────────────────────┐
│   Collaborative Filtering   │
│  ┌───────┐ ┌───────┐        │
│  │ U-U CF│ │ I-I CF│        │
│  └───────┘ └───────┘        │
│  ┌─────────────────┐        │
│  │  SVD (Matrix    │ ← Best │
│  │  Factorization) │        │
│  └─────────────────┘        │
└─────────────────────────────┘
         │
         ▼
Flask REST API
(/recommend, /similar, /user-profile)
```

## 🛠️ Tech Stack

- **Algorithms:** SVD (Scikit-learn TruncatedSVD + custom), User-User CF, Item-Item CF
- **Database:** PostgreSQL + SQLAlchemy
- **API:** Flask
- **Data Processing:** Pandas, NumPy, SciPy
- **Evaluation:** RMSE, MAE, Precision@K, Recall@K

## 📁 Project Structure

```
movie-recommendation/
├── recommenders/
│   ├── svd.py                # SVD matrix factorization
│   ├── user_cf.py            # User-user collaborative filtering
│   ├── item_cf.py            # Item-item collaborative filtering
│   └── base.py               # Abstract base recommender
├── db/
│   ├── schema.sql            # PostgreSQL schema
│   ├── models.py             # SQLAlchemy models
│   └── loader.py             # MovieLens data loader
├── api/
│   └── app.py                # Flask REST API
├── evaluation/
│   └── metrics.py            # RMSE, MAE, Precision@K
├── notebooks/
│   └── analysis.ipynb        # Comparison & visualizations
├── scripts/
│   └── load_movielens.py     # Data ingestion script
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone https://github.com/Adityughh/movie-recommendation.git
cd movie-recommendation
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Setup DB
psql -U postgres -c "CREATE DATABASE movielens;"
psql -U postgres -d movielens -f db/schema.sql

# Download MovieLens 1M from https://grouplens.org/datasets/movielens/1m/
# and place in data/ml-1m/
python scripts/load_movielens.py --data-dir data/ml-1m/
```

## 🚂 Training

```bash
# Train all models and compare
python recommenders/svd.py --train --factors 50
python recommenders/user_cf.py --train --neighbors 40
python recommenders/item_cf.py --train --neighbors 30
```

## 🚀 API

```bash
flask --app api/app run --port 5001
```

### Get Recommendations

```bash
curl "http://localhost:5001/recommend?user_id=1&n=10&method=svd"
```

**Response:**
```json
{
  "user_id": 1,
  "method": "svd",
  "recommendations": [
    {"movie_id": 318, "title": "Shawshank Redemption", "predicted_rating": 4.8},
    {"movie_id": 858, "title": "Godfather", "predicted_rating": 4.7}
  ]
}
```

### Similar Movies

```bash
curl "http://localhost:5001/similar?movie_id=318&n=5"
```

## 📄 License

MIT License
