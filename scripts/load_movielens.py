"""
Load MovieLens 1M dataset into PostgreSQL.

Download from: https://grouplens.org/datasets/movielens/1m/
Place extracted files in data/ml-1m/

Usage:
    python scripts/load_movielens.py --data-dir data/ml-1m/
"""
import argparse
import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()


def load(data_dir: str):
    engine = create_engine(os.getenv("DATABASE_URL"))

    # Movies
    movies = pd.read_csv(
        f"{data_dir}/movies.dat", sep="::", engine="python",
        names=["movie_id", "title", "genres"], encoding="latin-1"
    )
    movies.to_sql("movies", engine, if_exists="replace", index=False)
    print(f"Loaded {len(movies)} movies")

    # Users
    users = pd.read_csv(
        f"{data_dir}/users.dat", sep="::", engine="python",
        names=["user_id", "gender", "age", "occupation", "zip"]
    )
    users.to_sql("users", engine, if_exists="replace", index=False)
    print(f"Loaded {len(users)} users")

    # Ratings
    ratings = pd.read_csv(
        f"{data_dir}/ratings.dat", sep="::", engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )
    ratings.to_sql("ratings", engine, if_exists="replace", index=False, chunksize=10000)
    print(f"Loaded {len(ratings)} ratings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/ml-1m")
    args = parser.parse_args()
    load(args.data_dir)
