import os
import pandas as pd

MOVIES_PATH = "data/raw/movies.csv"
RATINGS_PATH = "data/raw/ratings.csv"

def load_datasets(movies_path: str = MOVIES_PATH, ratings_path: str = RATINGS_PATH):
    if not os.path.exists(movies_path):
        raise FileNotFoundError(f"{movies_path} not found. Please add movies.csv")
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(f"{ratings_path} not found. Please add ratings.csv")

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    # Basic cleanup
    movies.columns = [c.strip() for c in movies.columns]
    ratings.columns = [c.strip() for c in ratings.columns]

    # Ensure expected cols exist
    for col in ["movieId", "title", "genres"]:
        if col not in movies.columns:
            raise ValueError(f"Column '{col}' missing in movies.csv")

    for col in ["userId", "movieId", "rating"]:
        if col not in ratings.columns:
            raise ValueError(f"Column '{col}' missing in ratings.csv")

    return movies, ratings
