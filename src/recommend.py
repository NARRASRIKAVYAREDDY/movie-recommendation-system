import os
import joblib
import pandas as pd

from .data_loader import load_datasets

MODEL_PATH = "models/movie_recommender_rf.joblib"

def build_candidate_frame(user_id: int, movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    # Movies already rated by user
    seen_movie_ids = set(ratings[ratings["userId"] == user_id]["movieId"].unique())

    # Global stats
    global_mean = ratings["rating"].mean()
    user_mean = ratings.groupby("userId")["rating"].mean()
    movie_mean = ratings.groupby("movieId")["rating"].mean()

    user_mean_rating = user_mean.get(user_id, global_mean)

    candidates = movies[~movies["movieId"].isin(seen_movie_ids)].copy()
    candidates["user_mean_rating"] = user_mean_rating
    candidates["movie_mean_rating"] = candidates["movieId"].map(movie_mean).fillna(global_mean)

    return candidates

def recommend_for_user(user_id: int, top_n: int = 10):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first with `python -m src.train_model`."
        )

    movies, ratings = load_datasets()
    model = joblib.load(MODEL_PATH)

    candidates = build_candidate_frame(user_id, movies, ratings)
    if candidates.empty:
        raise ValueError(f"No candidate movies found for user {user_id}.")

    X_new = candidates[["genres", "user_mean_rating", "movie_mean_rating"]]
    candidates["predicted_rating"] = model.predict(X_new)

    recs = candidates.sort_values("predicted_rating", ascending=False).head(top_n)
    return recs[["movieId", "title", "predicted_rating"]]

def main():
    movies, ratings = load_datasets()
    # Pick a sample user
    sample_user_id = int(ratings["userId"].iloc[0])
    print(f"Generating recommendations for userId={sample_user_id}...\n")

    recs = recommend_for_user(sample_user_id, top_n=10)
    print(recs.to_string(index=False))

if __name__ == "__main__":
    main()
