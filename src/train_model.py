import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .data_loader import load_datasets

MODEL_PATH = "models/movie_recommender_rf.joblib"
REPORTS_DIR = "reports"
METRICS_PATH = os.path.join(REPORTS_DIR, "metrics.json")

def build_training_frame(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    df = ratings.merge(movies[["movieId", "genres"]], on="movieId", how="left")

    # User mean rating
    user_mean = df.groupby("userId")["rating"].mean().rename("user_mean_rating")
    # Movie mean rating
    movie_mean = df.groupby("movieId")["rating"].mean().rename("movie_mean_rating")

    df = df.join(user_mean, on="userId").join(movie_mean, on="movieId")

    # Drop rows with missing essential fields
    df = df.dropna(subset=["genres", "user_mean_rating", "movie_mean_rating"])

    return df

def main():
    movies, ratings = load_datasets()

    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df = build_training_frame(movies, ratings)

    X = df[["genres", "user_mean_rating", "movie_mean_rating"]]
    y = df["rating"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("genres", OneHotEncoder(handle_unknown="ignore"), ["genres"]),
        ],
        remainder="passthrough",
    )

    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("rf", rf),
        ]
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    rmse = mean_squared_error(y_val, y_pred, squared=False)
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)

    print(f"Hold-out RMSE: {rmse:.4f}")
    print(f"Hold-out MAE:  {mae:.4f}")
    print(f"Hold-out R^2:  {r2:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"✅ Saved model to {MODEL_PATH}")

    metrics = {
        "holdout_rmse": float(rmse),
        "holdout_mae": float(mae),
        "holdout_r2": float(r2),
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✅ Saved metrics to {METRICS_PATH}")

if __name__ == "__main__":
    main()
