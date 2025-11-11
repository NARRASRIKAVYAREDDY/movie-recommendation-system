import os
import matplotlib.pyplot as plt
import pandas as pd
from .data_loader import load_datasets

PLOTS_DIR = "data/processed/plots"

def ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)

def plot_rating_distribution(ratings: pd.DataFrame):
    ensure_plots_dir()
    plt.figure()
    plt.hist(ratings["rating"], bins=10)
    plt.title("Distribution of Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "rating_distribution.png"))
    plt.close()

def plot_top_rated_movies(movies: pd.DataFrame, ratings: pd.DataFrame, top_n: int = 10):
    ensure_plots_dir()
    counts = ratings["movieId"].value_counts().head(top_n)
    top = movies[movies["movieId"].isin(counts.index)].copy()
    top = top.merge(counts.rename("count"), left_on="movieId", right_index=True)
    top = top.sort_values("count", ascending=False)

    plt.figure()
    plt.bar(range(len(top)), top["count"])
    plt.xticks(range(len(top)), top["title"], rotation=45, ha="right")
    plt.title(f"Top {top_n} Most Rated Movies")
    plt.xlabel("Movie")
    plt.ylabel("Number of Ratings")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "top_rated_movies.png"))
    plt.close()

def plot_avg_rating_by_genre(movies: pd.DataFrame, ratings: pd.DataFrame):
    ensure_plots_dir()
    merged = ratings.merge(movies[["movieId", "genres"]], on="movieId", how="left")
    merged["genres"] = merged["genres"].fillna("")
    exploded = merged.assign(genre=merged["genres"].str.split("|")).explode("genre")
    exploded["genre"] = exploded["genre"].str.strip()
    exploded = exploded[exploded["genre"] != ""]
    if exploded.empty:
        return

    genre_mean = exploded.groupby("genre")["rating"].mean().sort_values(ascending=False)

    plt.figure()
    plt.bar(range(len(genre_mean)), genre_mean.values)
    plt.xticks(range(len(genre_mean)), genre_mean.index, rotation=45, ha="right")
    plt.title("Average Rating by Genre")
    plt.xlabel("Genre")
    plt.ylabel("Average Rating")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "avg_rating_by_genre.png"))
    plt.close()

def main():
    movies, ratings = load_datasets()
    print("Movies shape:", movies.shape)
    print("Ratings shape:", ratings.shape)
    print("Ratings summary:")
    print(ratings["rating"].describe())

    plot_rating_distribution(ratings)
    plot_top_rated_movies(movies, ratings)
    plot_avg_rating_by_genre(movies, ratings)

    print(f"✅ EDA plots saved to {PLOTS_DIR}")

if __name__ == "__main__":
    main()
