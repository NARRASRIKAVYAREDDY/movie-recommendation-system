# Movie Recommendation System (Random Forest + EDA)

This repository implements a **Movie Recommendation System**:

- Predict user ratings for movies using a **RandomForestRegressor**
- Recommend top-N movies based on highest predicted rating
- Include **EDA (Exploratory Data Analysis)** with clear visualizations

It is designed as a project that shows:
- Data cleaning & feature engineering
- Supervised learning for recommendations
- Practical evaluation metrics
- Basic visualization and reporting
- Organized, reproducible code structure

## Expected Dataset

Place MovieLens-style CSVs in:

- `data/raw/movies.csv` – columns: `movieId`, `title`, `genres`
- `data/raw/ratings.csv` – columns: `userId`, `movieId`, `rating`

## Project Structure

```text
movie-recommender-ml/
├─ data/
│  ├─ raw/                    # movies.csv, ratings.csv
│  ├─ processed/
│  │  ├─ plots/               # EDA charts (auto-generated)
│  │  └─ .gitkeep
├─ models/
│  └─ movie_recommender_rf.joblib
├─ src/
│  ├─ data_loader.py
│  ├─ eda.py
│  ├─ train_model.py
│  └─ recommend.py
├─ requirements.txt
└─ README.md
```

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Add your data:

```text
data/raw/movies.csv
data/raw/ratings.csv
```

3. Run EDA (optional but recommended):

```bash
python -m src.eda
```

This generates plots in `data/processed/plots/`.

4. Train the model:

```bash
python -m src.train_model
```

This will:
- Merge movies + ratings
- Engineer simple features (user/movie mean rating, genres)
- Train a RandomForestRegressor
- Save metrics to `reports/metrics.json` (created by script)
- Save model to `models/movie_recommender_rf.joblib`

5. Get recommendations for a sample user:

```bash
python -m src.recommend
```

This:
- Loads the trained model
- Picks a sample user from the dataset
- Prints top-N recommended movies with predicted ratings

This project shows you understand **ML-based recommendations** using tools consistent with your other projects (Random Forests, preprocessing, metrics, EDA).
