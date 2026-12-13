import ast
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.porter import PorterStemmer


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def parse_names(value):
    return [item["name"] for item in ast.literal_eval(value)]


def parse_cast(value):
    return [item["name"] for item in ast.literal_eval(value)[:3]]


def parse_directors(value):
    for item in ast.literal_eval(value):
        if item["job"] == "Director":
            return [item["name"]]
    return []


movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
credits = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv")

movies = movies.merge(credits, on="title")
movies = movies.drop_duplicates(subset=["title"])
movies = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]]
movies["genres"] = movies["genres"].apply(parse_names)
movies["keywords"] = movies["keywords"].apply(parse_names)
movies["cast"] = movies["cast"].apply(parse_cast)
movies["crew"] = movies["crew"].apply(parse_directors)
movies["overview"] = movies["overview"].fillna("").apply(lambda value: value.split())

for column in ("genres", "keywords", "cast", "crew"):
    movies[column] = movies[column].apply(
        lambda values: [value.replace(" ", "") for value in values]
    )

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

model_data = movies[["movie_id", "title", "tags"]].copy()
model_data["tags"] = model_data["tags"].apply(lambda values: " ".join(values))

stemmer = PorterStemmer()
model_data["tags"] = model_data["tags"].apply(
    lambda text: " ".join(stemmer.stem(word) for word in text.split()).lower()
)

vectorizer = CountVectorizer(max_features=5000, stop_words="english")
vectors = vectorizer.fit_transform(model_data["tags"]).toarray()
similarity = cosine_similarity(vectors)

with (BASE_DIR / "movie_dict.pkl").open("wb") as file:
    pickle.dump(model_data.to_dict(), file)

with (BASE_DIR / "similarity.pkl").open("wb") as file:
    pickle.dump(similarity, file)

print(f"Built model for {len(model_data)} movies.")
