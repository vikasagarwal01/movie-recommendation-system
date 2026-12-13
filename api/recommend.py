import os
import pickle
from pathlib import Path

from flask import Flask, jsonify, request


app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "movies-recommender-system"


def load_model():
    with (MODEL_DIR / "movie_dict.pkl").open("rb") as file:
        movies_dict = pickle.load(file)
    with (MODEL_DIR / "similarity.pkl").open("rb") as file:
        similarity = pickle.load(file)

    titles = list(movies_dict["title"].values())
    movie_ids = {title: index for index, title in enumerate(titles)}
    return titles, movie_ids, similarity


@app.route("/api/recommend")
def recommend():
    try:
        titles, movie_ids, similarity = load_model()
        selected = request.args.get("movie")
        if not selected:
            return jsonify(movies=titles)

        if selected not in movie_ids:
            return jsonify(error="Movie not found"), 404

        index = movie_ids[selected]
        distances = similarity[index]
        matches = sorted(
            enumerate(distances),
            reverse=True,
            key=lambda item: item[1],
        )[1:6]
        return jsonify(movies=[titles[item[0]] for item in matches])
    except Exception as error:
        return jsonify(error=str(error)), 500
