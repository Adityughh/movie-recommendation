"""Flask REST API for movie recommendations."""
import os
from flask import Flask, jsonify, request
from flask_cors import CORS

from recommenders.svd import SVDRecommender
from recommenders.user_cf import UserCFRecommender
from recommenders.item_cf import ItemCFRecommender

app = Flask(__name__)
CORS(app)

# Load models at startup
models = {}
try:
    models["svd"] = SVDRecommender.load("models/svd.pkl")
    models["user_cf"] = UserCFRecommender.load("models/user_cf.pkl")
    models["item_cf"] = ItemCFRecommender.load("models/item_cf.pkl")
    print("All models loaded.")
except Exception as e:
    print(f"Warning: {e}")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": list(models.keys())})


@app.route("/recommend")
def recommend():
    user_id = request.args.get("user_id", type=int)
    n = request.args.get("n", default=10, type=int)
    method = request.args.get("method", default="svd")

    if user_id is None:
        return jsonify({"error": "user_id required"}), 400
    if method not in models:
        return jsonify({"error": f"method must be one of {list(models.keys())}"}), 400

    recs = models[method].recommend(user_id, n=n)
    return jsonify({
        "user_id": user_id,
        "method": method,
        "recommendations": [
            {"movie_id": mid, "predicted_rating": round(score, 3)}
            for mid, score in recs
        ],
    })


@app.route("/similar")
def similar_movies():
    movie_id = request.args.get("movie_id", type=int)
    n = request.args.get("n", default=5, type=int)
    if movie_id is None:
        return jsonify({"error": "movie_id required"}), 400
    if "item_cf" not in models:
        return jsonify({"error": "Item-CF model not loaded"}), 503
    similar = models["item_cf"].similar_items(movie_id, n=n)
    return jsonify({"movie_id": movie_id, "similar": similar})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
