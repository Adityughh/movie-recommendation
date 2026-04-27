"""
Item-Item Collaborative Filtering Recommender.
Finds similar items via cosine similarity on the transposed rating matrix.
"""
import numpy as np
import pickle
from typing import List, Tuple
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ItemCFRecommender:
    def __init__(self, n_neighbors: int = 30):
        self.n_neighbors = n_neighbors
        self.user_map = {}
        self.item_map = {}
        self.idx_to_item = {}
        self.R = None
        self.item_sim = None

    def fit(self, ratings: List[Tuple]) -> "ItemCFRecommender":
        users = sorted(set(r[0] for r in ratings))
        items = sorted(set(r[1] for r in ratings))
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {m: i for i, m in enumerate(items)}
        self.idx_to_item = {i: m for m, i in self.item_map.items()}

        n_u, n_i = len(users), len(items)
        self.R = np.zeros((n_u, n_i), dtype=np.float32)
        for user_id, movie_id, rating in ratings:
            self.R[self.user_map[user_id], self.item_map[movie_id]] = rating

        print("Computing item-item similarity matrix...")
        self.item_sim = cosine_similarity(csr_matrix(self.R).T)
        return self

    def recommend(self, user_id, n: int = 10, seen_items: set = None) -> List[Tuple]:
        u = self.user_map.get(user_id)
        if u is None:
            return []
        rated = np.where(self.R[u] > 0)[0]
        scores = {}
        for i in range(self.R.shape[1]):
            movie_id = self.idx_to_item[i]
            if self.R[u, i] > 0:
                continue
            sims = self.item_sim[i, rated]
            ratings = self.R[u, rated]
            top_k = np.argsort(sims)[::-1][:self.n_neighbors]
            scores[movie_id] = np.dot(sims[top_k], ratings[top_k]) / (sims[top_k].sum() + 1e-9)
        return sorted(scores.items(), key=lambda x: -x[1])[:n]

    def similar_items(self, movie_id, n: int = 5) -> List[dict]:
        i = self.item_map.get(movie_id)
        if i is None:
            return []
        sims = self.item_sim[i]
        top = np.argsort(sims)[::-1][1:n + 1]
        return [{"movie_id": self.idx_to_item[j], "similarity": round(float(sims[j]), 4)} for j in top]

    def save(self, path: str = "models/item_cf.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "ItemCFRecommender":
        with open(path, "rb") as f:
            return pickle.load(f)
