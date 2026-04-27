"""
User-User Collaborative Filtering Recommender.
Finds similar users via cosine similarity and aggregates their ratings.
"""
import numpy as np
import pickle
from typing import List, Tuple
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class UserCFRecommender:
    def __init__(self, n_neighbors: int = 40):
        self.n_neighbors = n_neighbors
        self.user_map = {}
        self.item_map = {}
        self.R = None          # user-item rating matrix
        self.sim_matrix = None # user-user similarity

    def fit(self, ratings: List[Tuple]) -> "UserCFRecommender":
        users = sorted(set(r[0] for r in ratings))
        items = sorted(set(r[1] for r in ratings))
        self.user_map = {u: i for i, u in enumerate(users)}
        self.item_map = {m: i for i, m in enumerate(items)}
        self.idx_to_item = {i: m for m, i in self.item_map.items()}

        n_u, n_i = len(users), len(items)
        self.R = np.zeros((n_u, n_i), dtype=np.float32)
        for user_id, movie_id, rating in ratings:
            self.R[self.user_map[user_id], self.item_map[movie_id]] = rating

        print("Computing user-user similarity matrix...")
        self.sim_matrix = cosine_similarity(csr_matrix(self.R))
        return self

    def recommend(self, user_id, n: int = 10, seen_items: set = None) -> List[Tuple]:
        u = self.user_map.get(user_id)
        if u is None:
            return []
        seen_items = seen_items or set()
        sims = self.sim_matrix[u]
        neighbors = np.argsort(sims)[::-1][1:self.n_neighbors + 1]
        neighbor_sims = sims[neighbors]

        scores = {}
        for i in range(self.R.shape[1]):
            movie_id = self.idx_to_item[i]
            if movie_id in seen_items or self.R[u, i] > 0:
                continue
            neighbor_ratings = self.R[neighbors, i]
            mask = neighbor_ratings > 0
            if mask.sum() == 0:
                continue
            scores[movie_id] = np.dot(neighbor_sims[mask], neighbor_ratings[mask]) / (neighbor_sims[mask].sum() + 1e-9)

        return sorted(scores.items(), key=lambda x: -x[1])[:n]

    def save(self, path: str = "models/user_cf.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "UserCFRecommender":
        with open(path, "rb") as f:
            return pickle.load(f)
