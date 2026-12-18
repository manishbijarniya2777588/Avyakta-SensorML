"""
Pure-NumPy / SciPy Isolation Forest, Bounded LOF, Empirical Quantile Calibrator,
Weighted Consensus Detector, and Session-Adaptive + Speed-Normalized Models
designed for 1:1 parity with Android Kotlin inference.
"""
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / float(n))


class IsolationForestModel:
    """Exact Liu et al. (2008) Isolation Forest matching Kotlin IsolationForest.kt."""

    def __init__(self, n_trees: int = 100, subsample_size: int = 256, random_seed: int = 42, max_depth: Optional[int] = None):
        self.n_trees = n_trees
        self.subsample_size = subsample_size
        self.random_seed = random_seed
        self.custom_max_depth = max_depth
        self.max_depth = 0
        self.training_sample_size = 0
        self.means: np.ndarray = np.zeros(0)
        self.stds: np.ndarray = np.ones(0)
        self.trees: List[dict] = []

    def fit(self, X: np.ndarray) -> "IsolationForestModel":
        n, d = X.shape
        self.means = np.mean(X, axis=0)
        stds = np.std(X, axis=0)
        self.stds = np.where(stds < 1e-9, 1.0, stds)

        Xs = (X - self.means) / self.stds
        self.training_sample_size = max(2, min(n, self.subsample_size))
        self.max_depth = self.custom_max_depth or max(1, math.ceil(math.log2(self.training_sample_size)))

        rng = np.random.default_rng(self.random_seed)
        self.trees = []
        for _ in range(self.n_trees):
            if n <= self.training_sample_size:
                sub = Xs
            else:
                idx = rng.choice(n, size=self.training_sample_size, replace=False)
                sub = Xs[idx]
            self.trees.append(self._build_tree(sub, 0, rng))
        return self

    def _build_tree(self, data: np.ndarray, depth: int, rng: np.random.Generator) -> dict:
        n = len(data)
        if depth >= self.max_depth or n <= 1:
            return {"leaf": True, "size": int(n)}

        dims = data.shape[1]
        for f in rng.permutation(dims):
            col = data[:, f]
            lo = float(np.min(col))
            hi = float(np.max(col))
            if hi > lo + 1e-12:
                split_v = lo + float(rng.random()) * (hi - lo)
                mask = col < split_v
                left_data = data[mask]
                right_data = data[~mask]
                if len(left_data) == 0 or len(right_data) == 0:
                    return {"leaf": True, "size": int(n)}
                return {
                    "leaf": False,
                    "f": int(f),
                    "v": float(split_v),
                    "l": self._build_tree(left_data, depth + 1, rng),
                    "r": self._build_tree(right_data, depth + 1, rng),
                }
        return {"leaf": True, "size": int(n)}

    def _tree_paths_batch(self, Xs: np.ndarray, node: dict, depth: int, out: np.ndarray, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        if node["leaf"]:
            out[mask] = float(depth) + _c_factor(node["size"])
            return
        go_left = Xs[:, node["f"]] < node["v"]
        self._tree_paths_batch(Xs, node["l"], depth + 1, out, mask & go_left)
        self._tree_paths_batch(Xs, node["r"], depth + 1, out, mask & (~go_left))

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self.trees or len(X) == 0:
            return np.zeros(len(X))
        Xs = (X - self.means) / self.stds
        n = len(Xs)
        total_paths = np.zeros(n, dtype=np.float64)
        all_mask = np.ones(n, dtype=bool)
        for t in self.trees:
            buf = np.empty(n, dtype=np.float64)
            self._tree_paths_batch(Xs, t, 0, buf, all_mask)
            total_paths += buf
        avg_h = total_paths / float(len(self.trees))
        c = _c_factor(self.training_sample_size)
        if c <= 0.0:
            return np.full(n, 0.5)
        return np.clip(np.power(2.0, -avg_h / c), 0.0, 1.0)

    def to_kotlin_dict(self, schema_version: str = "v1_10d", feature_names: Optional[List[str]] = None) -> dict:
        return {
            "schemaVersion": schema_version,
            "featureNames": feature_names or [],
            "nTrees": self.n_trees,
            "subSampleSize": self.subsample_size,
            "trainingSampleSize": self.training_sample_size,
            "maxDepth": self.max_depth,
            "means": [float(x) for x in self.means],
            "stds": [float(x) for x in self.stds],
            "trees": self.trees,
        }


class BoundedLOFModel:
    """
    Memory-bounded Local Outlier Factor using SciPy cKDTree.
    Supports fit_reference (bounded reference sample size B) + score_batch(X)
    so inference memory is O(B) rather than O(N^2), matching mobile deployment constraints.
    """

    def __init__(self, k_neighbors: int = 10, max_ref_points: int = 2000, random_seed: int = 42):
        self.k_neighbors = k_neighbors
        self.max_ref_points = max_ref_points
        self.random_seed = random_seed
        self.means: np.ndarray = np.zeros(0)
        self.stds: np.ndarray = np.ones(0)
        self.ref_scaled: np.ndarray = np.zeros((0, 0))
        self.tree: Optional[cKDTree] = None
        self.ref_kdist: np.ndarray = np.zeros(0)
        self.ref_lrd: np.ndarray = np.zeros(0)

    def fit(self, X_ref: np.ndarray) -> "BoundedLOFModel":
        n = len(X_ref)
        self.means = np.mean(X_ref, axis=0)
        stds = np.std(X_ref, axis=0)
        self.stds = np.where(stds < 1e-9, 1.0, stds)
        Xs = (X_ref - self.means) / self.stds

        if n > self.max_ref_points:
            rng = np.random.default_rng(self.random_seed)
            idx = rng.choice(n, size=self.max_ref_points, replace=False)
            Xs = Xs[idx]

        self.ref_scaled = Xs
        k = min(self.k_neighbors, len(Xs) - 1)
        self.tree = cKDTree(Xs)
        dists, nbrs = self.tree.query(Xs, k=k + 1)
        dists = dists[:, 1:]
        nbrs = nbrs[:, 1:]
        self.ref_kdist = dists[:, -1]

        # Compute reachability density of each reference point
        reach = np.maximum(self.ref_kdist[nbrs], dists)
        reach_sum = np.sum(reach, axis=1)
        self.ref_lrd = np.where(reach_sum < 1e-12, 1e6, float(k) / reach_sum)
        return self

    def score(self, X_query: np.ndarray) -> np.ndarray:
        if self.tree is None or len(self.ref_scaled) < 4:
            return np.ones(len(X_query))
        Xs = (X_query - self.means) / self.stds
        k = min(self.k_neighbors, len(self.ref_scaled) - 1)
        dists, nbrs = self.tree.query(Xs, k=k)
        if k == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]
        reach = np.maximum(self.ref_kdist[nbrs], dists)
        reach_sum = np.sum(reach, axis=1)
        lrd_q = np.where(reach_sum < 1e-12, 1e6, float(k) / reach_sum)
        mean_nbr_lrd = np.mean(self.ref_lrd[nbrs], axis=1)
        lof = mean_nbr_lrd / np.maximum(lrd_q, 1e-12)
        return np.clip(lof, 0.0, 20.0)


class EmpiricalScoreCalibrator:
    """Maps raw IF or LOF scores monotonically to empirical percentiles [0, 1] fit strictly on validation/baseline data."""

    def __init__(self, grid_size: int = 101):
        self.grid_size = grid_size
        self.quantiles: np.ndarray = np.linspace(0.0, 1.0, grid_size)
        self.ref_values: np.ndarray = np.zeros(grid_size)

    def fit(self, raw_scores: np.ndarray) -> "EmpiricalScoreCalibrator":
        self.ref_values = np.quantile(raw_scores, self.quantiles)
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        return np.interp(raw_scores, self.ref_values, self.quantiles, left=0.0, right=1.0)
