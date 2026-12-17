"""Evaluate movie recommenders with global time cutoffs on MovieLens 1M."""

import argparse
import hashlib
import io
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


SOURCE = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
ROOT = Path(__file__).resolve().parent
K = 20
MIN_HISTORY = 3
LIKE = 4.0
HALF_LIFE_DAYS = 180
NEIGHBORS = 40
SHRINKAGE = 10
SEED = 20261216
REGULARIZATION = (0.001, 0.01, 0.1, 1.0)
HEAD_CAPS = (20, 18, 16, 14, 12, 10, 8)
FEATURES = ("popularity", "recent_popularity", "like_rate", "userknn",
            "genre_affinity", "recent_genre_affinity")
STATIC = (0, 2, 3, 4)
FULL = tuple(range(len(FEATURES)))
DISCOUNT = 1 / np.log2(np.arange(2, K + 2))


@dataclass(frozen=True)
class Ratings:
    user: np.ndarray
    item: np.ndarray
    stars: np.ndarray
    time: np.ndarray
    genres: np.ndarray
    users: int


@dataclass
class Snapshot:
    info: dict
    users: np.ndarray
    eligible: np.ndarray
    seen: np.ndarray
    positive: np.ndarray
    head: np.ndarray
    user_history: np.ndarray
    item_features: np.ndarray
    user_features: np.ndarray

    def candidates(self, index):
        return np.flatnonzero(self.eligible & ~self.seen[index])

    def features(self, index, items):
        return np.column_stack((self.item_features[items], self.user_features[index][:, items].T))


def timestamp_text(unix_time):
    return datetime.fromtimestamp(int(unix_time), timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_archive(path):
    if path.exists():
        archive = path.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            archive = response.read()
    digest = hashlib.sha256(archive).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"MovieLens archive mismatch. Expected {DATA_SHA256}, got {digest}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive)
    return archive


def load_ratings(archive):
    with ZipFile(io.BytesIO(archive)) as package:
        with package.open("ml-1m/movies.dat") as raw:
            movie_rows = (line.rstrip("\r\n").split("::") for line in io.TextIOWrapper(raw, encoding="latin-1"))
            movies = sorted((int(raw_id), genre_string) for raw_id, _, genre_string in movie_rows)
        with package.open("ml-1m/ratings.dat") as raw:
            records = np.asarray([tuple(map(int, line.split("::")))
                                  for line in io.TextIOWrapper(raw, encoding="ascii")])
    raw_users, raw_movies, stars, time = records.T
    raw_catalog = np.asarray([movie for movie, _ in movies])
    user_ids, user = np.unique(raw_users, return_inverse=True)
    item = np.searchsorted(raw_catalog, raw_movies)
    if np.any(item == len(raw_catalog)) or np.any(raw_catalog[item] != raw_movies):
        raise ValueError("Rating references a movie absent from metadata")
    genre_map = {name: idx for idx, name in enumerate(sorted({
        name for _, genre_string in movies for name in genre_string.split("|")
    }))}
    genres = np.zeros((len(movies), len(genre_map)), dtype=np.float32)
    for idx, (_, genre_string) in enumerate(movies):
        for name in genre_string.split("|"):
            genres[idx, genre_map[name]] = 1
    if len(np.unique(user * len(genres) + item)) != len(records):
        raise ValueError("Duplicate user/movie ratings would need a separate history policy")
    if np.any((stars < 1) | (stars > 5)):
        raise ValueError("Ratings outside the MovieLens scale")
    order = np.lexsort((item, user, time))
    return Ratings(user[order], item[order], stars[order], time[order], genres, len(user_ids))


def normalize_rows(matrix):
    return matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1e-8)


def user_neighbors(liked, users):
    overlap = liked[users] @ liked.T
    length = np.sqrt(liked.sum(axis=1))
    norm = length[users, None] * length[None, :]
    similarity = overlap / np.maximum(norm, 1) * overlap / (overlap + SHRINKAGE)
    similarity[np.arange(len(users)), users] = 0
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :NEIGHBORS]
    sparse = np.zeros_like(similarity)
    np.put_along_axis(sparse, neighbors, np.take_along_axis(similarity, neighbors, axis=1), axis=1)
    return normalize_rows(sparse)


def make_snapshot(data, start, stop, name):
    """Construct every feature from strictly pre-cutoff observations."""
    n_movies = len(data.genres)
    past = int(np.searchsorted(data.time, start, side="left"))
    end = int(np.searchsorted(data.time, stop, side="left"))
    ph_user, ph_item = data.user[:past], data.item[:past]
    liked_past = data.stars[:past] >= LIKE
    age = (start - data.time[:past]) / 86400
    weights = np.exp2(-age / HALF_LIFE_DAYS).astype(np.float32)
    history = np.bincount(ph_user, minlength=data.users)
    item_count = np.bincount(ph_item, minlength=n_movies)
    eligible = item_count > 0

    window_like = data.stars[past:end] >= LIKE
    like_users = data.user[past:end][window_like]
    like_items = data.item[past:end][window_like]
    warm_item = eligible[like_items]
    warm_user = history[like_users] >= MIN_HISTORY
    rankable = warm_item & warm_user
    users = np.unique(like_users[rankable])
    if not len(users):
        raise ValueError(f"{name}: no eligible users with a positive target")
    local = np.full(data.users, -1)
    local[users] = np.arange(len(users))
    positive = np.zeros((len(users), n_movies), dtype=bool)
    positive[local[like_users[rankable]], like_items[rankable]] = True

    seen = np.zeros_like(positive)
    rows_with_history = local[ph_user] >= 0
    seen[local[ph_user[rows_with_history]], ph_item[rows_with_history]] = True
    if np.any(positive & seen):
        raise ValueError("Future target overlaps with user's historical items")

    liked = np.zeros((data.users, n_movies), dtype=np.float32)
    liked[ph_user[liked_past], ph_item[liked_past]] = 1
    recent_liked = np.zeros_like(liked)
    recent_liked[ph_user[liked_past], ph_item[liked_past]] = weights[liked_past]
    neighbors = user_neighbors(liked, users)
    collaborative = neighbors @ liked
    genre_weight = normalize_rows(data.genres)
    genre_affinity = normalize_rows(liked[users] @ data.genres) @ genre_weight.T
    recent_affinity = normalize_rows(recent_liked[users] @ data.genres) @ genre_weight.T
    popularity_recent = np.bincount(ph_item, weights=weights, minlength=n_movies)
    positive_count = np.bincount(ph_item[liked_past], minlength=n_movies)
    smoothed_rate = (positive_count + 10 * liked_past.mean()) / (item_count + 10)
    item_features = np.column_stack((np.log1p(item_count), np.log1p(popularity_recent), smoothed_rate))
    user_features = np.stack((np.log1p(100 * collaborative), genre_affinity, recent_affinity), axis=1)

    head = np.zeros(n_movies, dtype=bool)
    popular = np.argsort(-item_count, kind="stable")[:int(np.ceil(0.2 * eligible.sum()))]
    head[popular] = True
    candidate_count = eligible.sum() - seen.sum(axis=1)
    if candidate_count.min() < K:
        raise ValueError("A ranking snapshot has fewer candidates than K")
    info = {
        "name": name, "start": timestamp_text(start), "stop_exclusive": timestamp_text(stop),
        "past_ratings": past, "window_ratings": end - past,
        "window_positives": len(like_users), "cold_item_positives": int((~warm_item).sum()),
        "low_history_positives_among_warm_items": int((warm_item & ~warm_user).sum()),
        "target_positives": int(rankable.sum()), "eligible_movies": int(eligible.sum()),
        "head_movies": int(head.sum()), "head_positives": int(head[like_items[rankable]].sum()),
        "evaluated_users": len(users), "median_candidates": float(np.median(candidate_count)),
        "median_targets": float(np.median(positive.sum(axis=1))),
    }
    return Snapshot(info, users, eligible, seen, positive, head, history[users], item_features, user_features)


def sample_training(snapshot, rng):
    x, y = [], []
    for index, positive in enumerate(snapshot.positive):
        targets = np.flatnonzero(positive)
        pool = snapshot.candidates(index)
        negatives = pool[~positive[pool]]
        sampled = rng.choice(negatives, min(8 * len(targets), len(negatives)), replace=False)
        x.append(snapshot.features(index, np.concatenate((targets, sampled))))
        y.append(np.repeat([1., 0.], [len(targets), len(sampled)]))
    return np.vstack(x), np.concatenate(y)


@dataclass(frozen=True)
class LogisticRanker:
    columns: tuple
    mean: np.ndarray
    scale: np.ndarray
    beta: np.ndarray

    def score(self, features):
        return ((features[:, self.columns] - self.mean) / self.scale) @ self.beta[1:] + self.beta[0]


def fit_logistic(data, targets, columns, penalty):
    """Fit standardized L2-penalized logistic regression by damped Newton steps."""
    matrix = data[:, columns]
    mean, scale = matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 1e-8)
    design = np.column_stack((np.ones(len(matrix)), (matrix - mean) / scale))
    ridge = np.diag([0.] + [penalty] * len(columns))
    coefficient = np.zeros(design.shape[1])

    def objective(value):
        logits = design @ value
        return np.mean(np.logaddexp(0, logits) - targets * logits) + 0.5 * value @ ridge @ value

    for _ in range(80):
        logits = design @ coefficient
        probability = np.exp(-np.logaddexp(0, -logits))
        gradient = design.T @ (probability - targets) / len(design) + ridge @ coefficient
        if np.max(np.abs(gradient)) < 1e-8:
            return LogisticRanker(columns, mean, scale, coefficient)
        curvature = probability * (1 - probability)
        hessian = design.T @ (design * curvature[:, None]) / len(design) + ridge
        direction = np.linalg.solve(hessian, gradient)
        old_loss = objective(coefficient)
        step = 1.
        while objective(coefficient - step * direction) > old_loss - 1e-4 * step * (gradient @ direction):
            step *= 0.5
            if step < 1e-12:
                raise RuntimeError("Logistic line search did not improve the objective")
        coefficient -= step * direction
    raise RuntimeError("Logistic solver did not converge")


def evaluate(snapshot, score, max_head=K):
    rows = []
    unique = np.zeros_like(snapshot.head)
    for index, user in enumerate(snapshot.users):
        candidates = snapshot.candidates(index)
        scores = score(snapshot.features(index, candidates))
        if not np.all(np.isfinite(scores)):
            raise ValueError("Nonfinite score")
        ranked = candidates[np.argsort(-scores, kind="stable")]
        if max_head < K:
            heads = snapshot.head[ranked]
            permitted = ~heads | (np.cumsum(heads) <= max_head)
            ranked = ranked[permitted]
        top = ranked[:K]
        if len(top) != K:
            raise ValueError("Insufficient tail inventory for quota")
        hit = snapshot.positive[index, top]
        relevant = int(snapshot.positive[index].sum())
        tail_targets = int((snapshot.positive[index] & ~snapshot.head).sum())
        tail_hits = int((hit & ~snapshot.head[top]).sum())
        unique[top] = True
        rows.append((int(user), hit.sum() / relevant,
                     (DISCOUNT @ hit) / DISCOUNT[:min(K, relevant)].sum(),
                     tail_hits / tail_targets if tail_targets else np.nan, snapshot.head[top].mean(),
                     int(snapshot.user_history[index])))
    return np.asarray(rows), unique


def summarize(values, coverage):
    tail = values[:, 3]
    has_tail = np.isfinite(tail)
    groups = []
    for label, subset in (("3-30", values[:, 5] <= 30), ("31+", values[:, 5] > 30)):
        groups.append({"history": label, "user_windows": int(subset.sum()),
                       "ndcg": float(values[subset, 2].mean()) if subset.any() else None})
    return {
        "users": int(len(np.unique(values[:, 0]))), "user_windows": len(values),
        "recall": float(values[:, 1].mean()), "ndcg": float(values[:, 2].mean()),
        "tail_recall": float(tail[has_tail].mean()) if np.any(has_tail) else None,
        "tail_user_windows": int(has_tail.sum()), "head_exposure": float(values[:, 4].mean()),
        "coverage": coverage, "ndcg_by_history": groups,
    }


def paired_interval(a, b, seed):
    """Bootstrap users with replacement while keeping each user's windows together."""
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("The summary rows are not aligned by user and evaluation window")
    _, inverse = np.unique(a[:, 0], return_inverse=True)
    totals = np.bincount(inverse, weights=a[:, 2] - b[:, 2])
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(totals), size=(4000, len(totals)))
    differences = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(differences, (0.025, 0.975))
    return {"delta": float((a[:, 2] - b[:, 2]).mean()), "lo95": float(lo), "hi95": float(hi)}


def run(data):
    quantiles = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.925)
    bounds = [int(data.time[int(q * len(data.time))]) for q in quantiles] + [int(data.time[-1] + 1)]
    names = ("train_1", "train_2", "train_3", "train_4", "train_5", "validation", "test_1", "test_2")
    rng = np.random.default_rng(SEED)
    train_x, train_y, timeline = [], [], []
    for name, start, stop in zip(names[:5], bounds[:5], bounds[1:6]):
        snapshot = make_snapshot(data, start, stop, name)
        print(name, snapshot.info["start"], snapshot.info["evaluated_users"], flush=True)
        timeline.append(snapshot.info)
        features, targets = sample_training(snapshot, rng)
        train_x.append(features)
        train_y.append(targets)
    train_x, train_y = np.vstack(train_x), np.concatenate(train_y)
    validation = make_snapshot(data, bounds[5], bounds[6], "validation")
    timeline.append(validation.info)
    print("validation", validation.info["start"], validation.info["evaluated_users"], flush=True)
    tuning, selected_models = {}, {}
    for method, columns in (("LogisticNoTime", STATIC), ("LogisticTime", FULL)):
        options = []
        for penalty in REGULARIZATION:
            fitted = fit_logistic(train_x, train_y, columns, penalty)
            rows, unique = evaluate(validation, fitted.score)
            options.append((penalty, fitted, summarize(rows, float(unique.sum() / validation.eligible.sum()))))
        penalty, model, _ = max(options, key=lambda option: option[2]["ndcg"])
        tuning[method] = [{"l2": opt[0], **opt[2]} for opt in options]
        selected_models[method] = (penalty, model)

    score_validation = selected_models["LogisticTime"][1].score
    cap_scores = []
    for cap in HEAD_CAPS:
        rows, unique = evaluate(validation, score_validation, max_head=cap)
        cap_scores.append({"cap": cap, **summarize(rows, float(unique.sum() / validation.eligible.sum()))})
    minimum = cap_scores[0]["ndcg"] * 0.95
    viable = [policy for policy in cap_scores if policy["ndcg"] >= minimum]
    chosen_cap = max(viable, key=lambda policy: (policy["tail_recall"], policy["ndcg"]))["cap"]

    val_x, val_y = sample_training(validation, rng)
    fit_x, fit_y = np.vstack((train_x, val_x)), np.concatenate((train_y, val_y))
    final = {name: fit_logistic(fit_x, fit_y, model.columns, penalty)
             for name, (penalty, model) in selected_models.items()}
    score_models = {
        "MostPop": lambda x: x[:, 0], "RecentPop": lambda x: x[:, 1],
        "UserKNN": lambda x: x[:, 3], "LogisticNoTime": final["LogisticNoTime"].score,
        "LogisticTime": final["LogisticTime"].score, "HeadCap": final["LogisticTime"].score,
    }
    all_rows = {name: [] for name in score_models}
    all_unique = {name: np.zeros(len(data.genres), dtype=bool) for name in score_models}
    final_universe = np.zeros(len(data.genres), dtype=bool)
    by_window = {}
    for name, start, stop in zip(names[6:], bounds[6:8], bounds[7:]):
        snapshot = make_snapshot(data, start, stop, name)
        print(name, snapshot.info["start"], snapshot.info["evaluated_users"], flush=True)
        timeline.append(snapshot.info)
        final_universe |= snapshot.eligible
        by_window[name] = {}
        for method, score in score_models.items():
            rows, unique = evaluate(snapshot, score, max_head=chosen_cap if method == "HeadCap" else K)
            all_rows[method].append(rows)
            all_unique[method] |= unique
            by_window[name][method] = summarize(rows, float(unique.sum() / snapshot.eligible.sum()))

    pool = {method: np.vstack(parts) for method, parts in all_rows.items()}
    aggregate = {name: summarize(values, float(all_unique[name].sum() / final_universe.sum()))
                 for name, values in pool.items()}
    comparisons = [("LogisticTime", "LogisticNoTime"), ("LogisticTime", "UserKNN"),
                   ("LogisticTime", "RecentPop"), ("HeadCap", "LogisticTime")]
    return {
        "dataset": {"url": SOURCE, "sha256": DATA_SHA256, "ratings": len(data.time),
                    "users": data.users, "catalog_movies": len(data.genres),
                    "rated_movies": int(len(np.unique(data.item))), "genre_features": data.genres.shape[1],
                    "duplicates": 0, "positives": int((data.stars >= LIKE).sum()),
                    "density": float(len(data.time) / (data.users * len(np.unique(data.item)))),
                    "first": timestamp_text(data.time[0]), "last": timestamp_text(data.time[-1]),
                    "rating_counts": {str(k): int((data.stars == k).sum()) for k in range(1, 6)}},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "settings": {"k": K, "seed": SEED, "positive_rating": LIKE, "min_user_history": MIN_HISTORY,
                     "half_life_days": HALF_LIFE_DAYS, "neighbors": NEIGHBORS, "shrinkage": SHRINKAGE,
                     "targets_in_initial_training": int(train_y.sum()), "initial_training_rows": len(train_y),
                     "targets_in_final_training": int(fit_y.sum()), "final_training_rows": len(fit_y)},
        "snapshots": timeline, "tuning": tuning, "cap_validation": cap_scores, "chosen_cap": chosen_cap,
        "selected_l2": {name: penalty for name, (penalty, _) in selected_models.items()},
        "standardized_coefficients": {
            name: {FEATURES[i]: float(w) for i, w in zip(model.columns, model.beta[1:])}
            for name, model in final.items()},
        "test_by_window": by_window, "test": aggregate,
        "paired_test_ndcg": [
            {"a": a, "b": b, **paired_interval(pool[a], pool[b], SEED + i + 1)}
            for i, (a, b) in enumerate(comparisons)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data" / "ml-1m.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "metrics.json")
    args = parser.parse_args()
    report = run(load_ratings(get_archive(args.archive)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
