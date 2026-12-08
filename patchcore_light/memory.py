from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class MemoryBank:
    features: np.ndarray
    indices: np.ndarray
    strategy: str
    source_size: int


def _target_size(total: int, ratio: float) -> int:
    if total <= 0:
        raise ValueError("Cannot build a memory bank from zero features")
    return max(1, min(total, int(round(total * ratio))))


def _pairwise_squared_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_norm = np.sum(left * left, axis=1, keepdims=True)
    right_norm = np.sum(right * right, axis=1, keepdims=True).T
    return np.maximum(left_norm + right_norm - 2.0 * left @ right.T, 0.0)


def _farthest_point_indices(features: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    count = min(count, len(features))
    if count == len(features):
        return np.arange(len(features), dtype=np.int64)
    selected = np.empty(count, dtype=np.int64)
    selected[0] = int(rng.integers(0, len(features)))
    min_distances = _pairwise_squared_distance(features, features[selected[:1]]).ravel()
    for position in range(1, count):
        selected[position] = int(np.argmax(min_distances))
        distances = _pairwise_squared_distance(features, features[selected[position:position + 1]]).ravel()
        min_distances = np.minimum(min_distances, distances)
    return selected


def _diverse_pool_indices(
    features: np.ndarray,
    count: int,
    rng: np.random.Generator,
    seed_features: np.ndarray | None = None,
) -> np.ndarray:
    count = min(count, len(features))
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if count == len(features):
        return np.arange(len(features), dtype=np.int64)

    selected = np.empty(count, dtype=np.int64)
    available = np.ones(len(features), dtype=bool)
    if seed_features is not None and len(seed_features) > 0:
        min_distances = _pairwise_squared_distance(features, seed_features).min(axis=1)
    else:
        selected[0] = int(rng.integers(0, len(features)))
        available[selected[0]] = False
        min_distances = _pairwise_squared_distance(features, features[selected[:1]]).ravel()
        start = 1
        for position in range(start, count):
            min_distances[~available] = -1.0
            selected[position] = int(np.argmax(min_distances))
            available[selected[position]] = False
            distances = _pairwise_squared_distance(features, features[selected[position:position + 1]]).ravel()
            min_distances = np.minimum(min_distances, distances)
        return selected

    for position in range(count):
        min_distances[~available] = -1.0
        selected[position] = int(np.argmax(min_distances))
        available[selected[position]] = False
        distances = _pairwise_squared_distance(features, features[selected[position:position + 1]]).ravel()
        min_distances = np.minimum(min_distances, distances)
    return selected


def _append_diverse_from_pool(
    selected_local: list[int],
    local_features: np.ndarray,
    candidate_local: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> None:
    if count <= 0 or len(candidate_local) == 0:
        return
    selected_set = set(selected_local)
    candidate_local = np.asarray(
        [int(index) for index in candidate_local if int(index) not in selected_set],
        dtype=np.int64,
    )
    if len(candidate_local) == 0:
        return
    seed_features = local_features[np.asarray(selected_local, dtype=np.int64)] if selected_local else None
    chosen = _diverse_pool_indices(local_features[candidate_local], min(count, len(candidate_local)), rng, seed_features)
    selected_local.extend(candidate_local[chosen].astype(int).tolist())


def _coreset(features: np.ndarray, count: int, rng: np.random.Generator, config: dict[str, Any]) -> np.ndarray:
    if not bool(config.get("approximate", False)):
        return _farthest_point_indices(features, count, rng)

    # Practical randomized greedy coreset for large MVTec feature banks.
    # A small farthest-point subset is selected from a candidate pool, and the
    # remaining budget is filled with random candidates to keep the target size.
    pool_size = min(len(features), max(1, int(config.get("pool_size", 8192))))
    selection_count = min(count, pool_size, max(1, int(config.get("selection_count", 2048))))
    pool_indices = rng.choice(len(features), size=pool_size, replace=False).astype(np.int64)
    pool_features = features[pool_indices]
    selection_dim = int(config.get("selection_dim", 64))
    if 0 < selection_dim < pool_features.shape[1]:
        dimensions = np.linspace(0, pool_features.shape[1] - 1, selection_dim).round().astype(np.int64)
        pool_features = pool_features[:, dimensions]
    selected_local = _farthest_point_indices(pool_features, selection_count, rng)
    selected = pool_indices[selected_local]
    if len(selected) < count:
        remaining = np.setdiff1d(np.arange(len(features)), selected, assume_unique=False)
        fill = rng.choice(remaining, size=count - len(selected), replace=False)
        selected = np.concatenate([selected, fill.astype(np.int64)])
    return selected


def _nearest_to_centers(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    distances = _pairwise_squared_distance(centers, features)
    selected = np.argmin(distances, axis=1)
    return np.unique(selected.astype(np.int64))


def _kmeans(features: np.ndarray, count: int, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    if count == len(features):
        return np.arange(len(features), dtype=np.int64)
    model = MiniBatchKMeans(
        n_clusters=count,
        batch_size=max(batch_size, count),
        n_init=3,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    model.fit(features)
    selected = _nearest_to_centers(features, model.cluster_centers_)
    if len(selected) < count:
        missing = np.setdiff1d(np.arange(len(features)), selected, assume_unique=False)
        selected = np.concatenate([selected, missing[:count - len(selected)]])
    return selected[:count]


def _allocate_by_cluster(
    counts: np.ndarray,
    dispersion: np.ndarray,
    count: int,
    density_power: float,
    dispersion_weight: float,
) -> np.ndarray:
    cluster_count = len(counts)
    weights = np.power(np.maximum(counts.astype(np.float64), 1.0), density_power)
    weights *= 1.0 + dispersion_weight * dispersion

    allocations = np.zeros(cluster_count, dtype=np.int64)
    non_empty = counts > 0
    allocations[non_empty] = 1
    remaining = count - int(allocations.sum())
    if remaining > 0:
        raw = remaining * weights / (weights.sum() + 1e-12)
        extra = np.floor(raw).astype(np.int64)
        allocations += extra
        remainder = remaining - int(extra.sum())
        if remainder > 0:
            order = np.argsort(-(raw - extra))
            allocations[order[:remainder]] += 1
    return np.minimum(allocations, counts.astype(np.int64))


def _clip_fraction(value: float, lower: float, upper: float) -> float:
    if lower > upper:
        lower, upper = upper, lower
    return min(max(value, lower), upper)


def _candidate_pool_indices(
    total: int,
    pool_size: int,
    rng: np.random.Generator,
    offsets: np.ndarray | None = None,
) -> np.ndarray:
    pool_size = min(total, max(1, pool_size))
    if pool_size >= total:
        return np.arange(total, dtype=np.int64)
    if offsets is None or len(offsets) < 2:
        return rng.choice(total, size=pool_size, replace=False).astype(np.int64)

    selected_parts: list[np.ndarray] = []
    image_count = len(offsets) - 1
    base_quota = max(1, pool_size // image_count)
    for start, end in zip(offsets[:-1], offsets[1:]):
        start = int(start)
        end = int(end)
        if end <= start:
            continue
        quota = min(end - start, base_quota)
        selected_parts.append(rng.choice(np.arange(start, end), size=quota, replace=False).astype(np.int64))

    selected = np.concatenate(selected_parts) if selected_parts else np.empty(0, dtype=np.int64)
    if len(selected) < pool_size:
        remaining = np.setdiff1d(np.arange(total), selected, assume_unique=False)
        fill = rng.choice(remaining, size=pool_size - len(selected), replace=False).astype(np.int64)
        selected = np.concatenate([selected, fill])
    elif len(selected) > pool_size:
        selected = rng.choice(selected, size=pool_size, replace=False).astype(np.int64)
    return selected


def _slice_dimensions(features: np.ndarray, indices: np.ndarray, dimensions: np.ndarray | None) -> np.ndarray:
    sliced = features[indices]
    if dimensions is not None:
        sliced = sliced[:, dimensions]
    return sliced.astype(np.float32, copy=False)


def _hard_refill_indices(
    features: np.ndarray,
    selected_indices: np.ndarray,
    refill_count: int,
    rng: np.random.Generator,
    config: dict[str, Any],
    offsets: np.ndarray | None,
    dimensions: np.ndarray | None,
) -> np.ndarray:
    if refill_count <= 0:
        return np.empty(0, dtype=np.int64)

    total = len(features)
    hard_pool_size = int(config.get("hard_refill_pool_size", 32768))
    candidate_indices = _candidate_pool_indices(
        total=total,
        pool_size=min(total, max(refill_count, hard_pool_size)),
        rng=rng,
        offsets=offsets if bool(config.get("stratified_pool", True)) else None,
    )
    candidate_indices = np.setdiff1d(candidate_indices, selected_indices, assume_unique=False)
    if len(candidate_indices) == 0:
        return np.empty(0, dtype=np.int64)
    if len(selected_indices) == 0:
        return rng.choice(candidate_indices, size=min(refill_count, len(candidate_indices)), replace=False).astype(np.int64)

    selected_features = _slice_dimensions(features, selected_indices, dimensions)
    batch_size = max(1, int(config.get("hard_refill_batch_size", 512)))
    nearest_distances = np.empty(len(candidate_indices), dtype=np.float32)
    for start in range(0, len(candidate_indices), batch_size):
        current = candidate_indices[start:start + batch_size]
        candidate_features = _slice_dimensions(features, current, dimensions)
        distances = _pairwise_squared_distance(candidate_features, selected_features)
        nearest_distances[start:start + len(current)] = distances.min(axis=1).astype(np.float32, copy=False)

    chosen_count = min(refill_count, len(candidate_indices))
    chosen_local = np.argpartition(nearest_distances, kth=len(nearest_distances) - chosen_count)[-chosen_count:]
    chosen_local = chosen_local[np.argsort(-nearest_distances[chosen_local])]
    return candidate_indices[chosen_local].astype(np.int64)


def _density_aware(
    features: np.ndarray,
    count: int,
    batch_size: int,
    rng: np.random.Generator,
    config: dict[str, Any],
    offsets: np.ndarray | None = None,
) -> np.ndarray:
    target_count = count
    if target_count == len(features):
        return np.arange(len(features), dtype=np.int64)

    original_features = features
    hard_refill_fraction = max(0.0, float(config.get("hard_refill_fraction", 0.0)))
    refill_count = int(round(target_count * hard_refill_fraction))
    refill_count = min(max(0, refill_count), max(0, target_count - 1))
    count = target_count - refill_count

    source_indices = np.arange(len(features), dtype=np.int64)
    selection_pool_size = int(config.get("selection_pool_size", 0))
    if 0 < selection_pool_size < len(features):
        pool_size = min(len(features), max(count, selection_pool_size))
        source_indices = _candidate_pool_indices(
            total=len(features),
            pool_size=pool_size,
            rng=rng,
            offsets=offsets if bool(config.get("stratified_pool", True)) else None,
        )
        features = features[source_indices]

    selection_dim = int(config.get("selection_dim", 0))
    if 0 < selection_dim < features.shape[1]:
        dimensions = np.linspace(0, features.shape[1] - 1, selection_dim).round().astype(np.int64)
        selection_features = features[:, dimensions]
    else:
        dimensions = None
        selection_features = features

    requested_clusters = int(config.get("clusters", 0))
    cluster_count = requested_clusters or max(8, min(128, int(np.sqrt(len(selection_features)))))
    cluster_count = min(count, cluster_count, len(selection_features))
    cluster_model = MiniBatchKMeans(
        n_clusters=cluster_count,
        batch_size=max(batch_size, cluster_count),
        n_init=max(1, int(config.get("kmeans_n_init", 3))),
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    labels = cluster_model.fit_predict(selection_features)
    counts = np.bincount(labels, minlength=cluster_count).astype(np.float64)
    distances = np.sum((selection_features - cluster_model.cluster_centers_[labels]) ** 2, axis=1)
    dispersion = np.zeros(cluster_count, dtype=np.float64)
    for cluster_id in range(cluster_count):
        members = labels == cluster_id
        dispersion[cluster_id] = float(np.mean(distances[members])) if np.any(members) else 0.0
    dispersion = dispersion / (dispersion.mean() + 1e-12)

    allocations = _allocate_by_cluster(
        counts=counts,
        dispersion=dispersion,
        count=count,
        density_power=float(config.get("density_power", 0.5)),
        dispersion_weight=float(config.get("dispersion_weight", 1.0)),
    )

    density_fraction = float(config.get("density_fraction", 0.45))
    boundary_fraction = float(config.get("boundary_fraction", 0.15))
    density_fraction = min(max(density_fraction, 0.0), 1.0)
    boundary_fraction = min(max(boundary_fraction, 0.0), 1.0 - density_fraction)
    adaptive_balance = bool(config.get("adaptive_balance", True))
    adaptive_strength = float(config.get("adaptive_strength", 0.20))
    density_fraction_min = float(config.get("density_fraction_min", 0.30))
    density_fraction_max = float(config.get("density_fraction_max", 0.60))
    boundary_fraction_min = float(config.get("boundary_fraction_min", 0.08))
    boundary_fraction_max = float(config.get("boundary_fraction_max", 0.25))
    boundary_quantile_low = float(config.get("boundary_quantile_low", 0.70))
    boundary_quantile_high = float(config.get("boundary_quantile_high", 0.95))
    boundary_quantile_low = _clip_fraction(boundary_quantile_low, 0.0, 1.0)
    boundary_quantile_high = _clip_fraction(boundary_quantile_high, boundary_quantile_low, 1.0)
    density_candidate_multiplier = max(1.0, float(config.get("density_candidate_multiplier", 4.0)))
    boundary_candidate_multiplier = max(1.0, float(config.get("boundary_candidate_multiplier", 4.0)))
    diversity_candidate_multiplier = max(1.0, float(config.get("diversity_candidate_multiplier", 8.0)))

    selected_parts: list[np.ndarray] = []
    for cluster_id, allocation in enumerate(allocations):
        members = np.flatnonzero(labels == cluster_id)
        if len(members) == 0:
            continue
        allocation = int(min(allocation, len(members)))
        local_features = selection_features[members]
        local_distances = distances[members]
        distance_order = np.argsort(local_distances)

        local_density_fraction = density_fraction
        local_boundary_fraction = boundary_fraction
        if adaptive_balance:
            complexity = float(dispersion[cluster_id] / (1.0 + dispersion[cluster_id]))
            shift = adaptive_strength * (complexity - 0.5)
            local_density_fraction = _clip_fraction(
                density_fraction - shift,
                density_fraction_min,
                density_fraction_max,
            )
            local_boundary_fraction = _clip_fraction(
                boundary_fraction + shift,
                boundary_fraction_min,
                boundary_fraction_max,
            )
            if local_density_fraction + local_boundary_fraction > 0.90:
                scale = 0.90 / (local_density_fraction + local_boundary_fraction)
                local_density_fraction *= scale
                local_boundary_fraction *= scale

        dense_count = int(round(allocation * local_density_fraction))
        boundary_count = int(round(allocation * local_boundary_fraction))
        if allocation >= 3 and local_density_fraction > 0:
            dense_count = max(1, dense_count)
        boundary_count = min(boundary_count, allocation - dense_count)
        diversity_count = allocation - dense_count - boundary_count

        selected_local: list[int] = []
        if dense_count > 0:
            dense_pool_size = min(len(members), max(dense_count, int(round(allocation * density_candidate_multiplier))))
            dense_pool = distance_order[:dense_pool_size]
            selected_local.append(int(dense_pool[0]))
            _append_diverse_from_pool(
                selected_local,
                local_features,
                dense_pool[1:],
                dense_count - 1,
                rng,
            )

        if boundary_count > 0:
            low_position = int(np.floor((len(distance_order) - 1) * boundary_quantile_low))
            high_position = int(np.ceil((len(distance_order) - 1) * boundary_quantile_high))
            boundary_candidates = distance_order[low_position:high_position + 1]
            if len(boundary_candidates) == 0:
                boundary_candidates = distance_order[::-1]
            boundary_pool_size = min(
                len(boundary_candidates),
                max(boundary_count, int(round(allocation * boundary_candidate_multiplier))),
            )
            boundary_pool = boundary_candidates[::-1][:boundary_pool_size]
            _append_diverse_from_pool(selected_local, local_features, boundary_pool, boundary_count, rng)

        if diversity_count > 0:
            selected_set = set(selected_local)
            available_order = np.asarray(
                [int(index) for index in distance_order if int(index) not in selected_set],
                dtype=np.int64,
            )
            diversity_pool_size = min(
                len(available_order),
                max(diversity_count, int(round(allocation * diversity_candidate_multiplier))),
            )
            if len(available_order) > diversity_pool_size:
                positions = np.linspace(0, len(available_order) - 1, diversity_pool_size).round().astype(np.int64)
                diversity_pool = available_order[positions]
            else:
                diversity_pool = available_order
            _append_diverse_from_pool(selected_local, local_features, diversity_pool, diversity_count, rng)

        if len(selected_local) < allocation:
            selected_set = set(selected_local)
            fill = [int(index) for index in distance_order if int(index) not in selected_set]
            selected_local.extend(fill[:allocation - len(selected_local)])
        selected_parts.append(members[np.asarray(selected_local[:allocation], dtype=np.int64)])
    selected = np.concatenate(selected_parts) if selected_parts else np.empty(0, dtype=np.int64)
    if len(selected) < count:
        missing = np.setdiff1d(np.arange(len(selection_features)), selected, assume_unique=False)
        fill = rng.choice(missing, size=count - len(selected), replace=False)
        selected = np.concatenate([selected, fill.astype(np.int64)])
    selected_original = source_indices[selected[:count]]
    if refill_count > 0:
        refill = _hard_refill_indices(
            features=original_features,
            selected_indices=selected_original,
            refill_count=refill_count,
            rng=rng,
            config=config,
            offsets=offsets,
            dimensions=dimensions,
        )
        selected_original = np.concatenate([selected_original, refill])
    if len(selected_original) < target_count:
        missing = np.setdiff1d(np.arange(len(original_features)), selected_original, assume_unique=False)
        fill = rng.choice(missing, size=target_count - len(selected_original), replace=False)
        selected_original = np.concatenate([selected_original, fill.astype(np.int64)])
    return selected_original[:target_count]


def build_memory_bank(
    features: np.ndarray,
    config: dict[str, Any],
    offsets: np.ndarray | None = None,
) -> MemoryBank:
    strategy = str(config.get("strategy", "full")).lower()
    ratio = float(config.get("ratio", 1.0))
    seed = int(config.get("seed", 42))
    rng = np.random.default_rng(seed)
    count = _target_size(len(features), ratio)

    if strategy == "full":
        indices = np.arange(len(features), dtype=np.int64)
    elif strategy == "random":
        indices = np.sort(rng.choice(len(features), size=count, replace=False).astype(np.int64))
    elif strategy == "coreset":
        indices = _coreset(features, count, rng, config)
    elif strategy == "kmeans":
        indices = _kmeans(features, count, int(config.get("batch_size", 2048)), rng)
    elif strategy in {"density", "density_aware"}:
        indices = _density_aware(features, count, int(config.get("batch_size", 2048)), rng, config, offsets)
    else:
        raise ValueError(f"Unknown memory strategy: {strategy}")

    return MemoryBank(
        features=np.asarray(features[indices], dtype=np.float32),
        indices=np.asarray(indices, dtype=np.int64),
        strategy=strategy,
        source_size=len(features),
    )
