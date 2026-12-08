# -*- coding: utf-8 -*-
"""新增记忆库策略：random_refill（随机 + 困难补充）与 coreset_refill（近似核心集 + 困难补充）。

仅在新目录使用，不修改原 patchcore_light 代码；其余策略直接委托原实现。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from patchcore_light.memory import (
    MemoryBank,
    _coreset,
    _hard_refill_indices,
    _target_size,
    build_memory_bank as _original_build,
)


def build_memory_bank(features: np.ndarray, config: dict[str, Any], offsets: np.ndarray | None = None) -> MemoryBank:
    strategy = str(config.get("strategy", "full")).lower()
    if strategy not in {"random_refill", "coreset_refill"}:
        return _original_build(features, config, offsets=offsets)

    ratio = float(config.get("ratio", 1.0))
    seed = int(config.get("seed", 42))
    rng = np.random.default_rng(seed)
    count = _target_size(len(features), ratio)
    refill_fraction = max(0.0, float(config.get("hard_refill_fraction", 0.15)))
    refill_count = int(round(count * refill_fraction))
    refill_count = min(max(0, refill_count), max(0, count - 1))
    base_count = count - refill_count

    if strategy == "random_refill":
        base = rng.choice(len(features), size=base_count, replace=False).astype(np.int64)
    else:
        base = _coreset(features, base_count, rng, config)

    refill = _hard_refill_indices(
        features, base, refill_count, rng, config, offsets, dimensions=None
    )
    indices = np.unique(np.concatenate([base, refill]).astype(np.int64))
    return MemoryBank(
        features=np.asarray(features[indices], dtype=np.float32),
        indices=indices,
        strategy=strategy,
        source_size=len(features),
    )
