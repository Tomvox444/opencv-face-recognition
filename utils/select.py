"""Sélection de 15 images clés (angles / netteté) parmi ~100 captures."""

from __future__ import annotations

import numpy as np

from utils.detect import sharpness

PROFILE_COUNT = 15
TRAIN_COUNT = 100

# 5 directions × 3 images
_BUCKETS = (
    "far_left",
    "left",
    "center",
    "right",
    "far_right",
)


def _bucket(yaw: float) -> str:
    if yaw < -0.35:
        return "far_left"
    if yaw < -0.12:
        return "left"
    if yaw < 0.12:
        return "center"
    if yaw < 0.35:
        return "right"
    return "far_right"


def select_profile_indices(
    faces: list[np.ndarray],
    yaws: list[float],
    count: int = PROFILE_COUNT,
) -> list[int]:
    """Choisit jusqu'à `count` indices diversifiés (angles + netteté)."""
    if not faces:
        return []

    scored: dict[str, list[tuple[float, int]]] = {b: [] for b in _BUCKETS}
    for i, (face, yaw) in enumerate(zip(faces, yaws)):
        scored[_bucket(yaw)].append((sharpness(face), i))

    for bucket in scored:
        scored[bucket].sort(reverse=True)

    per_bucket = max(1, count // len(_BUCKETS))
    chosen: list[int] = []
    used: set[int] = set()

    for bucket in _BUCKETS:
        for _, idx in scored[bucket][:per_bucket]:
            if idx not in used:
                chosen.append(idx)
                used.add(idx)

    # Compléter avec les plus nets restants si besoin
    if len(chosen) < count:
        rest = sorted(
            ((sharpness(f), i) for i, f in enumerate(faces) if i not in used),
            reverse=True,
        )
        for _, idx in rest:
            if len(chosen) >= count:
                break
            chosen.append(idx)
            used.add(idx)

    chosen.sort()
    return chosen[:count]
