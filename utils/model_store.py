"""Galerie d'embeddings SFace, labels, et images de profil."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from utils.sface import (
    DEFAULT_COSINE_MIN,
    DEFAULT_MARGIN,
    cosine_score,
    embed_aligned,
    mean_embedding,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROFILES_DIR = DATA_DIR / "profiles"
MODELS_DIR = ROOT / "models"
LABELS_PATH = MODELS_DIR / "labels.json"
GALLERY_PATH = MODELS_DIR / "gallery.npz"

DEFAULT_COSINE_THRESHOLD = DEFAULT_COSINE_MIN


def ensure_dirs() -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_labels() -> dict:
    ensure_dirs()
    if not LABELS_PATH.exists():
        return {"names": {}, "next_id": 0}
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def save_labels(data: dict) -> None:
    ensure_dirs()
    LABELS_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def name_to_id(labels: dict, name: str) -> int | None:
    name_l = name.strip().lower()
    for lid, n in labels["names"].items():
        if n.lower() == name_l:
            return int(lid)
    return None


def allocate_id(labels: dict, name: str) -> int:
    existing = name_to_id(labels, name)
    if existing is not None:
        return existing
    lid = int(labels["next_id"])
    labels["names"][str(lid)] = name.strip()
    labels["next_id"] = lid + 1
    return lid


def profile_dir(label_id: int, name: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
    return PROFILES_DIR / f"{label_id:02d}_{safe}"


def save_profile_images(label_id: int, name: str, faces_bgr: list[np.ndarray]) -> Path:
    """Écrase le dossier profil avec les crops alignés couleur."""
    folder = profile_dir(label_id, name)
    if folder.exists():
        for old in folder.glob("*.jpg"):
            old.unlink()
    else:
        folder.mkdir(parents=True, exist_ok=True)
    for i, face in enumerate(faces_bgr):
        cv2.imwrite(str(folder / f"{i:02d}.jpg"), face)
    return folder


def load_gallery() -> dict[int, np.ndarray]:
    """id → embedding moyen (1×D)."""
    if not GALLERY_PATH.exists():
        return {}
    data = np.load(GALLERY_PATH)
    ids = data["ids"].astype(np.int32)
    embs = data["embeddings"].astype(np.float32)
    return {int(i): embs[n].reshape(1, -1) for n, i in enumerate(ids)}


def save_gallery(gallery: dict[int, np.ndarray]) -> None:
    ensure_dirs()
    if not gallery:
        GALLERY_PATH.unlink(missing_ok=True)
        return
    ids = np.array(sorted(gallery.keys()), dtype=np.int32)
    embeddings = np.vstack([gallery[i].reshape(1, -1) for i in ids]).astype(np.float32)
    np.savez_compressed(GALLERY_PATH, ids=ids, embeddings=embeddings)


def upsert_person_embedding(label_id: int, features: list[np.ndarray]) -> np.ndarray:
    """Ajoute / remplace l'embedding moyen d'une personne (dérivé des ~100 captures)."""
    if not features:
        raise ValueError("Aucun embedding pour cette personne.")
    gallery = load_gallery()
    mean = mean_embedding(features)
    gallery[int(label_id)] = mean
    save_gallery(gallery)
    return mean


def match_gallery(
    feature: np.ndarray,
    gallery: dict[int, np.ndarray] | None = None,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    margin: float = DEFAULT_MARGIN,
) -> tuple[int | None, float, float]:
    """
    Retourne (label_id|None, best_score, second_score).
    Inconnu si score < seuil ou marge insuffisante vs 2e.
    """
    if gallery is None:
        gallery = load_gallery()
    if not gallery:
        return None, 0.0, 0.0

    scored: list[tuple[float, int]] = []
    for lid, emb in gallery.items():
        scored.append((cosine_score(feature, emb), int(lid)))
    scored.sort(reverse=True)
    best_score, best_id = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0

    if best_score < threshold:
        return None, best_score, second
    if len(scored) > 1 and (best_score - second) < margin:
        return None, best_score, second
    return best_id, best_score, second


def rebuild_gallery_from_profiles() -> int:
    """Recalcule les embeddings moyens depuis data/profiles/*.jpg (alignés)."""
    labels = load_labels()
    gallery: dict[int, np.ndarray] = {}
    count = 0
    if not PROFILES_DIR.exists():
        save_gallery({})
        return 0

    for folder in sorted(PROFILES_DIR.iterdir()):
        if not folder.is_dir():
            continue
        try:
            lid = int(folder.name.split("_", 1)[0])
        except ValueError:
            continue
        if str(lid) not in labels["names"]:
            continue
        feats: list[np.ndarray] = []
        for path in sorted(folder.glob("*.jpg")):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            try:
                feats.append(embed_aligned(img))
            except Exception:
                continue
        if feats:
            gallery[lid] = mean_embedding(feats)
            count += len(feats)

    save_gallery(gallery)
    return count
