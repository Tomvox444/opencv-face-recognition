"""Reconnaissance faciale neurale OpenCV SFace (embeddings)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
SFACE_NAME = "face_recognition_sface_2021dec.onnx"
SFACE_PATH = MODELS_DIR / SFACE_NAME
SFACE_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    f"models/face_recognition_sface/{SFACE_NAME}",
    "https://github.com/opencv/opencv_zoo/raw/main/"
    f"models/face_recognition_sface/{SFACE_NAME}",
)

# Cosine : plus haut = plus similaire. Seuil officiel OpenCV LFW ≈ 0.363
DEFAULT_COSINE_MIN = 0.363
# Écart mini entre 1er et 2e pour éviter les confusions proches
DEFAULT_MARGIN = 0.05

_RECOGNIZER = None


def _download_sface(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in SFACE_URLS:
        try:
            print(f"Téléchargement SFace (~37 Mo) : {url}")
            urllib.request.urlretrieve(url, dest)
            if dest.stat().st_size < 1_000_000:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Fichier trop petit (LFS?) depuis {url}")
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"Impossible de télécharger SFace : {last_error}")


def ensure_sface_model() -> Path:
    if SFACE_PATH.exists() and SFACE_PATH.stat().st_size >= 1_000_000:
        return SFACE_PATH
    _download_sface(SFACE_PATH)
    return SFACE_PATH


def get_recognizer():
    global _RECOGNIZER
    if _RECOGNIZER is None:
        model = ensure_sface_model()
        rec = cv2.FaceRecognizerSF.create(str(model), "")
        if rec is None:
            raise RuntimeError(f"Échec chargement FaceRecognizerSF : {model}")
        _RECOGNIZER = rec
    return _RECOGNIZER


def align_face(frame_bgr: np.ndarray, det: np.ndarray) -> np.ndarray:
    """Alignement 5 landmarks YuNet → crop couleur pour SFace."""
    return get_recognizer().alignCrop(frame_bgr, det)


def embed_aligned(aligned_bgr: np.ndarray) -> np.ndarray:
    """Vecteur caractéristique 1×D (float32)."""
    feat = get_recognizer().feature(aligned_bgr)
    return np.asarray(feat, dtype=np.float32).reshape(1, -1)


def embed_face(frame_bgr: np.ndarray, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (aligned_bgr, embedding)."""
    aligned = align_face(frame_bgr, det)
    return aligned, embed_aligned(aligned)


def cosine_score(a: np.ndarray, b: np.ndarray) -> float:
    rec = get_recognizer()
    return float(rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


def mean_embedding(features: list[np.ndarray]) -> np.ndarray:
    stacked = np.vstack([np.asarray(f, dtype=np.float32).reshape(1, -1) for f in features])
    mean = stacked.mean(axis=0, keepdims=True)
    # Renormalise L2 (meilleure stabilité cosinus)
    norm = np.linalg.norm(mean)
    if norm > 1e-8:
        mean = mean / norm
    return mean.astype(np.float32)
