"""Détection et normalisation des visages (OpenCV YuNet / FaceDetectorYN)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FACE_SIZE = 200
MIN_FACE = 80
SCORE_THRESHOLD = 0.7

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
YUNET_NAME = "face_detection_yunet_2026may.onnx"
YUNET_PATH = MODELS_DIR / YUNET_NAME
YUNET_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    f"models/face_detection_yunet/{YUNET_NAME}",
    "https://github.com/opencv/opencv_zoo/raw/main/"
    f"models/face_detection_yunet/{YUNET_NAME}",
)

_DETECTOR: cv2.FaceDetectorYN | None = None


@dataclass(frozen=True)
class FaceHit:
    x: int
    y: int
    w: int
    h: int
    score: float
    yaw: float
    det: np.ndarray  # ligne YuNet complète (alignCrop SFace)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def _download_yunet(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in YUNET_URLS:
        try:
            print(f"Téléchargement YuNet : {url}")
            urllib.request.urlretrieve(url, dest)
            # Évite un pointeur Git LFS (~100 bytes) pris pour le modèle
            if dest.stat().st_size < 10_000:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Fichier trop petit (LFS?) depuis {url}")
            return
        except Exception as exc:  # noqa: BLE001 — on essaie l'URL suivante
            last_error = exc
            dest.unlink(missing_ok=True)
    raise RuntimeError(f"Impossible de télécharger YuNet : {last_error}")


def ensure_yunet_model() -> Path:
    if YUNET_PATH.exists() and YUNET_PATH.stat().st_size >= 10_000:
        return YUNET_PATH
    _download_yunet(YUNET_PATH)
    return YUNET_PATH


def _detector() -> cv2.FaceDetectorYN:
    global _DETECTOR
    if _DETECTOR is None:
        model = ensure_yunet_model()
        det = cv2.FaceDetectorYN.create(
            str(model),
            "",
            (320, 320),
            SCORE_THRESHOLD,
            0.3,
            5000,
        )
        if det is None:
            raise RuntimeError(f"Échec chargement FaceDetectorYN : {model}")
        _DETECTOR = det
    return _DETECTOR


def _yaw_from_landmarks(
    x: float,
    y: float,
    w: float,
    h: float,
    right_eye: tuple[float, float],
    left_eye: tuple[float, float],
    nose: tuple[float, float],
    frame_w: int,
) -> float:
    """Yaw approx. [-1, 1] via nez relatif au milieu des yeux, sinon position boîte."""
    if w > 1 and h > 1:
        mid_eye_x = 0.5 * (right_eye[0] + left_eye[0])
        # Nez à gauche du milieu des yeux → tête tournée à droite du sujet, etc.
        offset = (nose[0] - mid_eye_x) / w
        yaw = float(np.clip(offset * 2.5, -1.0, 1.0))
        if abs(yaw) > 1e-3:
            return yaw
    return yaw_proxy_box((int(x), int(y), int(w), int(h)), frame_w)


def yaw_proxy_box(box: tuple[int, int, int, int], frame_w: int) -> float:
    """Fallback : position horizontale du visage dans le cadre."""
    x, _, w, _ = box
    cx = x + w / 2
    mid = frame_w / 2
    return float((cx - mid) / max(mid, 1))


# Alias pour compat avec enroll.py
def yaw_proxy(box: tuple[int, int, int, int], frame_w: int) -> float:
    return yaw_proxy_box(box, frame_w)


def detect_faces(frame_bgr: np.ndarray) -> list[FaceHit]:
    """Détecte les visages (plus grand score/aire d'abord)."""
    h, w = frame_bgr.shape[:2]
    det = _detector()
    det.setInputSize((w, h))
    _retval, faces = det.detect(frame_bgr)
    if faces is None or len(faces) == 0:
        return []

    hits: list[FaceHit] = []
    for row in faces:
        x, y, fw, fh = map(float, row[:4])
        score = float(row[-1])
        if score < SCORE_THRESHOLD or fw < MIN_FACE or fh < MIN_FACE:
            continue
        # Clamp dans l'image
        xi = max(0, int(x))
        yi = max(0, int(y))
        wi = min(int(fw), w - xi)
        hi = min(int(fh), h - yi)
        if wi < MIN_FACE or hi < MIN_FACE:
            continue
        right_eye = (float(row[4]), float(row[5]))
        left_eye = (float(row[6]), float(row[7]))
        nose = (float(row[8]), float(row[9]))
        yaw = _yaw_from_landmarks(x, y, fw, fh, right_eye, left_eye, nose, w)
        hits.append(
            FaceHit(xi, yi, wi, hi, score, yaw, np.asarray(row, dtype=np.float32))
        )

    hits.sort(key=lambda f: f.w * f.h, reverse=True)
    return hits


def crop_face_gray(frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(face)


def sharpness(image: np.ndarray) -> float:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
