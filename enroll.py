"""
Enregistre un visage depuis la webcam (réseau SFace).

1. Filme et collecte ~100 crops alignés
2. Calcule les embeddings neuraux → embedding moyen (galerie)
3. Garde 15 images clés (angles variés) pour le profilage / retrain
"""

from __future__ import annotations

import sys

from utils.qt_env import ensure_qt_platform

ensure_qt_platform()

import cv2

from utils.detect import detect_faces, sharpness
from utils.model_store import (
    allocate_id,
    load_labels,
    profile_dir,
    save_labels,
    save_profile_images,
    upsert_person_embedding,
)
from utils.select import PROFILE_COUNT, TRAIN_COUNT, select_profile_indices
from utils.sface import embed_face


def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la webcam (index {index}).")
    return cap


def collect_faces(cap: cv2.VideoCapture, name: str, target: int = TRAIN_COUNT):
    aligned_faces = []
    features = []
    yaws = []
    window = f"Enroll — {name}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    print(f"Collecte de {target} images. Tourne lentement la tête (gauche / droite).")
    print("ESPACE : pause/reprise    q : annuler")

    paused = False
    skip = 0

    while len(aligned_faces) < target:
        ok, frame = cap.read()
        if not ok:
            print("Lecture webcam impossible.", file=sys.stderr)
            break

        display = frame.copy()
        hits = detect_faces(frame)

        if hits and not paused:
            hit = hits[0]
            x, y, w, h = hit.box
            try:
                aligned, feat = embed_face(frame, hit.det)
            except Exception:
                aligned, feat = None, None
            if (
                aligned is not None
                and feat is not None
                and skip <= 0
                and sharpness(aligned) >= 40.0
            ):
                aligned_faces.append(aligned)
                features.append(feat)
                yaws.append(hit.yaw)
                skip = 2
            else:
                skip = max(0, skip - 1)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 220, 0), 2)
        elif hits:
            x, y, w, h = hits[0].box
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 180, 255), 2)

        color = (0, 255, 255) if paused else (255, 255, 255)
        cv2.putText(
            display,
            f"{len(aligned_faces)}/{target}  |  tourne la tete  |  {'PAUSE' if paused else 'REC'}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            aligned_faces.clear()
            features.clear()
            yaws.clear()
            break
        if key == ord(" "):
            paused = not paused

    cv2.destroyWindow(window)
    return aligned_faces, features, yaws


def main() -> None:
    name = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else ""
    if not name:
        name = input("Nom de la personne : ").strip()
    if not name:
        raise SystemExit("Nom vide.")

    labels = load_labels()
    label_id = allocate_id(labels, name)
    existed = profile_dir(label_id, name).exists()

    cap = open_camera(0)
    try:
        aligned_faces, features, yaws = collect_faces(cap, name, TRAIN_COUNT)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(features) < max(20, PROFILE_COUNT):
        raise SystemExit(
            f"Pas assez d'images ({len(features)}). Relance et bouge davantage la tête."
        )

    print(f"{len(features)} embeddings SFace → mise à jour de la galerie…")
    upsert_person_embedding(label_id, features)
    save_labels(labels)

    idxs = select_profile_indices(aligned_faces, yaws, PROFILE_COUNT)
    profile_faces = [aligned_faces[i] for i in idxs]
    folder = save_profile_images(label_id, name, profile_faces)
    print(f"Profil : {len(profile_faces)} images clés → {folder}")

    action = "mis à jour" if existed else "créé"
    print(f"Visage {action} : id={label_id} ({name}). Galerie neurale enrichie.")
    print("Lance : .venv/bin/python recognize.py")


if __name__ == "__main__":
    main()
