"""Reconnaissance faciale live via embeddings SFace (réseau de neurones)."""

from __future__ import annotations

import sys

from utils.qt_env import ensure_qt_platform

ensure_qt_platform()

import cv2

from utils.detect import detect_faces
from utils.model_store import DEFAULT_COSINE_THRESHOLD, load_gallery, load_labels, match_gallery
from utils.sface import DEFAULT_MARGIN, embed_face


def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la webcam (index {index}).")
    return cap


def main() -> None:
    gallery = load_gallery()
    if not gallery:
        raise SystemExit("Galerie vide. Lance d'abord : .venv/bin/python enroll.py")

    labels = load_labels()
    names = labels.get("names", {})
    if not names:
        raise SystemExit("Aucun label enregistré. Lance enroll.py")

    threshold = DEFAULT_COSINE_THRESHOLD
    if len(sys.argv) > 1:
        threshold = float(sys.argv[1])

    cap = open_camera(0)
    window = "Reconnaissance SFace"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    print(f"Seuil cosinus min (plus haut = plus strict) : {threshold}")
    print(f"Marge anti-confusion 1er/2e : {DEFAULT_MARGIN}")
    print("q : quitter")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lecture webcam impossible.", file=sys.stderr)
                break

            for hit in detect_faces(frame):
                x, y, w, h = hit.box
                try:
                    _aligned, feat = embed_face(frame, hit.det)
                except Exception:
                    continue
                label_id, score, second = match_gallery(
                    feat, gallery=gallery, threshold=threshold
                )
                if label_id is not None:
                    name = names.get(str(label_id), f"id:{label_id}")
                    text = f"{name} ({score:.2f})"
                    color = (0, 220, 0)
                else:
                    text = f"Inconnu ({score:.2f}/{second:.2f})"
                    color = (0, 0, 220)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    text,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
