"""Ouvre la webcam de l'ordinateur et affiche le flux en direct."""

import sys

from utils.qt_env import ensure_qt_platform

ensure_qt_platform()

import cv2


def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la webcam (index {index}).")
    return cap


def main() -> None:
    cap = open_camera(0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Webcam ouverte : {width}x{height}")
    print("q : quitter    s : enregistrer capture.jpg")

    window = "Webcam"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lecture de l'image impossible.", file=sys.stderr)
                break

            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                cv2.imwrite("capture.jpg", frame)
                print("Image enregistrée : capture.jpg")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
