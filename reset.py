"""
Reset le modèle de reconnaissance SANS supprimer les images de profil.

Par défaut : efface gallery.npz (+ ancien lbph.yml) et labels.json.
Avec --profiles : efface aussi data/profiles/ (irréversible).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from utils.model_store import GALLERY_PATH, LABELS_PATH, MODELS_DIR, PROFILES_DIR

LBPH_PATH = MODELS_DIR / "lbph.yml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        action="store_true",
        help="Supprime aussi data/profiles/ (les images). Déconseillé.",
    )
    args = parser.parse_args()

    removed: list[str] = []
    for path in (GALLERY_PATH, LBPH_PATH, LABELS_PATH):
        if path.exists():
            path.unlink()
            removed.append(str(path))

    if args.profiles and PROFILES_DIR.exists():
        for child in PROFILES_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
                removed.append(str(child))
            elif child.is_file():
                child.unlink()
                removed.append(str(child))

    if removed:
        print("Supprimé :")
        for p in removed:
            print(f"  {p}")
    else:
        print("Rien à supprimer.")

    if not args.profiles:
        print("Images de profil conservées dans data/profiles/.")
        print("Rebuild galerie : .venv/bin/python retrain.py")
        print("Ou ré-enrolle pour ~100 embeddings/personne.")


if __name__ == "__main__":
    main()
