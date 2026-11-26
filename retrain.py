"""
Rebuild la galerie SFace depuis les 15 images de profil / personne.

Utile si gallery.npz est perdu. Moins riche que l'enroll à ~100 images :
préfère re-enroller pour la meilleure précision.
"""

from __future__ import annotations

from utils.model_store import GALLERY_PATH, load_labels, rebuild_gallery_from_profiles


def main() -> None:
    labels = load_labels()
    if not labels.get("names"):
        raise SystemExit("Aucun profil. Lance enroll.py d'abord.")

    n = rebuild_gallery_from_profiles()
    if n == 0:
        raise SystemExit(
            "Aucune image de profil utilisable. "
            "Les anciens profils LBPH (gris) ne marchent pas : ré-enrolle chaque personne."
        )

    print(f"{n} images de profil → {GALLERY_PATH}")
    for lid, name in sorted(labels["names"].items(), key=lambda x: int(x[0])):
        print(f"  {lid}: {name}")


if __name__ == "__main__":
    main()
