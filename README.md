# Reconnaissance faciale OpenCV (YuNet + SFace)

Enregistrement webcam multi-angles, embeddings neuraux **SFace**, reconnaissance live.

Les modèles ONNX (YuNet / SFace) et les images de profil **ne sont pas** dans ce dépôt : ils sont téléchargés / générés localement.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
# Enregistrer une personne (~100 frames, 15 images de profil gardées)
.venv/bin/python enroll.py Alice

# Reconnaissance live
.venv/bin/python recognize.py

# Seuil cosinus plus strict (défaut 0.363)
.venv/bin/python recognize.py 0.40

# Rebuild la galerie depuis data/profiles/
.venv/bin/python retrain.py

# Reset modèle sans supprimer les images de profil
.venv/bin/python reset.py
```

Pendant l’enroll : tourne lentement la tête. `ESPACE` = pause, `q` = annuler.

## Stack

- **YuNet** (`FaceDetectorYN`) — détection + landmarks  
- **SFace** (`FaceRecognizerSF`) — embeddings + similarité cosinus  
- Galerie locale : `models/gallery.npz` + `data/profiles/`

Sous Fedora/Wayland, les scripts forcent `QT_QPA_PLATFORM=xcb` et branchent les polices système pour les fenêtres OpenCV.
