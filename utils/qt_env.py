"""Stabilise les fenêtres OpenCV/Qt sous Wayland (Fedora)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

_FONT_CANDIDATES = (
    Path("/usr/share/fonts/google-noto"),
    Path("/usr/share/fonts/gnu-free"),
    Path("/usr/share/fonts/dejavu-sans-fonts"),
    Path("/usr/share/fonts/dejavu"),
    Path("/usr/share/fonts/liberation-sans"),
    Path("/usr/share/fonts"),
)


def _system_font_dir() -> Path | None:
    for path in _FONT_CANDIDATES:
        if path.is_dir():
            return path
    return None


def _cv2_qt_fonts_path() -> Path | None:
    spec = importlib.util.find_spec("cv2")
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve().parent / "qt" / "fonts"


def _ensure_cv2_qt_fonts() -> None:
    """OpenCV embarque Qt sans polices : lie cv2/qt/fonts vers le système."""
    fonts_link = _cv2_qt_fonts_path()
    if fonts_link is None:
        return

    if fonts_link.is_dir() and not fonts_link.is_symlink():
        try:
            if any(fonts_link.iterdir()):
                return
        except OSError:
            return

    target = _system_font_dir()
    if target is None:
        return

    fonts_link.parent.mkdir(parents=True, exist_ok=True)
    if fonts_link.is_symlink() or fonts_link.exists():
        if fonts_link.is_symlink() and fonts_link.resolve() == target.resolve():
            return
        if fonts_link.is_symlink() or fonts_link.is_file():
            fonts_link.unlink()
        elif fonts_link.is_dir():
            try:
                fonts_link.rmdir()
            except OSError:
                return
        else:
            return

    try:
        fonts_link.symlink_to(target, target_is_directory=True)
    except OSError:
        pass


def ensure_qt_platform() -> None:
    """Force xcb et branche les polices système pour taire QFontDatabase."""
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    font_dir = _system_font_dir()
    if font_dir is not None:
        os.environ.setdefault("QT_QPA_FONTDIR", str(font_dir))
    _ensure_cv2_qt_fonts()
