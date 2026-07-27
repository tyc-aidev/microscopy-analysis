"""Hybrid prediction panel loading and Streamlit browser (optional torch)."""

from __future__ import annotations

import html
import importlib.util
from pathlib import Path

import streamlit as st
from PIL import Image

from explorer.lib.streamlit_data import cached_pil_image

PANEL_TITLES: tuple[str, str, str, str] = (
    "Input",
    "Ground truth",
    "Prediction",
    "Errors",
)


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec(
        "segmentation_models_pytorch"
    ) is not None


def list_panels(run_dir: Path, split: str) -> list[Path]:
    pred_dir = run_dir / "predictions" / split
    if not pred_dir.is_dir():
        return []
    return sorted(pred_dir.glob("*_panel.png"))


def ensure_panels(
    config_path: Path,
    run_dir: Path,
    split: str,
    *,
    device: str = "auto",
    force: bool = False,
) -> list[Path]:
    """Return saved panels, generating them first when missing (or when *force*)."""
    existing = list_panels(run_dir, split)
    if existing and not force:
        return existing
    return generate_panels(config_path, run_dir, split, device=device)


def generate_panels(
    config_path: Path,
    run_dir: Path,
    split: str,
    *,
    device: str = "auto",
    max_images: int | None = None,
) -> list[Path]:
    if not torch_available():
        raise RuntimeError("PyTorch stack not installed; run: uv pip install -r requirements-apple.txt")

    from microscopy_analysis.eval.predictions import run_prediction_panels
    from microscopy_analysis.train.config import load_train_config

    cfg = load_train_config(config_path)
    checkpoint = run_dir / "model_best.pth"
    out_dir = run_dir / "predictions" / split
    return run_prediction_panels(
        cfg,
        checkpoint=checkpoint,
        split=split,
        output_dir=out_dir,
        device=device,
        max_images=max_images,
    )


def _panel_display_name(panel_path: Path) -> str:
    name = panel_path.name
    if name.endswith("_panel.png"):
        return name[: -len("_panel.png")]
    return panel_path.stem


def _crop_baked_label_bar(tile: Image.Image) -> Image.Image:
    """Remove the dark title bar baked into generated panel tiles.

    Labels are drawn starting at x≈10, so the left margin stays solid
    rgb(32,32,32) for the whole bar height (old 22px or newer ~36px).
    """
    rgb = tile.convert("RGB")
    pixels = rgb.load()
    max_scan = min(48, rgb.height)
    y = 0
    while y < max_scan and max(abs(c - 32) for c in pixels[0, y]) <= 8:
        y += 1
    return rgb if y == 0 else rgb.crop((0, y, rgb.width, rgb.height))


def split_prediction_panel(panel: Image.Image) -> list[Image.Image]:
    """Split a 4-wide composite panel into tiles (baked-in label bar cropped)."""
    if panel.width < 4:
        return [panel]
    tile_w = panel.width // 4
    return [
        _crop_baked_label_bar(panel.crop((i * tile_w, 0, (i + 1) * tile_w, panel.height)))
        for i in range(4)
    ]


def render_panel_browser(panels: list[Path], *, key_prefix: str) -> None:
    if not panels:
        st.caption("No prediction panels available.")
        return

    idx_key = f"{key_prefix}_panel_idx"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0

    idx = st.session_state[idx_key]
    idx = max(0, min(idx, len(panels) - 1))
    st.session_state[idx_key] = idx

    nav_l, nav_m, nav_r = st.columns([1, 3, 1])
    with nav_l:
        if st.button("← Prev", key=f"{key_prefix}_prev", disabled=idx == 0):
            st.session_state[idx_key] = idx - 1
            st.rerun()
    with nav_r:
        if st.button("Next →", key=f"{key_prefix}_next", disabled=idx >= len(panels) - 1):
            st.session_state[idx_key] = idx + 1
            st.rerun()
    with nav_m:
        names = [p.name for p in panels]
        picked = st.selectbox(
            "Panel", names, index=idx, label_visibility="collapsed", key=f"{key_prefix}_pick"
        )
        st.session_state[idx_key] = names.index(picked)

    panel_path = panels[st.session_state[idx_key]]
    display_name = _panel_display_name(panel_path)
    # HTML avoids markdown eating '#' in sample names like 040617#3_...
    st.markdown(
        f'<p style="font-size:1.6rem;font-weight:650;margin:0.6rem 0 0.85rem 0;">'
        f"{html.escape(display_name)}</p>",
        unsafe_allow_html=True,
    )

    panel = cached_pil_image(str(panel_path))
    tiles = split_prediction_panel(panel)
    # Wider gutters than gap="large" alone: image | spacer | image | ...
    col_weights = [6, 1] * (len(tiles) - 1) + [6]
    cols = st.columns(col_weights, gap="medium")
    for i, (tile, title) in enumerate(zip(tiles, PANEL_TITLES)):
        with cols[i * 2]:
            st.markdown(
                f'<p style="font-size:1.15rem;font-weight:650;margin:0 0 0.45rem 0;">'
                f"{html.escape(title)}</p>",
                unsafe_allow_html=True,
            )
            st.image(tile, width="stretch")
