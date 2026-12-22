"""Generate printable DICT_4X4_50 ArUco marker sheets (PNG + PDF) for Mode 1 destinations.

Includes:
  - High-contrast DICT_4X4_50 marker with >= 1 module white quiet zone
  - Exact 10.0 cm physical calibration bar ("Verify this bar = 10.0 cm before mounting")
  - Destination Name, Marker ID, Type, and recommended mount height (35 cm)
  - Optional QR code linking to the delivery confirmation URL
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False):
    candidates = (
        ['C:/Windows/Fonts/segoeuib.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
        if bold
        else ['C:/Windows/Fonts/segoeui.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_aruco_patch(marker_id: int, side_px: int) -> Image.Image:
    """Render a DICT_4X4_50 marker (0..49) with a crisp 1-module white quiet zone."""
    if not 0 <= marker_id <= 49:
        raise ValueError(f'DICT_4X4_50 supports marker IDs 0..49, got {marker_id}')
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        raw = cv2.aruco.generateImageMarker(aruco_dict, marker_id, side_px)
    else:
        raw = np.zeros((side_px, side_px), dtype=np.uint8)
        cv2.aruco.drawMarker(aruco_dict, marker_id, side_px, raw, 1)
    # 6x6 grid (4x4 bits + 1 black border) -> add 1-module white quiet zone around it
    quiet = max(24, side_px // 6)
    canvas = Image.new('RGB', (side_px + 2 * quiet, side_px + 2 * quiet), (255, 255, 255))
    canvas.paste(Image.fromarray(raw).convert('RGB'), (quiet, quiet))
    return canvas


def generate_marker_sheet(
    *,
    marker_id: int,
    name: str,
    kind: str = 'destination',
    marker_size_cm: float = 12.0,
    out_dir: Path | str = '.',
    qr_url: str | None = None,
    dpi: int = 150,
) -> Tuple[Path, Path]:
    """Generate printable PNG and PDF sheets calibrated to physical cm at ``dpi``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in name.strip()).strip('_') or f'marker_{marker_id}'

    px_per_cm = dpi / 2.54
    # A4 portrait at 150 DPI -> 1240 x 1754 px
    page_w = int(round(21.0 * px_per_cm))
    page_h = int(round(29.7 * px_per_cm))
    img = Image.new('RGB', (page_w, page_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(int(dpi * 0.28), bold=True)
    f_sub = _load_font(int(dpi * 0.16), bold=True)
    f_body = _load_font(int(dpi * 0.13), bold=False)

    # Top label block
    draw.rectangle([40, 40, page_w - 40, 175], fill=(20, 32, 54))
    draw.text((70, 62), f'{name}', font=f_title, fill=(255, 255, 255))
    draw.text((70, 122), f'ArUco DICT_4X4_50  |  ID: {marker_id}  |  Type: {kind.upper()}', font=f_sub, fill=(140, 220, 255))

    # Exact physical marker size in pixels
    marker_px = int(round(marker_size_cm * px_per_cm))
    patch = render_aruco_patch(marker_id, marker_px)
    mx = (page_w - patch.width) // 2
    my = 240
    img.paste(patch, (mx, my))

    # Subtle outer cut/alignment frame around quiet zone
    draw.rectangle([mx, my, mx + patch.width, my + patch.height], outline=(180, 190, 205), width=2)

    # Exact 10.0 cm physical calibration bar
    bar_y = my + patch.height + 70
    bar_px = int(round(10.0 * px_per_cm))
    bx0 = (page_w - bar_px) // 2
    draw.rectangle([bx0, bar_y, bx0 + bar_px, bar_y + 18], fill=(20, 24, 30))
    # End ticks
    draw.line([(bx0, bar_y - 10), (bx0, bar_y + 28)], fill=(20, 24, 30), width=3)
    draw.line([(bx0 + bar_px, bar_y - 10), (bx0 + bar_px, bar_y + 28)], fill=(20, 24, 30), width=3)
    draw.text((bx0, bar_y + 34), f'Verify this bar = 10.0 cm (marker black square = {marker_size_cm:.1f} cm)', font=f_body, fill=(20, 24, 30))

    # Mounting guide
    guide_y = bar_y + 95
    draw.text((70, guide_y), 'MOUNTING GUIDE: Stick flat on wall at 30–60 cm center height (target 35 cm).', font=f_sub, fill=(32, 42, 58))
    draw.text((70, guide_y + 36), 'Keep white quiet zone uncovered. Print at 100% scale (Do NOT fit-to-page).', font=f_body, fill=(80, 92, 110))

    # Optional QR code at bottom-right
    if qr_url:
        try:
            import qrcode
            qr = qrcode.QRCode(box_size=6, border=2)
            qr.add_data(qr_url)
            qr.make(fit=True)
            qr_img = qr.make_image(fill_color='black', back_color='white').convert('RGB')
            qr_img = qr_img.resize((220, 220), Image.Resampling.NEAREST)
            img.paste(qr_img, (page_w - 280, page_h - 300))
            draw.text((page_w - 280, page_h - 70), 'Scan to confirm pickup', font=f_body, fill=(40, 50, 68))
        except ImportError:
            pass

    png_path = out_path / f'{safe_name}_id{marker_id}.png'
    pdf_path = out_path / f'{safe_name}_id{marker_id}.pdf'
    img.save(png_path, dpi=(dpi, dpi))
    img.save(pdf_path, 'PDF', resolution=float(dpi))
    return png_path, pdf_path
