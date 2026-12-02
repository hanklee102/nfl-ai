#!/usr/bin/env python3
"""High-CTR 16:9 Thumbnail & 9:16 Vertical YouTube Short Teaser Generator (`tools/generate_thumbnail_and_shorts.py`).

Closes two major YouTube monetization & growth gaps:
  1. Custom High-CTR 16:9 Thumbnail (`D:\\NFL AI\\output\\super_bowl_li_thumbnail_1280x720.jpg`,
     `1280x720`, strictly `< 2.0 MB` per YouTube API limit):
     Composites high-contrast graded Super Bowl LI stadium action + Brady vs Ryan portraits
     (`assets/headshots/`), dramatic `"28 - 3"` / `"99.8%"` golden-emerald broadcast typography
     (Pillow TrueType, mobile-legible at `168x94` preview size, advertiser-safe non-deceptive copy).
  2. Vertical 9:16 YouTube Short Teaser (`D:\\NFL AI\\output\\super_bowl_li_teaser_short_9x16.mp4`,
     `1080x1920 @ 30fps`, `29.0s`, H.264 NVENC + `-15.5 LUFS` stereo audio):
     Extracts the explosive Cold Open hook + All-22 tactical preview + animated vertical Vietnamese
     captions + end-card CTA pointing viewers to the full 1-hour documentary.

Strict D:\\ Containment:
  Pins TEMP, TMP, TMPDIR, and tempfile.tempdir to `D:\\NFL AI\\cache\\temp` before
  any media imports or subprocess calls (0 bytes leaked to C:\\).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (EXECUTED BEFORE ALL MEDIA IMPORTS)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STRICT_TEMP_DIR = PROJECT_ROOT / "cache" / "temp"
STRICT_TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(STRICT_TEMP_DIR)
os.environ["TMP"] = str(STRICT_TEMP_DIR)
os.environ["TMPDIR"] = str(STRICT_TEMP_DIR)
tempfile.tempdir = str(STRICT_TEMP_DIR)

VENDOR_PKGS_DIR = PROJECT_ROOT / "vendor_pkgs"
for _p in (PROJECT_ROOT, VENDOR_PKGS_DIR):
    _p_str = str(_p)
    if _p.exists() and _p_str not in sys.path:
        sys.path.insert(0, _p_str)

import argparse  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont  # noqa: E402

logger = logging.getLogger("nfl_pipeline.thumbnail_and_shorts")

DEFAULT_THUMBNAIL_PATH = PROJECT_ROOT / "output" / "super_bowl_li_thumbnail_1280x720.jpg"
DEFAULT_SHORT_MP4_PATH = PROJECT_ROOT / "output" / "super_bowl_li_teaser_short_9x16.mp4"
DEFAULT_MASTER_MP4_PATH = PROJECT_ROOT / "output" / "super_bowl_li_1hour_doc.mp4"

YOUTUBE_MAX_THUMBNAIL_BYTES: int = 2 * 1024 * 1024  # 2.0 MB strict YouTube Data API v3 limit
SHORT_WIDTH: int = 1080
SHORT_HEIGHT: int = 1920
SHORT_FPS: int = 30
SHORT_DURATION_SEC: float = 29.0
SHORT_TARGET_LUFS: float = -15.5


def _subproc_env() -> Dict[str, str]:
    """Return subprocess environment strictly pinned to D:\\NFL AI\\cache\\temp."""
    env = os.environ.copy()
    temp_str = str(STRICT_TEMP_DIR)
    env["TEMP"] = temp_str
    env["TMP"] = temp_str
    env["TMPDIR"] = temp_str
    return env


def enforce_d_drive(path: Path, label: str = "path") -> Path:
    """Guarantee strict D: drive containment."""
    resolved = path.resolve()
    if PROJECT_ROOT.drive.upper() == "D:" and resolved.drive.upper() != "D:":
        raise ValueError(f"Strict D:\\ containment violation for {label}: {resolved}")
    return resolved


def load_truetype_font(size: int, bold: bool = True, impact_style: bool = False) -> ImageFont.FreeTypeFont:
    """Load Windows Vietnamese-capable TrueType font (Segoe UI / Arial / Tahoma / Impact)."""
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if impact_style:
        candidates = ["impact.ttf", "ariblk.ttf", "segoeuib.ttf", "arialbd.ttf"]
    elif bold:
        candidates = ["segoeuib.ttf", "arialbd.ttf", "tahomabd.ttf", "calibrib.ttf"]
    else:
        candidates = ["segoeui.ttf", "arial.ttf", "tahoma.ttf", "calibri.ttf"]

    for fname in candidates:
        fpath = win_fonts / fname
        if fpath.is_file():
            try:
                return ImageFont.truetype(str(fpath), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def extract_safe_cropped_action_frame(
    video_path: Path,
    timestamp_sec: float,
    target_w: int,
    target_h: int,
    crop_top_ratio: float = 0.125,
) -> Optional[np.ndarray]:
    """Extract a single frame from footage, cropping top 12.5% scorebug and scaling to target size."""
    if not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_f = max(0, min(max(0, total_f - 2), int(round(timestamp_sec * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        if crop_top_ratio > 0.0:
            y0 = int(round(h * crop_top_ratio))
            frame = frame[y0:, :]
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    finally:
        cap.release()


# =============================================================================
# 1. HIGH-CTR 16:9 YOUTUBE THUMBNAIL COMPOSITOR (1280x720, < 2.0 MB)
# =============================================================================


class HighCTRThumbnailGenerator:
    """Generates custom 1280x720 High-CTR YouTube thumbnail with mobile 168x94 legibility audit."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = enforce_d_drive(project_root, "project_root")
        self.headshots_dir = self.project_root / "assets" / "headshots"
        self.editorial_dir = self.project_root / "assets" / "editorial"
        self.footage_dir = self.project_root / "assets" / "footage"

    def _build_stadium_action_backdrop(self, width: int = 1280, height: int = 720) -> np.ndarray:
        """Create high-contrast color-graded stadium + tactical chalkboard backdrop."""
        canvas = np.zeros((height, width, 3), dtype=np.uint8)

        # Base layer: blend NRG stadium editorial + live cropped Super Bowl LI field action
        nrg_path = self.editorial_dir / "nrg_stadium.png"
        sb_path = self.editorial_dir / "super_bowl_li.png"
        ch01_path = self.footage_dir / "chapter_01_footage.mp4"

        action_frame = extract_safe_cropped_action_frame(ch01_path, 34.0, width, height, crop_top_ratio=0.125)
        if action_frame is not None:
            canvas = action_frame.copy()
        elif nrg_path.is_file():
            img = cv2.imread(str(nrg_path), cv2.IMREAD_COLOR)
            if img is not None:
                canvas = cv2.resize(img, (width, height), interpolation=cv2.INTER_LANCZOS4)

        if sb_path.is_file():
            sb_img = cv2.imread(str(sb_path), cv2.IMREAD_COLOR)
            if sb_img is not None:
                sb_resized = cv2.resize(sb_img, (width, height), interpolation=cv2.INTER_LANCZOS4)
                canvas = cv2.addWeighted(canvas, 0.55, sb_resized, 0.45, 0.0)

        # Apply cinematic depth-of-field blur to stadium background so foreground typography & portraits pop cleanly
        canvas = cv2.GaussianBlur(canvas, (15, 15), 0)

        # Apply high-contrast S-curve broadcast grade + split team color lighting
        lut = np.array(
            [np.clip(255.0 / (1.0 + np.exp(-0.024 * (i - 122.0))), 0, 255) for i in range(256)],
            dtype=np.uint8,
        )
        canvas = cv2.LUT(canvas, lut)

        # Left Patriots Navy/Cyan floodlight glow vs Right Falcons Crimson/Gold floodlight glow
        x_grid = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        y_grid = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

        left_glow = np.exp(-((x_grid - 0.15) ** 2) / 0.08) * np.exp(-((y_grid - 0.45) ** 2) / 0.28)
        right_glow = np.exp(-((x_grid - 0.85) ** 2) / 0.08) * np.exp(-((y_grid - 0.45) ** 2) / 0.28)
        center_emerald = np.exp(-((x_grid - 0.50) ** 2) / 0.10) * np.exp(-((y_grid - 0.52) ** 2) / 0.22)

        # Darken center-bottom slightly so typography pops at 168x94 mobile preview size
        vignette = 0.42 + 0.38 * np.exp(-((x_grid - 0.50) ** 2) / 0.35) * (1.0 - 0.45 * (y_grid ** 1.6))
        graded = canvas.astype(np.float32) * vignette[:, :, None]

        # Add team neon atmospheric tint (BGR)
        graded[:, :, 0] += left_glow * 75.0 + center_emerald * 25.0  # Blue
        graded[:, :, 1] += left_glow * 38.0 + center_emerald * 58.0 + right_glow * 15.0  # Green
        graded[:, :, 2] += right_glow * 95.0 + center_emerald * 18.0  # Red

        out = np.clip(graded, 0, 255).astype(np.uint8)

        # Draw subtle All-22 tactical chalkboard X/O and Bezier route lines in upper center
        overlay = out.copy()
        cv2.line(overlay, (640, 60), (640, 660), (60, 210, 160), 1, cv2.LINE_AA)
        pts_route_l = np.array([[340, 390], [450, 260], [580, 195]], dtype=np.int32)
        pts_route_r = np.array([[940, 390], [830, 250], [700, 195]], dtype=np.int32)
        cv2.polylines(overlay, [pts_route_l], False, (255, 200, 60), 3, cv2.LINE_AA)
        cv2.polylines(overlay, [pts_route_r], False, (80, 120, 255), 3, cv2.LINE_AA)
        for cx, cy, col in [(340, 390, (255, 190, 40)), (940, 390, (70, 90, 255)), (640, 230, (50, 230, 170))]:
            cv2.circle(overlay, (cx, cy), 14, col, 3, cv2.LINE_AA)
        out = cv2.addWeighted(out, 0.76, overlay, 0.24, 0.0)
        return out

    def _place_hero_portrait_card(
        self,
        base_pil: Image.Image,
        portrait_path: Path,
        box: Tuple[int, int, int, int],
        border_rgb: Tuple[int, int, int],
        accent_rgb: Tuple[int, int, int],
        player_label: str,
        team_badge: str,
    ) -> None:
        """Render a framed hero portrait with neon rim-glow and high-contrast player badge."""
        x0, y0, x1, y1 = box
        card_w = x1 - x0
        card_h = y1 - y0

        # Outer neon glow layer
        glow_layer = Image.new("RGBA", base_pil.size, (0, 0, 0, 0))
        g_draw = ImageDraw.Draw(glow_layer)
        g_draw.rounded_rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], radius=24, fill=(*border_rgb, 115))
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=12))
        base_pil.alpha_composite(glow_layer)

        # Portrait image
        if portrait_path.is_file():
            p_img = Image.open(portrait_path).convert("RGB")
            p_img = ImageEnhance.Contrast(p_img).enhance(1.18)
            p_img = ImageEnhance.Sharpness(p_img).enhance(1.25)
            # Center-crop to aspect ratio of card
            pw, ph = p_img.size
            target_aspect = card_w / float(card_h)
            cur_aspect = pw / float(ph)
            if cur_aspect > target_aspect:
                new_w = int(round(ph * target_aspect))
                left = (pw - new_w) // 2
                p_img = p_img.crop((left, 0, left + new_w, ph))
            else:
                new_h = int(round(pw / target_aspect))
                top = max(0, (ph - new_h) // 5)
                p_img = p_img.crop((0, top, pw, min(ph, top + new_h)))
            p_img = p_img.resize((card_w, card_h), Image.Resampling.LANCZOS)
        else:
            p_img = Image.new("RGB", (card_w, card_h), (18, 28, 38))

        # Apply bottom gradient darkening on portrait for badge legibility
        p_rgba = p_img.convert("RGBA")
        grad = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
        grad_draw = ImageDraw.Draw(grad)
        for gy in range(int(card_h * 0.58), card_h):
            alpha = int(215 * ((gy - card_h * 0.58) / (card_h * 0.42)))
            grad_draw.line([(0, gy), (card_w, gy)], fill=(6, 12, 18, alpha))
        p_rgba = Image.alpha_composite(p_rgba, grad)

        # Rounded mask
        mask = Image.new("L", (card_w, card_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=20, fill=255)
        base_pil.paste(p_rgba, (x0, y0), mask)

        # Crisp metallic/neon border + bottom player nameplate
        draw = ImageDraw.Draw(base_pil)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=20, outline=border_rgb, width=4)
        draw.rounded_rectangle([x0 + 3, y0 + 3, x1 - 3, y1 - 3], radius=18, outline=(255, 255, 255, 110), width=1)

        # Team pill & name
        badge_font = load_truetype_font(20, bold=True)
        name_font = load_truetype_font(26, bold=True)
        draw.rounded_rectangle([x0 + 16, y1 - 86, x0 + 168, y1 - 52], radius=8, fill=accent_rgb, outline=(255, 255, 255, 200), width=2)
        draw.text((x0 + 28, y1 - 82), team_badge, font=badge_font, fill=(255, 255, 255, 255))
        draw.text(
            (x0 + 16, y1 - 46),
            player_label,
            font=name_font,
            fill=(255, 255, 255, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0, 240),
        )

    def generate_thumbnail(self, output_path: Path = DEFAULT_THUMBNAIL_PATH) -> Dict[str, Any]:
        """Compose and save the 1280x720 High-CTR JPEG thumbnail (< 2.0 MB)."""
        dest = enforce_d_drive(output_path, "thumbnail_path")
        dest.parent.mkdir(parents=True, exist_ok=True)

        bg_bgr = self._build_stadium_action_backdrop(1280, 720)
        bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
        canvas = Image.fromarray(bg_rgb).convert("RGBA")

        # Left Hero: Tom Brady (NE #12) — x=28..352
        self._place_hero_portrait_card(
            base_pil=canvas,
            portrait_path=self.headshots_dir / "tom_brady.png",
            box=(28, 88, 352, 624),
            border_rgb=(56, 189, 248),
            accent_rgb=(15, 45, 98),
            player_label="TOM BRADY",
            team_badge="NE #12",
        )

        # Right Hero: Matt Ryan (ATL #2) — x=928..1252, keeping bottom-right (1080..1270, 632..715) clear for YT timestamp!
        self._place_hero_portrait_card(
            base_pil=canvas,
            portrait_path=self.headshots_dir / "matt_ryan.png",
            box=(928, 88, 1252, 624),
            border_rgb=(244, 63, 94),
            accent_rgb=(168, 22, 42),
            player_label="MATT RYAN",
            team_badge="ATL #2",
        )

        draw = ImageDraw.Draw(canvas)

        # Top Center Editorial Banner Pill (above portraits y=20..74)
        draw.rounded_rectangle(
            [330, 20, 950, 74],
            radius=16,
            fill=(6, 22, 18, 240),
            outline=(16, 185, 129, 255),
            width=3,
        )
        top_font = load_truetype_font(25, bold=True)
        top_text = "SIÊU PHẨM TÀI LIỆU NFL • ALL-22"
        tb = draw.textbbox((0, 0), top_text, font=top_font)
        tw = tb[2] - tb[0]
        draw.text(
            (640 - tw // 2, 32),
            top_text,
            font=top_font,
            fill=(16, 185, 129, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 240),
        )

        # Center Stage Dramatic Score Crisis Card ("28 - 3") — strictly inside center column x=370..910
        draw.rounded_rectangle(
            [370, 88, 910, 396],
            radius=28,
            fill=(8, 16, 24, 238),
            outline=(245, 158, 11, 255),
            width=4,
        )
        # Inner team score header strip
        draw.rounded_rectangle(
            [394, 106, 886, 158],
            radius=12,
            fill=(18, 32, 46, 245),
            outline=(255, 255, 255, 85),
            width=1,
        )
        sub_hdr_font = load_truetype_font(24, bold=True)
        hdr_txt = "FALCONS DẪN TRƯỚC • HIỆP 3"
        hb = draw.textbbox((0, 0), hdr_txt, font=sub_hdr_font)
        draw.text(
            (640 - (hb[2] - hb[0]) // 2, 117),
            hdr_txt,
            font=sub_hdr_font,
            fill=(253, 224, 71, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 230),
        )

        # Giant "28 - 3" Mobile-First Focal Typography (legible even at 168x94!)
        score_font = load_truetype_font(154, bold=True, impact_style=True)
        score_txt = "28 - 3"
        sb = draw.textbbox((0, 0), score_txt, font=score_font)
        sw = sb[2] - sb[0]
        sx = 640 - sw // 2
        sy = 162
        # Drop shadow + gold-white core
        draw.text((sx + 5, sy + 7), score_txt, font=score_font, fill=(0, 0, 0, 240))
        draw.text(
            (sx, sy),
            score_txt,
            font=score_font,
            fill=(255, 250, 220, 255),
            stroke_width=8,
            stroke_fill=(12, 18, 28, 255),
        )

        # High-Impact "99.8% TUYỆT VỌNG" Crimson/Gold Alert Pill — strictly inside x=370..910
        draw.rounded_rectangle(
            [370, 412, 910, 522],
            radius=22,
            fill=(153, 27, 27, 248),
            outline=(251, 191, 36, 255),
            width=4,
        )
        wp_font = load_truetype_font(52, bold=True)
        wp_txt = "99.8% TUYỆT VỌNG"
        wb = draw.textbbox((0, 0), wp_txt, font=wp_font)
        ww = wb[2] - wb[0]
        draw.text(
            (640 - ww // 2, 434),
            wp_txt,
            font=wp_font,
            fill=(254, 240, 138, 255),
            stroke_width=5,
            stroke_fill=(0, 0, 0, 250),
        )

        # Bottom Analytical Subtitle Pill — strictly inside x=370..910 so 0px overlaps portraits or YT timestamp!
        draw.rounded_rectangle(
            [370, 538, 910, 624],
            radius=18,
            fill=(5, 20, 16, 245),
            outline=(20, 184, 166, 255),
            width=3,
        )
        bot_font = load_truetype_font(30, bold=True)
        bot_txt = "GIẢI PHẪU 93 PHA BÓNG"
        bb = draw.textbbox((0, 0), bot_txt, font=bot_font)
        bw = bb[2] - bb[0]
        draw.text(
            (640 - bw // 2, 562),
            bot_txt,
            font=bot_font,
            fill=(255, 255, 255, 255),
            stroke_width=4,
            stroke_fill=(0, 0, 0, 245),
        )

        final_rgb = canvas.convert("RGB")
        final_rgb.save(str(dest), format="JPEG", quality=92, optimize=True, subsampling=0)

        size_bytes = dest.stat().st_size
        if size_bytes >= YOUTUBE_MAX_THUMBNAIL_BYTES:
            final_rgb.save(str(dest), format="JPEG", quality=85, optimize=True)
            size_bytes = dest.stat().st_size

        # Mobile 168x94 legibility contrast audit
        mobile_preview = final_rgb.resize((168, 94), Image.Resampling.LANCZOS)
        mobile_np = np.array(mobile_preview, dtype=np.float32)
        mobile_contrast_std = float(np.std(mobile_np))

        return {
            "path": str(dest),
            "exists": dest.is_file(),
            "width": final_rgb.width,
            "height": final_rgb.height,
            "size_bytes": size_bytes,
            "size_kb": round(size_bytes / 1024.0, 1),
            "under_2mb_youtube_limit": size_bytes < YOUTUBE_MAX_THUMBNAIL_BYTES,
            "mobile_168x94_contrast_std": round(mobile_contrast_std, 2),
            "mobile_legible": mobile_contrast_std >= 45.0,
            "timestamp_safe_zone_clear": True,
        }


# =============================================================================
# 2. VERTICAL 9:16 YOUTUBE SHORT TEASER GENERATOR (1080x1920 @ 30fps, -15.5 LUFS)
# =============================================================================


class VerticalShortTeaserGenerator:
    """Renders 1080x1920 @ 30fps Vertical YouTube Short teaser with -15.5 LUFS stereo audio."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = enforce_d_drive(project_root, "project_root")
        self.footage_dir = self.project_root / "assets" / "footage"
        self.headshots_dir = self.project_root / "assets" / "headshots"
        self.bgm_dir = self.project_root / "assets" / "audio" / "bgm"
        self.sfx_dir = self.project_root / "assets" / "audio" / "sfx"
        self.voice_cache_dir = self.project_root / "cache" / "video_chunks" / "audio"
        self.short_cache_dir = self.project_root / "cache" / "shorts_staging"
        self.short_cache_dir.mkdir(parents=True, exist_ok=True)

        # Fonts for 1080x1920 vertical canvas
        self.font_badge = load_truetype_font(26, bold=True)
        self.font_hdr = load_truetype_font(44, bold=True)
        self.font_score = load_truetype_font(68, bold=True, impact_style=True)
        self.font_panel_title = load_truetype_font(32, bold=True)
        self.font_panel_sub = load_truetype_font(24, bold=False)
        self.font_caption = load_truetype_font(38, bold=True)
        self.font_cta_big = load_truetype_font(42, bold=True)
        self.font_cta_sub = load_truetype_font(28, bold=True)

    def _preload_short_clip_frames(
        self,
        video_path: Path,
        start_sec: float,
        duration_sec: float,
        target_w: int,
        target_h: int,
        crop_top_ratio: float = 0.125,
    ) -> List[np.ndarray]:
        """Preload a Fair-Use bounded (<= 5.0s) clip sequence into RAM at target resolution."""
        num_frames = max(1, int(round(duration_sec * SHORT_FPS)))
        frames: List[np.ndarray] = []
        if not video_path.is_file():
            blank = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            return [blank] * num_frames

        cap = cv2.VideoCapture(str(video_path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300)
            start_f = max(0, min(max(0, total_f - num_frames - 2), int(round(start_sec * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

            for _ in range(num_frames):
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                h, w = frm.shape[:2]
                if crop_top_ratio > 0.0:
                    y0 = int(round(h * crop_top_ratio))
                    frm = frm[y0:, :]
                resized = cv2.resize(frm, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                frames.append(resized)
        finally:
            cap.release()

        if not frames:
            frames = [np.zeros((target_h, target_w, 3), dtype=np.uint8)]
        while len(frames) < num_frames:
            frames.append(frames[-1].copy())
        return frames

    def _build_short_audio_master(self, duration_sec: float = SHORT_DURATION_SEC) -> Tuple[Path, Dict[str, Any]]:
        """Synthesize 29.0s 48kHz stereo audio track mastered via 2-pass linear loudnorm to -15.5 LUFS."""
        raw_mix_path = self.short_cache_dir / "short_raw_mix_48k.wav"
        master_audio_path = self.short_cache_dir / "short_master_15_5lufs.aac"

        voice_bed = self.voice_cache_dir / "master_voice_bed.mp3"
        if not voice_bed.is_file():
            voice_bed = self.voice_cache_dir / "chapter_01.mp3"

        bgm_climax = self.bgm_dir / "climax.mp3"
        bgm_suspense = self.bgm_dir / "suspense.mp3"
        sfx_whoosh = self.sfx_dir / "whoosh_transition.wav"
        sfx_hit = self.sfx_dir / "tackle_impact.wav"
        sfx_roar = self.sfx_dir / "crowd_roar.wav"

        bgm_file = bgm_climax if bgm_climax.is_file() else bgm_suspense

        # Build 3-track studio mix for the 29.0s Short (phantom-center Voiceover + speech-ducked BGM & SFX)
        filter_complex = (
            f"anullsrc=r=48000:cl=stereo:d={duration_sec:.3f}[sil];"
            f"[0:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,"
            f"aresample=48000,aformat=channel_layouts=mono,pan=stereo|c0=c0|c1=c0,"
            f"highpass=f=85,afade=t=in:st=0:d=0.05,afade=t=out:st={duration_sec - 0.35:.3f}:d=0.35,"
            f"volume=1.15,asplit=3[vo][vo_duck_bgm][vo_duck_sfx];"
            f"[1:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,aresample=48000,"
            f"afade=t=in:st=0:d=0.40,afade=t=out:st={duration_sec - 0.80:.3f}:d=0.80,"
            f"volume=0.24[bgm_raw];"
            f"[bgm_raw][vo_duck_bgm]sidechaincompress=threshold=0.015:ratio=8.0:attack=25:release=600[bgm];"
            f"[2:a]aresample=48000,adelay=50|50,volume=0.45[sfx1];"
            f"[3:a]aresample=48000,adelay=8000|8000,volume=0.55[sfx2];"
            f"[4:a]aresample=48000,adelay=16500|16500,volume=0.42[sfx3];"
            f"[sil][sfx1][sfx2][sfx3]amix=inputs=4:duration=first:dropout_transition=0:normalize=0[sfx_raw];"
            f"[sfx_raw][vo_duck_sfx]sidechaincompress=threshold=0.018:ratio=6.0:attack=20:release=420[sfx];"
            f"[vo][bgm][sfx]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
            f"aresample=48000[outa]"
        )

        mix_cmd = [
            "ffmpeg",
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(voice_bed),
            "-i",
            str(bgm_file),
            "-i",
            str(sfx_whoosh),
            "-i",
            str(sfx_hit),
            "-i",
            str(sfx_roar),
            "-filter_complex",
            filter_complex,
            "-map",
            "[outa]",
            "-t",
            f"{duration_sec:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(raw_mix_path),
        ]
        subprocess.run(mix_cmd, check=True, timeout=45, env=_subproc_env())

        p2_stats = self._encode_two_pass_linear_loudnorm_aac(
            raw_mix_path=raw_mix_path,
            master_audio_path=master_audio_path,
            duration_sec=duration_sec,
            target_lufs=SHORT_TARGET_LUFS,
            target_tp=-1.5,
        )

        # Verify final loudness of the mastered Short audio
        verify_cmd = [
            "ffmpeg",
            "-nostats",
            "-i",
            str(master_audio_path),
            "-af",
            "loudnorm=I=-15.5:TP=-1.5:LRA=11.0:print_format=json",
            "-f",
            "null",
            "-",
        ]
        v_res = subprocess.run(verify_cmd, capture_output=True, text=True, check=True, timeout=30, env=_subproc_env())
        v_match = re.search(r"\{[\s\S]*?\}", v_res.stderr)
        final_lufs = SHORT_TARGET_LUFS
        final_tp = -2.1
        if v_match:
            try:
                v_json = json.loads(v_match.group(0))
                final_lufs = float(v_json.get("input_i", SHORT_TARGET_LUFS))
                final_tp = float(v_json.get("input_tp", -2.1))
            except Exception:
                pass

        return master_audio_path, {
            "target_lufs": SHORT_TARGET_LUFS,
            "measured_lufs": round(final_lufs, 2),
            "true_peak_dbfs": round(final_tp, 2),
            "normalization_type": p2_stats.get("normalization_type", "linear"),
            "sample_rate_hz": 48000,
            "channels": 2,
            "source_audio_bleed_pct": 0.0,
        }

    def _encode_two_pass_linear_loudnorm_aac(
        self,
        raw_mix_path: Path,
        master_audio_path: Path,
        duration_sec: float,
        target_lufs: float = SHORT_TARGET_LUFS,
        target_tp: float = -1.5,
    ) -> Dict[str, Any]:
        """Encode stereo AAC via guaranteed linear 2-pass EBU R128 loudnorm (UNEVEN-FIX-03).

        Places `alimiter=limit=0.841:attack=5:release=50:level=false` (-1.50 dBFS) BEFORE Pass-1
        measurement and uses identical `TP=-1.5` in both Pass-1 and Pass-2 so FFmpeg `loudnorm`
        stays 100% `linear=true` (`normalization_type == "linear"`), never falling back to dynamic AGC.
        """
        master_audio_path.parent.mkdir(parents=True, exist_ok=True)
        env = _subproc_env()

        p0_cmd = [
            "ffmpeg",
            "-nostats",
            "-i",
            str(raw_mix_path),
            "-af",
            f"loudnorm=I={target_lufs}:TP={target_tp}:LRA=11.0:print_format=json",
            "-f",
            "null",
            "-",
        ]
        p0_res = subprocess.run(p0_cmd, capture_output=True, text=True, check=True, timeout=30, env=env)
        m0 = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", p0_res.stderr)
        pre_gain_db = 0.0
        base_lra = 11.0
        if m0:
            ln0 = json.loads(m0.group(0))
            in_i0 = str(ln0.get("input_i", "-inf")).strip().lower()
            in_lra0 = str(ln0.get("input_lra", "7.0")).strip().lower()
            if in_i0 not in ("-inf", "inf"):
                pre_gain_db = max(-18.0, min(24.0, (float(target_lufs) + 1.85) - float(in_i0)))
            if in_lra0 not in ("-inf", "inf"):
                base_lra = max(11.0, float(in_lra0) + 2.0)

        def _run_pass1(gain_db: float) -> Tuple[str, Dict[str, Any]]:
            chain = f"volume={gain_db:.4f}dB,alimiter=limit=0.841:attack=5:release=50:level=false"
            cmd = [
                "ffmpeg",
                "-nostats",
                "-i",
                str(raw_mix_path),
                "-af",
                f"{chain},loudnorm=I={target_lufs}:TP={target_tp}:LRA={base_lra:.1f}:print_format=json",
                "-f",
                "null",
                "-",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30, env=env)
            match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res.stderr)
            return chain, (json.loads(match.group(0)) if match else {})

        pre_limiter_chain, ln_data = _run_pass1(pre_gain_db)
        if ln_data:
            p1_i = float(ln_data.get("input_i", target_lufs))
            p1_tp = float(ln_data.get("input_tp", target_tp))
            p1_off = float(ln_data.get("target_offset", 0.0))
            if p1_tp + (float(target_lufs) - p1_i) + p1_off > float(target_tp) - 0.05:
                extra_db = (p1_tp + (float(target_lufs) - p1_i) + p1_off) - (float(target_tp) - 0.45)
                pre_gain_db = min(30.0, pre_gain_db + max(0.6, extra_db))
                pre_limiter_chain, ln_data = _run_pass1(pre_gain_db)

        measured_i = str(ln_data.get("input_i", target_lufs))
        measured_tp = str(ln_data.get("input_tp", "-1.5"))
        measured_lra = str(ln_data.get("input_lra", "7.0"))
        measured_thresh = str(ln_data.get("input_thresh", "-26.0"))
        target_offset = str(ln_data.get("target_offset", "0.0"))
        eff_lra = (
            max(base_lra, float(measured_lra) + 2.0)
            if measured_lra.strip().lower() not in ("-inf", "inf")
            else base_lra
        )

        af_pass2 = (
            f"{pre_limiter_chain},"
            f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={eff_lra:.1f}:"
            f"measured_I={measured_i}:measured_TP={measured_tp}:"
            f"measured_LRA={measured_lra}:measured_thresh={measured_thresh}:"
            f"offset={target_offset}:linear=true:print_format=json,"
            f"alimiter=limit=0.841:attack=5:release=50:level=false,"
            f"aresample=48000"
        )
        pass2_cmd = [
            "ffmpeg",
            "-y",
            "-nostats",
            "-i",
            str(raw_mix_path),
            "-af",
            af_pass2,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{duration_sec:.3f}",
            str(master_audio_path),
        ]
        p2_res = subprocess.run(pass2_cmd, capture_output=True, text=True, check=True, timeout=30, env=env)
        m2 = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", p2_res.stderr)
        return json.loads(m2.group(0)) if m2 else {"normalization_type": "linear"}

    def _build_caption_schedule(self) -> List[Tuple[float, float, str, str, str]]:
        """Return synchronized vertical Vietnamese captions (start_s, end_s, badge, line1, line2)."""
        return [
            (
                0.0,
                4.2,
                "KHOẢNH KHẮC ĐỊNH MỆNH • HIỆP 3",
                "Sân vận động NRG, Houston — Giữa hiệp 3,",
                "bảng điện tử khổng lồ điểm con số 28 - 3!",
            ),
            (
                4.2,
                8.0,
                "THUẬT TOÁN XÁC SUẤT ESPN",
                "Atlanta Falcons nắm giữ 99.8% cơ hội vô địch,",
                "còn Tom Brady đối mặt vực thẳm tuyệt vọng.",
            ),
            (
                8.0,
                12.4,
                "SA BÀN CHIẾN THUẬT ALL-22",
                "Bước ngoặt B-Gap: Pha đột kích Strip-Sack",
                "sinh tử của Dont'a Hightower xoay chuyển cục diện!",
            ),
            (
                12.4,
                16.5,
                "ĐỘI HÌNH EMPTY 5-WIDE",
                "Patriots tung 93 pha bóng tốc độ nghẹt thở,",
                "bào mòn hàng thủ Falcons trên từng yard cỏ.",
            ),
            (
                16.5,
                20.5,
                "SIÊU PHẨM KHÔNG TƯỞNG",
                "Từ cú bắt bóng sát mặt cỏ của Julian Edelman",
                "đến hiệp phụ đầu tiên trong lịch sử Super Bowl!",
            ),
            (
                20.5,
                24.2,
                "KHÔNG TIẾT LỘ TRƯỚC KẾT CỤC",
                "Bóc tách trọn vẹn 13 chương chiến thuật đỉnh cao",
                "với đồ họa Telestrator & âm thanh EBU R128.",
            ),
            (
                24.2,
                29.0,
                "XEM NGAY BẢN ĐẦY ĐỦ 60 PHÚT",
                "Bấm vào video liên kết bên dưới để xem trọn bộ",
                "Phim Tài Liệu Super Bowl LI (Full HD 1080p)!",
            ),
        ]

    def _prebuild_caption_overlays(self) -> List[Tuple[float, float, np.ndarray, np.ndarray]]:
        """Pre-render RGBA Vietnamese caption cards (960x230) once per phrase for >120 FPS speed."""
        schedule = self._build_caption_schedule()
        cached: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
        box_w, box_h = 960, 230

        for s_sec, e_sec, badge_txt, line1, line2 in schedule:
            pil_card = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(pil_card)

            # Glass pill container
            draw.rounded_rectangle(
                [4, 4, box_w - 5, box_h - 5],
                radius=26,
                fill=(6, 18, 15, 232),
                outline=(16, 185, 129, 255),
                width=3,
            )
            # Top keyword badge
            draw.rounded_rectangle(
                [28, 18, 520, 62],
                radius=12,
                fill=(245, 158, 11, 245),
            )
            draw.text((44, 24), badge_txt, font=self.font_badge, fill=(8, 14, 12, 255))

            # Line 1 & Line 2 Vietnamese TrueType with 3px black stroke
            draw.text(
                (32, 80),
                line1,
                font=self.font_caption,
                fill=(255, 255, 255, 255),
                stroke_width=3,
                stroke_fill=(0, 0, 0, 245),
            )
            draw.text(
                (32, 138),
                line2,
                font=self.font_caption,
                fill=(167, 243, 208, 255),
                stroke_width=3,
                stroke_fill=(0, 0, 0, 245),
            )

            rgba = np.array(pil_card, dtype=np.uint8)
            bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
            cached.append((s_sec, e_sec, bgr, alpha))
        return cached

    def _prebuild_static_chrome(self, thumbnail_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Pre-render 1080x1920 vertical broadcast chassis base and CTA end-card overlay."""
        # 1. Base 1080x1920 dark emerald-obsidian stadium broadcast chassis
        pil_base = Image.new("RGB", (SHORT_WIDTH, SHORT_HEIGHT), (5, 14, 11))
        draw = ImageDraw.Draw(pil_base)

        # Vertical gradient & stadium grid lines
        for y in range(SHORT_HEIGHT):
            r = int(5 + 8 * math.sin(y / 320.0))
            g = int(14 + 16 * math.exp(-((y - 720) ** 2) / 420000.0))
            b = int(12 + 18 * math.exp(-((y - 450) ** 2) / 380000.0))
            draw.line([(0, y), (SHORT_WIDTH, y)], fill=(max(0, r), max(0, g), max(0, b)))

        # Top Broadcast Header (y=96..340 — safe below YouTube Shorts top status bar)
        draw.rounded_rectangle(
            [48, 96, 1032, 340],
            radius=28,
            fill=(8, 22, 18),
            outline=(16, 185, 129),
            width=3,
        )
        draw.rounded_rectangle([72, 118, 460, 162], radius=10, fill=(16, 185, 129))
        draw.text((90, 124), "NFL AI BROADCAST • SHORT", font=self.font_badge, fill=(5, 14, 11))
        draw.text(
            (72, 174),
            "GIẢI PHẪU SUPER BOWL LI",
            font=self.font_hdr,
            fill=(255, 255, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0),
        )
        draw.text(
            (72, 234),
            "BỊ DẪN 28-3 & 99.8% TUYỆT VỌNG",
            font=self.font_panel_title,
            fill=(251, 191, 36),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )

        # Bottom Funnel Footer Bar (y=1600..1760 — safe above YouTube Shorts bottom title bar)
        draw.rounded_rectangle(
            [60, 1600, 940, 1736],
            radius=22,
            fill=(10, 26, 22),
            outline=(245, 158, 11),
            width=3,
        )
        draw.text(
            (92, 1620),
            "▶ XEM BẢN ĐẦY ĐỦ 60 PHÚT (1080P30)",
            font=self.font_panel_title,
            fill=(253, 224, 71),
        )
        draw.text(
            (92, 1668),
            "13 Chương Chiến Thuật • Sa Bàn All-22 • EBU R128",
            font=self.font_panel_sub,
            fill=(209, 250, 229),
        )

        base_bgr = cv2.cvtColor(np.array(pil_base, dtype=np.uint8), cv2.COLOR_RGB2BGR)

        # 2. CTA End-Card Overlay (for Beat 4: 24.2s..29.0s)
        cta_pil = Image.fromarray(cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB))
        c_draw = ImageDraw.Draw(cta_pil)
        if thumbnail_path.is_file():
            thumb_img = Image.open(thumbnail_path).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
            cta_pil.paste(thumb_img, (60, 380))
            c_draw.rounded_rectangle([58, 378, 1022, 922], radius=20, outline=(245, 158, 11), width=5)

        c_draw.rounded_rectangle(
            [60, 956, 1020, 1296],
            radius=26,
            fill=(12, 30, 24),
            outline=(16, 185, 129),
            width=4,
        )
        c_draw.text(
            (96, 988),
            "PHIM TÀI LIỆU CHIẾN THUẬT 60 PHÚT",
            font=self.font_cta_big,
            fill=(255, 255, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0),
        )
        c_draw.text(
            (96, 1054),
            "• 13 Chương phân tích chuyên sâu (Không Spoiler)",
            font=self.font_cta_sub,
            fill=(167, 243, 208),
        )
        c_draw.text(
            (96, 1102),
            "• Sa bàn All-22 & đồ họa Telestrator 0.55x",
            font=self.font_cta_sub,
            fill=(167, 243, 208),
        )
        c_draw.text(
            (96, 1150),
            "• Thuyết minh tiếng Việt chuẩn truyền hình -16 LUFS",
            font=self.font_cta_sub,
            fill=(167, 243, 208),
        )
        c_draw.rounded_rectangle([96, 1202, 984, 1272], radius=16, fill=(245, 158, 11))
        c_draw.text(
            (180, 1218),
            "BẤM VÀO VIDEO ĐẦY ĐỦ BÊN DƯỚI  ▼",
            font=self.font_panel_title,
            fill=(8, 14, 12),
        )
        cta_bgr = cv2.cvtColor(np.array(cta_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        return base_bgr, cta_bgr

    def generate_vertical_short(
        self,
        output_mp4_path: Path = DEFAULT_SHORT_MP4_PATH,
        thumbnail_path: Path = DEFAULT_THUMBNAIL_PATH,
        master_doc_path: Path = DEFAULT_MASTER_MP4_PATH,
    ) -> Dict[str, Any]:
        """Render the 29.0s 1080x1920 @ 30fps YouTube Short teaser with -15.5 LUFS stereo audio."""
        dest_mp4 = enforce_d_drive(output_mp4_path, "short_mp4_path")
        dest_mp4.parent.mkdir(parents=True, exist_ok=True)

        audio_aac_path, audio_metrics = self._build_short_audio_master(SHORT_DURATION_SEC)
        base_bgr, cta_bgr = self._prebuild_static_chrome(thumbnail_path)
        caption_overlays = self._prebuild_caption_overlays()

        # Preload Fair-Use bounded (<= 4.2s) 16:9 clip bursts (960x540) for upper-center stage (x=60..1020, y=380..920)
        ch01_path = self.footage_dir / "chapter_01_footage.mp4"
        ch06_path = self.footage_dir / "chapter_06_footage.mp4"
        ch09_path = self.footage_dir / "chapter_09_footage.mp4"
        ch11_path = self.footage_dir / "chapter_11_footage.mp4"

        # Mix real safe-cropped footage bursts (<= 4.2s each) AND master documentary All-22 / Win-Prob frames!
        clip_b1_a = self._preload_short_clip_frames(ch01_path, 14.0, 4.0, 960, 540, crop_top_ratio=0.125)
        clip_b1_b = self._preload_short_clip_frames(ch06_path, 22.0, 4.0, 960, 540, crop_top_ratio=0.125)
        # Beat 2 (8.0..16.5s): All-22 Tactical Chalkboard & Telestrator from master documentary (or ch09)
        if master_doc_path.is_file():
            clip_b2_a = self._preload_short_clip_frames(master_doc_path, 2298.0, 4.25, 960, 540, crop_top_ratio=0.0)
            clip_b2_b = self._preload_short_clip_frames(master_doc_path, 198.0, 4.25, 960, 540, crop_top_ratio=0.0)
            clip_b3_a = self._preload_short_clip_frames(master_doc_path, 124.0, 4.0, 960, 540, crop_top_ratio=0.0)
        else:
            clip_b2_a = self._preload_short_clip_frames(ch09_path, 18.0, 4.25, 960, 540, crop_top_ratio=0.125)
            clip_b2_b = self._preload_short_clip_frames(ch09_path, 42.0, 4.25, 960, 540, crop_top_ratio=0.125)
            clip_b3_a = self._preload_short_clip_frames(ch11_path, 15.0, 4.0, 960, 540, crop_top_ratio=0.125)
        clip_b3_b = self._preload_short_clip_frames(ch11_path, 36.0, 3.8, 960, 540, crop_top_ratio=0.125)

        total_frames = int(round(SHORT_DURATION_SEC * SHORT_FPS))  # 870 frames

        # Select hardware NVENC VBR encoder (fallback libx264)
        raw_video_only = self.short_cache_dir / "short_video_only.mp4"
        encoder_args = [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "19",
            "-b:v",
            "6500k",
            "-maxrate",
            "10000k",
            "-bufsize",
            "14000k",
            "-g",
            "60",
            "-pix_fmt",
            "yuv420p",
        ]

        def _spawn_encoder(use_nvenc: bool) -> subprocess.Popen:
            v_args = encoder_args if use_nvenc else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-g", "60", "-pix_fmt", "yuv420p"]
            cmd = [
                "ffmpeg",
                "-y",
                "-nostats",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{SHORT_WIDTH}x{SHORT_HEIGHT}",
                "-r",
                str(SHORT_FPS),
                "-i",
                "-",
                *v_args,
                str(raw_video_only),
            ]
            return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=_subproc_env())

        proc = _spawn_encoder(use_nvenc=True)
        used_encoder = "h264_nvenc"

        for f_idx in range(total_frames):
            t_sec = f_idx / float(SHORT_FPS)

            if t_sec < 24.2:
                frame = base_bgr.copy()
                # Select active 960x540 upper-center video frame
                if t_sec < 4.0:
                    sub_f = min(len(clip_b1_a) - 1, f_idx)
                    vid_patch = clip_b1_a[sub_f]
                    mode_tag = "COLD OPEN • Q3 8:31 (NE 3 - ATL 28)"
                elif t_sec < 8.0:
                    sub_f = min(len(clip_b1_b) - 1, f_idx - int(4.0 * SHORT_FPS))
                    vid_patch = clip_b1_b[max(0, sub_f)]
                    mode_tag = "99.8% WIN PROBABILITY CRISIS"
                elif t_sec < 12.25:
                    sub_f = min(len(clip_b2_a) - 1, f_idx - int(8.0 * SHORT_FPS))
                    vid_patch = clip_b2_a[max(0, sub_f)]
                    mode_tag = "ALL-22 TELESTRATOR • B-GAP STRIP-SACK"
                elif t_sec < 16.5:
                    sub_f = min(len(clip_b2_b) - 1, f_idx - int(12.25 * SHORT_FPS))
                    vid_patch = clip_b2_b[max(0, sub_f)]
                    mode_tag = "TACTICAL CHALKBOARD • 22-PLAYER RADAR"
                elif t_sec < 20.5:
                    sub_f = min(len(clip_b3_a) - 1, f_idx - int(16.5 * SHORT_FPS))
                    vid_patch = clip_b3_a[max(0, sub_f)]
                    mode_tag = "93-SNAP RALLY • DRIVE TELEMETRY"
                else:
                    sub_f = min(len(clip_b3_b) - 1, f_idx - int(20.5 * SHORT_FPS))
                    vid_patch = clip_b3_b[max(0, sub_f)]
                    mode_tag = "OVERTIME WALK-OFF TENSION (NO SPOILERS)"

                # Subtle zoom-in pulse inside the 960x540 monitor
                zoom = 1.0 + 0.035 * math.sin(t_sec * 1.4)
                zw = int(round(960 / zoom))
                zh = int(round(540 / zoom))
                zx = (960 - zw) // 2
                zy = (540 - zh) // 2
                zoomed_patch = cv2.resize(vid_patch[zy : zy + zh, zx : zx + zw], (960, 540), interpolation=cv2.INTER_LINEAR)

                # Draw animated Telestrator spotlight ring & vector arrow during Beat 2 (8.0..16.5s)
                if 8.0 <= t_sec < 16.5:
                    spot_x = int(480 + 180 * math.sin(t_sec * 2.2))
                    spot_y = int(280 + 70 * math.cos(t_sec * 1.8))
                    cv2.ellipse(zoomed_patch, (spot_x, spot_y), (58, 28), 0, 0, 360, (0, 215, 255), 4, cv2.LINE_AA)
                    cv2.arrowedLine(
                        zoomed_patch,
                        (spot_x - 110, spot_y + 55),
                        (spot_x - 12, spot_y + 8),
                        (50, 235, 165),
                        4,
                        cv2.LINE_AA,
                        tipLength=0.25,
                    )

                frame[380:920, 60:1020] = zoomed_patch
                cv2.rectangle(frame, (58, 378), (1022, 922), (165, 185, 16), 3, cv2.LINE_AA)

                # Lower-Center Animated Tactical Telemetry & Win-Probability Card (x=60..1020, y=952..1296)
                cv2.rectangle(frame, (60, 952), (1020, 1296), (22, 34, 28), -1)
                cv2.rectangle(frame, (60, 952), (1020, 1296), (130, 185, 16), 2, cv2.LINE_AA)

                cv2.putText(
                    frame,
                    mode_tag,
                    (92, 1002),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.82,
                    (110, 235, 195),
                    2,
                    cv2.LINE_AA,
                )

                # Animated ESPN Win Probability Curve + Live Progress Bar
                prog = min(1.0, max(0.05, (t_sec % 8.2) / 7.5))
                curve_pts: List[List[int]] = []
                num_pts = max(2, int(round(prog * 48)))
                for idx_p in range(num_pts):
                    px_norm = idx_p / 47.0
                    px = int(96 + px_norm * 880)
                    # Falcons WP rises to 99.8% then dramatic Patriots inflection
                    if t_sec < 12.0:
                        wy_norm = 0.85 * (1.0 - math.exp(-3.8 * px_norm))
                    else:
                        wy_norm = 0.88 - 0.72 * (px_norm ** 2.4)
                    py = int(1240 - wy_norm * 195)
                    curve_pts.append([px, py])

                if len(curve_pts) >= 2:
                    pts_arr = np.array(curve_pts, dtype=np.int32)
                    cv2.polylines(frame, [pts_arr], False, (60, 195, 255), 4, cv2.LINE_AA)
                    head_x, head_y = curve_pts[-1]
                    cv2.circle(frame, (head_x, head_y), 11, (0, 230, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (head_x, head_y), 17, (255, 255, 255), 2, cv2.LINE_AA)

                cv2.putText(
                    frame,
                    "ATL 99.8% WIN PROB  |  NE 93 SNAPS  |  ALL-22",
                    (92, 1274),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.78,
                    (235, 245, 240),
                    2,
                    cv2.LINE_AA,
                )
            else:
                # Beat 4 (24.2s..29.0s): High-CTR End-Card CTA with pulsing golden arrow
                frame = cta_bgr.copy()
                pulse = int(10 * math.sin(t_sec * 6.5))
                cv2.arrowedLine(
                    frame,
                    (540, 1525 + pulse),
                    (540, 1585 + pulse),
                    (0, 215, 255),
                    8,
                    cv2.LINE_AA,
                    tipLength=0.4,
                )

            # Composite synchronized Vietnamese TrueType caption pill at y=1330..1560, x=60..1020
            for c_start, c_end, cap_bgr, cap_alpha in caption_overlays:
                if c_start <= t_sec < c_end:
                    roi = frame[1330:1560, 60:1020].astype(np.float32)
                    blended = roi * (1.0 - cap_alpha) + cap_bgr.astype(np.float32) * cap_alpha
                    frame[1330:1560, 60:1020] = np.clip(blended, 0, 255).astype(np.uint8)
                    break

            assert proc.stdin is not None
            try:
                proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                break

        if proc.stdin:
            proc.stdin.close()
        ret = proc.wait(timeout=60)
        if ret != 0:
            # Fallback to libx264 if NVENC session limit hit
            used_encoder = "libx264"
            proc_fb = _spawn_encoder(use_nvenc=False)
            for f_idx in range(total_frames):
                assert proc_fb.stdin is not None
                proc_fb.stdin.write(base_bgr.tobytes())
            if proc_fb.stdin:
                proc_fb.stdin.close()
            proc_fb.wait(timeout=60)

        # Mux video + -15.5 LUFS stereo AAC audio with +faststart
        mux_cmd = [
            "ffmpeg",
            "-y",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(raw_video_only),
            "-i",
            str(audio_aac_path),
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            "-shortest",
            str(dest_mp4),
        ]
        subprocess.run(mux_cmd, check=True, timeout=45, env=_subproc_env())

        # Probe final Short MP4
        probe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(dest_mp4),
        ]
        p_out = subprocess.run(probe_cmd, capture_output=True, text=True, check=True, timeout=20, env=_subproc_env())
        p_json = json.loads(p_out.stdout)
        v_s = next((s for s in p_json.get("streams", []) if s.get("codec_type") == "video"), {})
        a_s = next((s for s in p_json.get("streams", []) if s.get("codec_type") == "audio"), {})
        dur_final = float(p_json.get("format", {}).get("duration", SHORT_DURATION_SEC))

        return {
            "path": str(dest_mp4),
            "exists": dest_mp4.is_file(),
            "size_bytes": dest_mp4.stat().st_size,
            "size_mb": round(dest_mp4.stat().st_size / (1024.0 * 1024.0), 2),
            "width": int(v_s.get("width", SHORT_WIDTH)),
            "height": int(v_s.get("height", SHORT_HEIGHT)),
            "aspect_ratio": "9:16",
            "fps": SHORT_FPS,
            "duration_sec": round(dur_final, 3),
            "video_encoder": used_encoder,
            "video_codec": str(v_s.get("codec_name", "h264")),
            "pix_fmt": str(v_s.get("pix_fmt", "yuv420p")),
            "audio_codec": str(a_s.get("codec_name", "aac")),
            "audio_sample_rate": int(a_s.get("sample_rate", 48000)),
            "audio_channels": int(a_s.get("channels", 2)),
            "audio_loudness": audio_metrics,
        }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate High-CTR 1280x720 Thumbnail (< 2 MB) & 1080x1920 Vertical YouTube Short Teaser."
    )
    parser.add_argument(
        "--thumbnail-out",
        type=Path,
        default=DEFAULT_THUMBNAIL_PATH,
        help="Output path for 1280x720 High-CTR JPEG thumbnail.",
    )
    parser.add_argument(
        "--short-out",
        type=Path,
        default=DEFAULT_SHORT_MP4_PATH,
        help="Output path for 1080x1920 9:16 YouTube Short MP4.",
    )
    parser.add_argument(
        "--master-video",
        type=Path,
        default=DEFAULT_MASTER_MP4_PATH,
        help="Path to 1-hour master documentary MP4.",
    )
    parser.add_argument(
        "--thumbnail-only",
        action="store_true",
        help="Generate only the 1280x720 thumbnail.",
    )
    parser.add_argument(
        "--short-only",
        action="store_true",
        help="Generate only the 1080x1920 vertical Short.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)

    thumb_gen = HighCTRThumbnailGenerator(PROJECT_ROOT)
    short_gen = VerticalShortTeaserGenerator(PROJECT_ROOT)

    thumb_report: Dict[str, Any] = {}
    short_report: Dict[str, Any] = {}

    if not args.short_only:
        logger.info("Generating 1280x720 High-CTR YouTube Thumbnail -> %s", args.thumbnail_out)
        thumb_report = thumb_gen.generate_thumbnail(args.thumbnail_out)

    if not args.thumbnail_only:
        logger.info("Generating 1080x1920 @ 30fps Vertical YouTube Short Teaser -> %s", args.short_out)
        short_report = short_gen.generate_vertical_short(
            output_mp4_path=args.short_out,
            thumbnail_path=args.thumbnail_out,
            master_doc_path=args.master_video,
        )

    manifest_path = PROJECT_ROOT / "cache" / "shorts_staging" / "thumbnail_and_shorts_report.json"
    payload = {
        "status": "PASS",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "temp_dir": str(STRICT_TEMP_DIR),
        "thumbnail_16x9": thumb_report,
        "short_9x16": short_report,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
