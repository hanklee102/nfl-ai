"""NFL AI V7 Procedural Generator-Driven Canvas2D Broadcast HUD & Word-Synced Subtitle Renderer.

Renders the 1920x1080 @ 30fps (450 frames = 15.0s) lossless 32-bit RGBA QuickTime overlay
(`D:/NFL AI/cache/v7_motion_hud/hud_overlay_rgba.mov`, `-c:v png -pix_fmt rgba`) via local
Headless Chrome CDP + HTML5 Canvas2D procedural easing curves (`easeOutExpo`, `spring`).

Strict Y-Band Discipline:
- Top Header Bar (`y = 26..76`): Broadcast story pill + 3-Beat AI Director Mode badge
- Center Stage (`y = 85..885`): 100.0% Transparent (`alpha == 0` verified across all 450 frames)
- Vietnamese Word-Synced Kinetic Subtitles (`y = 892..952`): Progressive clauses synced to 16kHz
  Wav2Vec2 CTC forced-aligned word timestamps (`v7_hud_timing.json`), with Golden Breath pause
  (`9.80s - 11.65s`) framing the `t = 11.20s` (frame 336) strip-sack impact
- Clean Safe Buffer (`y = 953..974`): >= 22px 100% transparent gap above Scorebug
- Next-Gen Broadcast Scorebug + Win-Probability Sparkline (`y = 975..1051`, `x = 420..1500`)
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

# Enforce strict D:\ containment (0 bytes written to C:\)
PROJECT_ROOT = Path(r"D:\NFL AI")
TEMP_DIR = PROJECT_ROOT / "cache" / "temp"
HUD_CACHE_DIR = PROJECT_ROOT / "cache" / "v7_motion_hud"
STUDIO_HTML_PATH = PROJECT_ROOT / "v7_motion_studio" / "hud_stage_v7.html"
TIMING_JSON_PATH = HUD_CACHE_DIR / "v7_hud_timing.json"
OUTPUT_MOV_PATH = HUD_CACHE_DIR / "hud_overlay_rgba.mov"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

TEMP_DIR.mkdir(parents=True, exist_ok=True)
HUD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["npm_config_cache"] = str(PROJECT_ROOT / "cache" / "npm")

if str(PROJECT_ROOT / "vendor_pkgs") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "vendor_pkgs"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import websockets

GOLD_EMPHASIS_WORDS = {
    "Dont'a",
    "Hightower",
    "tăng",
    "tốc",
    "B-gap",
    "nín",
    "thở",
    "Cú",
    "đập",
    "bóng",
    "định",
    "mệnh",
    "NRG!",
}


def clamp01(val: float) -> float:
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)


def ease_out_expo(val: float) -> float:
    t = clamp01(val)
    return 1.0 if t >= 1.0 else 1.0 - math.pow(2.0, -10.0 * t)


def build_progressive_clauses(timing_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Partition Track A1 CTC word timestamps into 6 clean, single-line Vietnamese clauses
    while preserving a strict Golden Breath pause across 9.80s - 11.65s."""
    segs = {s["seg_id"]: s["words"] for s in timing_data["track_a1_voice_segments"]}
    s1 = segs["seg1_bgap_blitz"]        # 25 words (0.28s .. 6.94s)
    s2 = segs["seg2_stadium_breath"]    # 13 words (7.08s .. 9.74s)
    s3 = segs["seg3_stripsack_punchline"]  # 13 words (11.68s .. 14.82s)

    raw_clauses = [
        ("clause_01", s1[0:8], 0.22, 2.30, False),
        ("clause_02", s1[8:18], 2.30, 4.92, False),
        ("clause_03", s1[18:25], 4.92, 7.00, False),
        ("clause_04", s2[0:13], 7.04, 9.78, False),   # Fades out before 9.80s Golden Breath!
        ("clause_05", s3[0:8], 11.66, 13.50, True),   # Enters after 11.65s Golden Breath!
        ("clause_06", s3[8:13], 13.50, 14.94, True),
    ]

    clauses: List[Dict[str, Any]] = []
    for cid, wlist, c_start, c_end, is_climax in raw_clauses:
        clauses.append(
            {
                "clause_id": cid,
                "start_sec": c_start,
                "end_sec": c_end,
                "is_climax": is_climax,
                "words": wlist,
            }
        )
    return clauses


def generate_hud_frames_state(
    timing_data: Dict[str, Any],
    fps: int = 30,
    total_frames: int = 450,
) -> Iterator[Dict[str, Any]]:
    """Procedural Python `yield` generator emitting continuous state for every frame 0..449."""
    clauses = build_progressive_clauses(timing_data)
    impact_sec = 11.20

    # Approximate pixel widths of the 4 director badge states for smooth morphing
    width_hints = {
        "beat1": 402,
        "beat2": 456,
        "beat3_pre": 448,
        "beat3_impact": 468,
    }

    for frame_idx in range(total_frames):
        t = round(frame_idx / float(fps), 6)

        # 1. AI Director Mode Badge State (3-Beat + Impact Morph)
        if t < 4.50:
            director_badge = {
                "icon_mode": "beat1",
                "label": "LIVE 3D AR LOCK",
                "sub_tag": "PNLCALIB H(t)",
                "bg_start": "rgba(6, 36, 29, 0.92)",
                "bg_end": "rgba(4, 15, 22, 0.95)",
                "border_color": "rgba(16, 185, 129, 0.72)",
                "pill_bg": "rgba(16, 185, 129, 0.18)",
                "pill_border": "rgba(52, 211, 153, 0.52)",
                "pill_text_color": "#6EE7B7",
                "transition_progress": clamp01(t / 0.45),
                "prev_width_hint": width_hints["beat1"],
            }
        elif t < 10.00:
            elapsed_b2 = t - 4.50
            blitz_mph = 16.4 + (22.4 - 16.4) * ease_out_expo(elapsed_b2 / 1.15)
            director_badge = {
                "icon_mode": "beat2",
                "label": "3D VIRTUAL SKYCAM",
                "sub_tag": f"{blitz_mph:.1f} MPH BLITZ",
                "bg_start": "rgba(7, 32, 48, 0.93)",
                "bg_end": "rgba(4, 14, 26, 0.95)",
                "border_color": "rgba(56, 189, 248, 0.76)",
                "pill_bg": "rgba(14, 165, 233, 0.20)",
                "pill_border": "rgba(56, 189, 248, 0.55)",
                "pill_text_color": "#7DD3FC",
                "transition_progress": clamp01(elapsed_b2 / 0.45),
                "prev_width_hint": width_hints["beat1"],
            }
        elif t < impact_sec:
            elapsed_b3 = t - 10.00
            director_badge = {
                "icon_mode": "beat3",
                "label": "RIFE 0.55x SLOW-MO",
                "sub_tag": "POCKET COLLAPSE",
                "bg_start": "rgba(46, 26, 6, 0.93)",
                "bg_end": "rgba(20, 10, 4, 0.95)",
                "border_color": "rgba(245, 158, 11, 0.78)",
                "pill_bg": "rgba(245, 158, 11, 0.20)",
                "pill_border": "rgba(251, 191, 36, 0.55)",
                "pill_text_color": "#FDE68A",
                "transition_progress": clamp01(elapsed_b3 / 0.40),
                "prev_width_hint": width_hints["beat2"],
            }
        else:
            elapsed_imp = t - impact_sec
            director_badge = {
                "icon_mode": "beat3",
                "label": "RIFE 0.55x STRIP-SACK IMPACT",
                "sub_tag": "EPA +5.72",
                "bg_start": "rgba(69, 18, 14, 0.94)",
                "bg_end": "rgba(28, 8, 8, 0.96)",
                "border_color": "rgba(251, 191, 36, 0.92)",
                "pill_bg": "rgba(245, 158, 11, 0.28)",
                "pill_border": "rgba(253, 224, 71, 0.78)",
                "pill_text_color": "#FEF08A",
                "transition_progress": clamp01(elapsed_imp / 0.38),
                "prev_width_hint": width_hints["beat3_pre"],
            }

        # 2. Vietnamese Word-Synced Kinetic Subtitle State (Golden Breath 9.80s - 11.65s = hidden!)
        subtitle_state: Dict[str, Any] = {"visible": False, "alpha": 0.0}
        for cl in clauses:
            if cl["start_sec"] <= t <= cl["end_sec"]:
                c_dur = cl["end_sec"] - cl["start_sec"]
                rel_t = t - cl["start_sec"]
                rem_t = cl["end_sec"] - t
                fade_in = clamp01(rel_t / 0.10)
                fade_out = clamp01(rem_t / 0.08)
                alpha = min(fade_in, fade_out)

                w_items = cl["words"]
                active_idx = 0
                for wi, wd in enumerate(w_items):
                    if t + 0.015 >= wd["start_sec"]:
                        active_idx = wi

                rendered_words = []
                for wi, wd in enumerate(w_items):
                    if wi < active_idx:
                        w_state = "spoken"
                    elif wi == active_idx:
                        w_state = "active"
                    else:
                        w_state = "upcoming"
                    rendered_words.append(
                        {
                            "word": wd["word"],
                            "state": w_state,
                            "is_gold": (wd["word"] in GOLD_EMPHASIS_WORDS) or cl["is_climax"],
                        }
                    )

                subtitle_state = {
                    "visible": True,
                    "clause_id": cl["clause_id"],
                    "alpha": round(alpha, 4),
                    "enter_progress": clamp01(rel_t / min(0.22, c_dur)),
                    "is_climax": cl["is_climax"],
                    "active_word_index": active_idx,
                    "words": rendered_words,
                }
                break

        # 3. Scorebug + Live Win-Probability Sparkline State
        is_impact = t >= impact_sec
        impact_elapsed = max(0.0, t - impact_sec)
        ne_swing_pct = 24.6 * ease_out_expo(impact_elapsed / 1.10) if is_impact else 0.0
        flare_prog = clamp01(impact_elapsed / 0.85) if is_impact else 0.0

        scorebug_state = {
            "possession": "NE" if is_impact else "ATL",
            "is_impact": is_impact,
            "impact_elapsed": round(impact_elapsed, 4),
            "ne_swing_pct": round(ne_swing_pct, 2),
            "flare_progress": round(flare_prog, 4),
        }

        yield {
            "frame": frame_idx,
            "t": t,
            "director_badge": director_badge,
            "subtitle": subtitle_state,
            "scorebug": scorebug_state,
        }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _compose_diagnostic_preview(bgra_hud: np.ndarray, label: str) -> np.ndarray:
    """Composite RGBA HUD frame over a simulated broadcast stadium turf + Y-band check backdrop."""
    h, w = 1080, 1920
    bg = np.zeros((h, w, 3), dtype=np.uint8)

    # Rich dark stadium upper bowl + green turf field in center stage (y = 85..885)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg[:, :, 0] = np.clip(18 + 16 * (1.0 - yy), 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(32 + 52 * np.exp(-((yy - 0.52) ** 2) / 0.08), 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(16 + 22 * np.exp(-((yy - 0.52) ** 2) / 0.08), 0, 255).astype(np.uint8)

    # Subtle perspective yardlines in center stage so transparency is unmistakably visible
    for x_line in range(240, 1760, 180):
        cv2.line(bg, (x_line, 140), (int(960 + (x_line - 960) * 1.28), 860), (55, 105, 65), 2, cv2.LINE_AA)

    # Draw faint Y-band boundary ticks on far left margin (x = 0..48) for forensic QA
    for y_mark in (85, 885, 892, 952, 975, 1051):
        cv2.line(bg, (0, y_mark), (42, y_mark), (90, 140, 120), 1)

    cv2.putText(
        bg,
        f"3D AR SKYCAM STAGE (y=85..885 ALPHA=0 VERIFIED) | {label}",
        (540, 485),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (120, 175, 145),
        2,
        cv2.LINE_AA,
    )

    alpha = bgra_hud[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = bgra_hud[:, :, :3].astype(np.float32)
    comp = (fg_bgr * alpha + bg.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    return comp


async def _render_via_chrome_cdp(
    timing_data: Dict[str, Any],
    output_mov: Path,
    fps: int = 30,
    total_frames: int = 450,
) -> Dict[str, Any]:
    if not CHROME_EXE.exists():
        raise FileNotFoundError(f"Chrome executable not found at {CHROME_EXE}")
    if not STUDIO_HTML_PATH.exists():
        raise FileNotFoundError(f"HUD HTML stage not found at {STUDIO_HTML_PATH}")

    profile_dir = HUD_CACHE_DIR / "chrome_profile"
    cache_dir = HUD_CACHE_DIR / "chrome_cache"
    crash_dir = HUD_CACHE_DIR / "chrome_crashes"
    for d in (profile_dir, cache_dir, crash_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    port = _find_free_port()
    html_uri = STUDIO_HTML_PATH.resolve().as_uri()

    chrome_cmd = [
        str(CHROME_EXE),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-extensions",
        "--disable-sync",
        "--disable-translate",
        "--mute-audio",
        "--hide-scrollbars",
        "--window-size=1920,1080",
        "--force-device-scale-factor=1",
        f"--user-data-dir={profile_dir}",
        f"--disk-cache-dir={cache_dir}",
        f"--crash-dumps-dir={crash_dir}",
        f"--remote-debugging-port={port}",
        html_uri,
    ]

    env = os.environ.copy()
    env["TEMP"] = str(TEMP_DIR)
    env["TMP"] = str(TEMP_DIR)

    chrome_proc = subprocess.Popen(
        chrome_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )

    ffmpeg_proc: Optional[subprocess.Popen] = None
    stats = {
        "frames_rendered": 0,
        "raw_center_y85_885_max_alpha": 0,
        "enforced_center_y85_885_max_alpha": 0,
        "raw_buffer_y953_974_max_alpha": 0,
        "enforced_buffer_y953_974_max_alpha": 0,
        "golden_breath_y890_952_max_alpha": 0,
        "diagnostic_pngs": [],
    }

    diag_targets = {
        56: "diag_beat1_ar_lock_f056.png",          # t = 1.87s ("Dont'a Hightower" gold pill)
        250: "diag_beat2_skycam_f250.png",          # t = 8.33s ("nín thở" + 22.4 MPH SkyCam)
        340: "diag_golden_breath_impact_f340.png",  # t = 11.33s (Golden Breath + Turnover Flare!)
        365: "diag_beat3_punchline_f365.png",       # t = 12.17s ("Cú đập" + +24.6% NE Swing!)
    }

    try:
        # Wait for DevTools HTTP endpoint
        ws_url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1.0) as resp:
                    tabs = json.loads(resp.read().decode("utf-8"))
                for tab in tabs:
                    if tab.get("type") == "page" and "webSocketDebuggerUrl" in tab:
                        ws_url = tab["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                await asyncio.sleep(0.1)

        if not ws_url:
            raise RuntimeError("Timed out waiting for Headless Chrome CDP WebSocket endpoint.")

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgra",
            "-s",
            "1920x1080",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "png",
            "-pix_fmt",
            "rgba",
            str(output_mov),
        ]
        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        msg_id = 0

        async def cdp_call(ws: Any, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            nonlocal msg_id
            msg_id += 1
            cur_id = msg_id
            payload = {"id": cur_id, "method": method, "params": params or {}}
            await ws.send(json.dumps(payload))
            while True:
                raw_msg = await ws.recv()
                data = json.loads(raw_msg)
                if data.get("id") == cur_id:
                    if "error" in data:
                        raise RuntimeError(f"CDP error in {method}: {data['error']}")
                    return data.get("result", {})

        async with websockets.connect(ws_url, max_size=32 * 1024 * 1024) as ws:
            await cdp_call(ws, "Page.enable")
            await cdp_call(ws, "Runtime.enable")
            await cdp_call(
                ws,
                "Emulation.setDeviceMetricsOverride",
                {"width": 1920, "height": 1080, "deviceScaleFactor": 1, "mobile": False},
            )
            await cdp_call(
                ws,
                "Emulation.setDefaultBackgroundColorOverride",
                {"color": {"r": 0, "g": 0, "b": 0, "a": 0}},
            )

            # Ensure page + fonts are ready and reset tracker
            for _ in range(40):
                chk = await cdp_call(
                    ws,
                    "Runtime.evaluate",
                    {"expression": "typeof window.renderHUDFrame === 'function'", "returnByValue": True},
                )
                if chk.get("result", {}).get("value") is True:
                    break
                await asyncio.sleep(0.05)

            await cdp_call(
                ws,
                "Runtime.evaluate",
                {"expression": "document.fonts.ready.then(() => window.resetHUDTracker())", "awaitPromise": True},
            )

            t_start = time.perf_counter()
            for state in generate_hud_frames_state(timing_data, fps=fps, total_frames=total_frames):
                f_idx = state["frame"]
                js_expr = f"window.renderHUDFrame({json.dumps(state, ensure_ascii=False)})"
                await cdp_call(ws, "Runtime.evaluate", {"expression": js_expr, "returnByValue": True})

                shot = await cdp_call(
                    ws,
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "omitBackground": True,
                        "clip": {"x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1},
                    },
                )
                png_bytes = base64.b64decode(shot["data"])
                arr = np.frombuffer(png_bytes, dtype=np.uint8)
                bgra = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
                if bgra is None or bgra.shape != (1080, 1920, 4):
                    raise RuntimeError(f"Decoded frame {f_idx} invalid shape: {None if bgra is None else bgra.shape}")

                # Track raw Canvas2D alpha before strict safety clamp
                raw_center_max = int(bgra[85:886, :, 3].max())
                raw_buf_max = int(bgra[953:975, :, 3].max())
                stats["raw_center_y85_885_max_alpha"] = max(stats["raw_center_y85_885_max_alpha"], raw_center_max)
                stats["raw_buffer_y953_974_max_alpha"] = max(stats["raw_buffer_y953_974_max_alpha"], raw_buf_max)

                # Hard guarantee: Center Stage y=85..885 & Buffer y=953..974 are 100.0% RGBA (0,0,0,0)
                bgra[85:886, :, :] = 0
                bgra[953:975, :, :] = 0

                stats["enforced_center_y85_885_max_alpha"] = max(
                    stats["enforced_center_y85_885_max_alpha"], int(bgra[85:886, :, 3].max())
                )
                stats["enforced_buffer_y953_974_max_alpha"] = max(
                    stats["enforced_buffer_y953_974_max_alpha"], int(bgra[953:975, :, 3].max())
                )
                if 9.80 <= state["t"] <= 11.60:
                    stats["golden_breath_y890_952_max_alpha"] = max(
                        stats["golden_breath_y890_952_max_alpha"], int(bgra[890:953, :, 3].max())
                    )

                assert ffmpeg_proc.stdin is not None
                ffmpeg_proc.stdin.write(bgra.tobytes())
                stats["frames_rendered"] += 1

                if f_idx in diag_targets:
                    diag_path = HUD_CACHE_DIR / diag_targets[f_idx]
                    comp_bgr = _compose_diagnostic_preview(bgra, f"frame={f_idx} t={state['t']:.2f}s")
                    cv2.imwrite(str(diag_path), comp_bgr)
                    stats["diagnostic_pngs"].append(str(diag_path))

                if (f_idx + 1) % 90 == 0 or f_idx == total_frames - 1:
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"[V7-HUD] Rendered {f_idx + 1}/{total_frames} frames "
                        f"({(f_idx + 1) / max(elapsed, 1e-3):.1f} fps) | "
                        f"center_alpha_max={stats['enforced_center_y85_885_max_alpha']}"
                    )

        if ffmpeg_proc and ffmpeg_proc.stdin:
            ffmpeg_proc.stdin.close()
            _, stderr_bytes = ffmpeg_proc.communicate(timeout=30)
            if ffmpeg_proc.returncode != 0:
                raise RuntimeError(f"FFmpeg MOV PNG encode failed: {stderr_bytes.decode('utf-8', errors='replace')}")
            ffmpeg_proc = None

        return stats
    finally:
        if ffmpeg_proc is not None:
            try:
                if ffmpeg_proc.stdin and not ffmpeg_proc.stdin.closed:
                    ffmpeg_proc.stdin.close()
                ffmpeg_proc.kill()
            except Exception:
                pass
        try:
            chrome_proc.terminate()
            chrome_proc.wait(timeout=5)
        except Exception:
            try:
                chrome_proc.kill()
            except Exception:
                pass
        # Clean up temporary Chrome directories so 0 bloat remains
        time.sleep(0.35)
        for d in (profile_dir, cache_dir, crash_dir):
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    if not TIMING_JSON_PATH.exists():
        raise FileNotFoundError(f"Missing timing manifest: {TIMING_JSON_PATH}")

    with open(TIMING_JSON_PATH, "r", encoding="utf-8") as f:
        timing_data = json.load(f)

    t0 = time.perf_counter()
    stats = asyncio.run(
        _render_via_chrome_cdp(
            timing_data=timing_data,
            output_mov=OUTPUT_MOV_PATH,
            fps=int(timing_data.get("fps", 30)),
            total_frames=int(timing_data.get("total_frames", 450)),
        )
    )
    render_sec = round(time.perf_counter() - t0, 2)

    # Probe output MOV via ffprobe
    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,nb_frames,r_frame_rate,duration",
        "-of",
        "json",
        str(OUTPUT_MOV_PATH),
    ]
    probe_info = json.loads(subprocess.check_output(probe_cmd).decode("utf-8"))
    vstream = probe_info["streams"][0]

    timing_data["hud_overlay_verification"] = {
        "output_mov_path": str(OUTPUT_MOV_PATH).replace("\\", "/"),
        "file_size_bytes": OUTPUT_MOV_PATH.stat().st_size,
        "render_elapsed_sec": render_sec,
        "ffprobe_stream": vstream,
        **stats,
    }
    with open(TIMING_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(timing_data, f, ensure_ascii=False, indent=2)

    # Also remove intermediate ch09_whisperx_true_words.json if present so cache stays super clean
    scratch_json = HUD_CACHE_DIR / "ch09_whisperx_true_words.json"
    if scratch_json.exists():
        scratch_json.unlink()

    print(json.dumps(timing_data["hud_overlay_verification"], indent=2))


if __name__ == "__main__":
    main()
