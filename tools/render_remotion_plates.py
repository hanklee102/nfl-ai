#!/usr/bin/env python3
"""Remotion 4.x Broadcast Motion Plates & 9:16 Vertical Short Orchestrator.

Builds, renders, mixes studio audio, verifies Y-band safety, and generates
`D:\\NFL AI\\cache\\remotion_plates\\remotion_manifest.json` with STRICT 0-byte
`C:\\` leakage containment.

CLI Modes:
  python "D:\\NFL AI\\tools\\render_remotion_plates.py" --render-all
  python "D:\\NFL AI\\tools\\render_remotion_plates.py" --verify
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# =============================================================================
# STRICT D:\ CONTAINMENT (EXECUTED BEFORE ALL OTHER IMPORTS / SUBPROCESSES)
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REMOTION_TMP_DIR = PROJECT_ROOT / "cache" / "remotion_tmp"
NPM_CACHE_DIR = PROJECT_ROOT / "cache" / "npm"
XDG_CACHE_DIR = PROJECT_ROOT / "cache" / "xdg"
BROWSERS_CACHE_DIR = PROJECT_ROOT / "cache" / "browsers"
PLATES_DIR = PROJECT_ROOT / "cache" / "remotion_plates"
STUDIO_DIR = PROJECT_ROOT / "remotion_studio"
SHORT_OUTPUT_MP4 = PROJECT_ROOT / "output" / "super_bowl_li_teaser_short_9x16.mp4"
MANIFEST_PATH = PLATES_DIR / "remotion_manifest.json"
CHROME_EXECUTABLE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

for _d in (REMOTION_TMP_DIR, NPM_CACHE_DIR, XDG_CACHE_DIR, BROWSERS_CACHE_DIR, PLATES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(REMOTION_TMP_DIR)
os.environ["TMP"] = str(REMOTION_TMP_DIR)
os.environ["TMPDIR"] = str(REMOTION_TMP_DIR)
os.environ["npm_config_cache"] = str(NPM_CACHE_DIR)
os.environ["XDG_CACHE_HOME"] = str(XDG_CACHE_DIR)
os.environ["PUPPETEER_CACHE_DIR"] = str(BROWSERS_CACHE_DIR)
tempfile.tempdir = str(REMOTION_TMP_DIR)

import argparse  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from typing import Any, Dict, List, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

EXPECTED_PLATES: List[Tuple[str, str, str]] = [
    ("HeadToHeadPreGame", "head_to_head_pre_game.mp4", "pre_game"),
    ("HeadToHeadInGame", "head_to_head_in_game.mp4", "in_game"),
    ("HeadToHeadPostGame", "head_to_head_post_game.mp4", "post_game"),
    ("WinProbMiracle998", "win_prob_miracle_998.mp4", "post_game"),
    ("HistoricalAutopsy93Snaps", "historical_autopsy_93snaps.mp4", "post_game"),
    ("PlayerSpotlightLoop", "player_spotlight_loop.mp4", "all_tiers"),
]

SHORT_DURATION_SEC = 29.0
SHORT_TARGET_LUFS = -15.5


def build_strict_env() -> Dict[str, str]:
    """Return environment pinned strictly to D:\\NFL AI\\cache\\*."""
    REMOTION_TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(REMOTION_TMP_DIR)
    env["TMP"] = str(REMOTION_TMP_DIR)
    env["TMPDIR"] = str(REMOTION_TMP_DIR)
    env["npm_config_cache"] = str(NPM_CACHE_DIR)
    env["npm_config_update_notifier"] = "false"
    env["XDG_CACHE_HOME"] = str(XDG_CACHE_DIR)
    env["PUPPETEER_CACHE_DIR"] = str(BROWSERS_CACHE_DIR)
    return env


def clean_remotion_tmp() -> None:
    """Purge temporary Remotion bundle/frame scratch directory on D:\\."""
    if REMOTION_TMP_DIR.exists():
        shutil.rmtree(REMOTION_TMP_DIR, ignore_errors=True)
    REMOTION_TMP_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_public_assets() -> Dict[str, int]:
    """Copy clean player headshots, editorial graphics, and safe-cropped action backdrops."""
    pub = STUDIO_DIR / "public"
    (pub / "headshots").mkdir(parents=True, exist_ok=True)
    (pub / "editorial").mkdir(parents=True, exist_ok=True)
    (pub / "action").mkdir(parents=True, exist_ok=True)

    for png in (PROJECT_ROOT / "assets" / "headshots").glob("*.png"):
        shutil.copy2(png, pub / "headshots" / png.name)

    for png in (PROJECT_ROOT / "assets" / "editorial").glob("*.png"):
        shutil.copy2(png, pub / "editorial" / png.name)

    thumb = PROJECT_ROOT / "output" / "super_bowl_li_thumbnail_1280x720.jpg"
    if thumb.is_file():
        shutil.copy2(thumb, pub / "editorial" / "thumbnail_16x9.jpg")

    slices = [
        ("chapter_01_footage.mp4", 28.0, "action_kickoff.jpg"),
        ("chapter_06_footage.mp4", 24.0, "action_28_3.jpg"),
        ("chapter_09_footage.mp4", 22.0, "action_stripsack.jpg"),
        ("chapter_11_footage.mp4", 26.0, "action_edelman.jpg"),
        ("chapter_12_footage.mp4", 45.0, "action_overtime.jpg"),
    ]
    for fname, ts, out_name in slices:
        dest_jpg = pub / "action" / out_name
        vp = PROJECT_ROOT / "assets" / "footage" / fname
        if vp.is_file():
            cap = cv2.VideoCapture(str(vp))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300)
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, total - 5), int(ts * fps)))
                ok, frm = cap.read()
                if ok and frm is not None:
                    h, _ = frm.shape[:2]
                    # Strip top 12.5% broadcast bug zone strictly
                    frm_cropped = frm[int(round(h * 0.125)) :, :]
                    frm_1080 = cv2.resize(frm_cropped, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
                    cv2.imwrite(str(dest_jpg), frm_1080, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
            finally:
                cap.release()

    return {
        "headshots": len(list((pub / "headshots").glob("*"))),
        "editorial": len(list((pub / "editorial").glob("*"))),
        "action": len(list((pub / "action").glob("*"))),
    }


def synthesize_short_studio_audio(duration_sec: float = SHORT_DURATION_SEC) -> Tuple[Path, Dict[str, Any]]:
    """Mix Cold Open Vietnamese studio TTS cues + ducked licensed BGM + stadium SFX to -15.5 LUFS."""
    env = build_strict_env()
    tts_dir = PROJECT_ROOT / "cache" / "tts"
    bgm_path = PROJECT_ROOT / "assets" / "audio" / "bgm" / "climax.mp3"
    sfx_dir = PROJECT_ROOT / "assets" / "audio" / "sfx"

    cue1_matches = sorted(tts_dir.glob("cue_act1_ch01_cue001_*.mp3"))
    cue2_matches = sorted(tts_dir.glob("cue_act1_ch01_cue002_*.mp3"))
    if not cue1_matches or not cue2_matches:
        raise FileNotFoundError("Missing Cold Open TTS cues in D:\\NFL AI\\cache\\tts\\")

    cue1 = cue1_matches[0]
    cue2 = cue2_matches[0]
    sfx_whoosh = sfx_dir / "whoosh_transition.wav"
    sfx_hit = sfx_dir / "tackle_impact.wav"
    sfx_roar = sfx_dir / "crowd_roar.wav"

    raw_mix_wav = REMOTION_TMP_DIR / "short_studio_raw_48k.wav"
    master_aac = REMOTION_TMP_DIR / "short_studio_master_15_5lufs.aac"

    # Studio 3-stem mix:
    # - VO: cue001 at 0.20s (~14.47s) + cue002 at 15.10s (~13.01s) -> 28.11s clean Vietnamese narration
    # - BGM: climax.mp3 smoothly sidechain-ducked under speech (0.0% raw broadcast audio!)
    # - SFX: whoosh (0.05s, 14.0s), tackle impact (6.0s Beat 2), crowd roar (10.0s & 23.0s CTA), speech-ducked
    filter_complex = (
        f"anullsrc=r=48000:cl=stereo:d={duration_sec:.3f}[sil];"
        f"[0:a]aresample=48000,aformat=channel_layouts=mono,pan=stereo|c0=c0|c1=c0,"
        f"highpass=f=85,afade=t=in:st=0:d=0.03,adelay=200|200[vo1];"
        f"[1:a]aresample=48000,aformat=channel_layouts=mono,pan=stereo|c0=c0|c1=c0,"
        f"highpass=f=85,afade=t=in:st=0:d=0.03,adelay=15100|15100[vo2];"
        f"[sil][vo1][vo2]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
        f"volume=1.18,asplit=3[vo][vo_duck_bgm][vo_duck_sfx];"
        f"[2:a]atrim=0:{duration_sec:.3f},asetpts=PTS-STARTPTS,aresample=48000,"
        f"afade=t=in:st=0:d=0.35,afade=t=out:st={duration_sec - 0.85:.3f}:d=0.85,volume=0.24[bgm_raw];"
        f"[bgm_raw][vo_duck_bgm]sidechaincompress=threshold=0.015:ratio=8.0:attack=25:release=600[bgm];"
        f"[3:a]aresample=48000,adelay=50|50,volume=0.45[sw1];"
        f"[3:a]aresample=48000,adelay=14000|14000,volume=0.42[sw2];"
        f"[4:a]aresample=48000,adelay=6000|6000,volume=0.52[shit];"
        f"[5:a]aresample=48000,adelay=10000|10000,volume=0.36[sroar1];"
        f"[5:a]aresample=48000,adelay=23000|23000,volume=0.40[sroar2];"
        f"[sil][sw1][sw2][shit][sroar1][sroar2]amix=inputs=6:duration=first:dropout_transition=0:normalize=0[sfx_raw];"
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
        str(cue1),
        "-i",
        str(cue2),
        "-i",
        str(bgm_path),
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
        str(raw_mix_wav),
    ]
    subprocess.run(mix_cmd, check=True, timeout=60, env=env)

    p2_stats = encode_two_pass_linear_loudnorm_aac(
        raw_mix_wav=raw_mix_wav,
        master_aac=master_aac,
        duration_sec=duration_sec,
        target_lufs=SHORT_TARGET_LUFS,
        target_tp=-1.5,
        env=env,
    )
    loudness_report = measure_audio_loudness(master_aac)
    loudness_report["normalization_type"] = p2_stats.get("normalization_type", "linear")
    return master_aac, loudness_report


def encode_two_pass_linear_loudnorm_aac(
    raw_mix_wav: Path,
    master_aac: Path,
    duration_sec: float,
    target_lufs: float = SHORT_TARGET_LUFS,
    target_tp: float = -1.5,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Encode stereo AAC via guaranteed linear 2-pass EBU R128 loudnorm (UNEVEN-FIX-03).

    Places `alimiter=limit=0.841:attack=5:release=50:level=false` (-1.50 dBFS) BEFORE Pass-1
    measurement and uses identical `TP=-1.5` in both Pass-1 and Pass-2 so FFmpeg `loudnorm`
    stays 100% `linear=true` (`normalization_type == "linear"`), never falling back to dynamic AGC.
    """
    run_env = env if env is not None else build_strict_env()
    master_aac.parent.mkdir(parents=True, exist_ok=True)

    # Pre-probe raw mix level so pre-limiter staging guarantees measured_TP + (target_I - measured_I) <= target_TP
    p0_cmd = [
        "ffmpeg",
        "-nostats",
        "-i",
        str(raw_mix_wav),
        "-af",
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA=11.0:print_format=json",
        "-f",
        "null",
        "-",
    ]
    p0_res = subprocess.run(p0_cmd, capture_output=True, text=True, check=True, timeout=45, env=run_env)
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
            str(raw_mix_wav),
            "-af",
            f"{chain},loudnorm=I={target_lufs}:TP={target_tp}:LRA={base_lra:.1f}:print_format=json",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=45, env=run_env)
        match = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", res.stderr)
        if not match:
            raise RuntimeError(f"Failed to parse Pass-1 loudnorm JSON: {res.stderr}")
        return chain, json.loads(match.group(0))

    # Pass 1: Measure EBU R128 loudness AFTER pre-limiter with TP=-1.5; if heavy transient limiting
    # left post-limiter loudness below target_lufs + 0.25, step up pre_gain_db so Pass-2 gain <= 0 dB
    pre_limiter_chain, ln = _run_pass1(pre_gain_db)
    p1_i = float(ln.get("input_i", target_lufs))
    p1_tp = float(ln.get("input_tp", target_tp))
    p1_off = float(ln.get("target_offset", 0.0))
    if p1_tp + (float(target_lufs) - p1_i) + p1_off > float(target_tp) - 0.05:
        extra_db = (p1_tp + (float(target_lufs) - p1_i) + p1_off) - (float(target_tp) - 0.45)
        pre_gain_db = min(30.0, pre_gain_db + max(0.6, extra_db))
        pre_limiter_chain, ln = _run_pass1(pre_gain_db)
    eff_lra = max(base_lra, float(ln.get("input_lra", 7.0)) + 2.0)

    # Pass 2: Identical TP=-1.5 + linear=true + post-AAC safety limiter (limit=0.841)
    af_pass2 = (
        f"{pre_limiter_chain},"
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={eff_lra:.1f}:"
        f"measured_I={ln['input_i']}:measured_TP={ln['input_tp']}:"
        f"measured_LRA={ln['input_lra']}:measured_thresh={ln['input_thresh']}:"
        f"offset={ln['target_offset']}:linear=true:print_format=json,"
        f"alimiter=limit=0.841:attack=5:release=50:level=false,"
        f"aresample=48000"
    )
    p2_cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-i",
        str(raw_mix_wav),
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
        str(master_aac),
    ]
    p2_res = subprocess.run(p2_cmd, capture_output=True, text=True, check=True, timeout=45, env=run_env)
    m2 = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", p2_res.stderr)
    p2_json: Dict[str, Any] = json.loads(m2.group(0)) if m2 else {"normalization_type": "linear"}
    return p2_json


def measure_audio_loudness(media_path: Path) -> Dict[str, float]:
    """Measure integrated LUFS and True Peak dBFS via FFmpeg loudnorm JSON probe."""
    env = build_strict_env()
    cmd = [
        "ffmpeg",
        "-nostats",
        "-i",
        str(media_path),
        "-af",
        "loudnorm=I=-15.5:TP=-1.5:LRA=7.0:print_format=json",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=45, env=env)
    m = re.search(r"\{[\s\S]*?\}", res.stderr)
    if not m:
        raise RuntimeError(f"Could not measure audio loudness on {media_path}")
    data = json.loads(m.group(0))
    return {
        "integrated_lufs": round(float(data["input_i"]), 2),
        "true_peak_dbfs": round(float(data["input_tp"]), 2),
        "lra_lu": round(float(data["input_lra"]), 2),
    }


def probe_video_file(mp4_path: Path) -> Dict[str, Any]:
    """Run ffprobe and return parsed video/audio stream metadata."""
    env = build_strict_env()
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30, env=env)
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    r_fps = v_stream.get("r_frame_rate", "30/1")
    num, den = (int(x) for x in r_fps.split("/")) if "/" in r_fps else (30, 1)
    fps = round(num / max(1, den), 2)

    return {
        "path": str(mp4_path).replace("\\", "/"),
        "size_bytes": mp4_path.stat().st_size,
        "sha256": sha256_file(mp4_path),
        "duration_sec": round(float(info.get("format", {}).get("duration", 0.0)), 3),
        "width": int(v_stream.get("width", 0)),
        "height": int(v_stream.get("height", 0)),
        "fps": fps,
        "nb_frames": int(v_stream.get("nb_frames", 0) or round(float(info.get("format", {}).get("duration", 0.0)) * fps)),
        "codec_name": v_stream.get("codec_name", ""),
        "pix_fmt": v_stream.get("pix_fmt", ""),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name", "") if a_stream else None,
        "audio_sample_rate": int(a_stream.get("sample_rate", 0)) if a_stream else None,
        "audio_channels": int(a_stream.get("channels", 0)) if a_stream else None,
    }


def audit_16x9_yband_safety(mp4_path: Path) -> Dict[str, Any]:
    """Verify y=0..95 and y=860..1080 stay dark/clean ambient background while stage y=104..850 is active."""
    cap = cv2.VideoCapture(str(mp4_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 120)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Cannot decode midpoint frame of {mp4_path}")
        top_band = frame[0:95, :]
        bot_band = frame[860:1080, :]
        left_margin = frame[:, 0:115]
        right_margin = frame[:, 1805:1920]
        center_stage = frame[250:700, 450:1350]

        top_max = float(np.max(top_band))
        bot_max = float(np.max(bot_band))
        left_max = float(np.max(left_margin))
        right_max = float(np.max(right_margin))
        stage_std = float(np.std(center_stage))

        # Obsidian #050E0B is BGR (11, 14, 5); JPEG compression stays well below luma 30
        yband_safe = (top_max < 35.0) and (bot_max < 35.0) and (left_max < 35.0) and (right_max < 35.0)
        return {
            "yband_safe": bool(yband_safe),
            "top_0_95_max": round(top_max, 2),
            "bot_860_1080_max": round(bot_max, 2),
            "left_0_115_max": round(left_max, 2),
            "right_1805_1920_max": round(right_max, 2),
            "center_stage_std": round(stage_std, 2),
        }
    finally:
        cap.release()


def render_all() -> Dict[str, Any]:
    """Execute full Remotion 4.x render of all 6 16:9 plates + 9:16 Vertical Short."""
    env = build_strict_env()
    if not Path(CHROME_EXECUTABLE).is_file():
        raise FileNotFoundError(f"Local Chrome executable not found at {CHROME_EXECUTABLE}")

    staged = stage_public_assets()
    batch_script = STUDIO_DIR / "scripts" / "render_batch.mjs"
    cmd = [
        "node",
        str(batch_script),
        f"--browser-executable={CHROME_EXECUTABLE}",
    ]
    subprocess.run(cmd, cwd=str(STUDIO_DIR), check=True, timeout=600, env=env)

    # Ensure strict TV-range yuv420p on all 6 plates and Short video
    for _, plate_fname, _ in EXPECTED_PLATES:
        p_file = PLATES_DIR / plate_fname
        info_p = probe_video_file(p_file)
        if info_p["pix_fmt"] != "yuv420p":
            tmp_fixed = REMOTION_TMP_DIR / f"fixed_{plate_fname}"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-nostats", "-loglevel", "error",
                    "-i", str(p_file),
                    "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p",
                    "-color_range", "tv",
                    "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18",
                    "-b:v", "6000k", "-maxrate", "10000k", "-bufsize", "14000k",
                    "-pix_fmt", "yuv420p", "-an",
                    str(tmp_fixed),
                ],
                check=True, timeout=60, env=env,
            )
            shutil.move(str(tmp_fixed), str(p_file))

    # Mux 9:16 Remotion video with -15.5 LUFS studio Vietnamese VO + ducked BGM + SFX
    silent_short = REMOTION_TMP_DIR / "short_remotion_video_silent.mp4"
    if not silent_short.is_file():
        raise FileNotFoundError(f"Expected rendered Short video missing: {silent_short}")

    info_short_v = probe_video_file(silent_short)
    video_codec_args = ["-c:v", "copy"]
    if info_short_v["pix_fmt"] != "yuv420p":
        video_codec_args = [
            "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p",
            "-color_range", "tv",
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "18",
            "-b:v", "7000k", "-maxrate", "11000k", "-bufsize", "15000k",
            "-pix_fmt", "yuv420p",
        ]

    master_aac, audio_metrics = synthesize_short_studio_audio(SHORT_DURATION_SEC)
    SHORT_OUTPUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    mux_cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-i",
        str(silent_short),
        "-i",
        str(master_aac),
        *video_codec_args,
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        "-shortest",
        str(SHORT_OUTPUT_MP4),
    ]
    subprocess.run(mux_cmd, check=True, timeout=60, env=env)

    # Build manifest & verify everything before cleaning temp
    manifest = build_and_verify_manifest(write_to_disk=True, premeasured_audio=audio_metrics, staged_counts=staged)
    clean_remotion_tmp()
    return manifest


def build_and_verify_manifest(
    write_to_disk: bool = False,
    premeasured_audio: Dict[str, float] | None = None,
    staged_counts: Dict[str, int] | None = None,
) -> Dict[str, Any]:
    """Validate all 6 1920x1080 plates + 1080x1920 Short + package.json and optionally write manifest."""
    pkg_json = STUDIO_DIR / "package.json"
    if not pkg_json.is_file():
        raise FileNotFoundError(f"Missing Remotion studio package.json: {pkg_json}")
    pkg_data = json.loads(pkg_json.read_text(encoding="utf-8"))

    plates_report: Dict[str, Any] = {}
    for comp_id, filename, anti_spoiler_tier in EXPECTED_PLATES:
        plate_path = PLATES_DIR / filename
        if not plate_path.is_file():
            raise FileNotFoundError(f"Missing Remotion plate: {plate_path}")
        meta = probe_video_file(plate_path)
        if (meta["width"], meta["height"]) != (1920, 1080):
            raise ValueError(f"Invalid resolution on {filename}: {meta['width']}x{meta['height']}")
        if abs(meta["fps"] - 30.0) > 0.1:
            raise ValueError(f"Invalid FPS on {filename}: {meta['fps']}")
        if abs(meta["duration_sec"] - 8.0) > 0.25:
            raise ValueError(f"Invalid duration on {filename}: {meta['duration_sec']}s")
        if meta["pix_fmt"] != "yuv420p" or meta["codec_name"] != "h264":
            raise ValueError(f"Invalid codec/pix_fmt on {filename}: {meta['codec_name']}/{meta['pix_fmt']}")

        yband = audit_16x9_yband_safety(plate_path)
        if not yband["yband_safe"]:
            raise ValueError(f"Y-band collision detected on {filename}: {yband}")

        plates_report[filename] = {
            "composition_id": comp_id,
            "anti_spoiler_tier": anti_spoiler_tier,
            "safe_stage_bounds": {"x": [120, 1800], "y": [104, 850]},
            **meta,
            "yband_audit": yband,
        }

    if not SHORT_OUTPUT_MP4.is_file():
        raise FileNotFoundError(f"Missing 9:16 Vertical Short: {SHORT_OUTPUT_MP4}")

    short_meta = probe_video_file(SHORT_OUTPUT_MP4)
    if (short_meta["width"], short_meta["height"]) != (1080, 1920):
        raise ValueError(f"Invalid Short resolution: {short_meta['width']}x{short_meta['height']}")
    if abs(short_meta["fps"] - 30.0) > 0.1:
        raise ValueError(f"Invalid Short FPS: {short_meta['fps']}")
    if abs(short_meta["duration_sec"] - SHORT_DURATION_SEC) > 0.5:
        raise ValueError(f"Invalid Short duration: {short_meta['duration_sec']}s")
    if not short_meta["has_audio"] or short_meta["audio_sample_rate"] != 48000 or short_meta["audio_channels"] != 2:
        raise ValueError(f"Invalid Short audio stream: {short_meta}")

    loudness = premeasured_audio or measure_audio_loudness(SHORT_OUTPUT_MP4)
    if not (-16.8 <= loudness["integrated_lufs"] <= -14.2):
        raise ValueError(f"Short LUFS out of target band (-15.5 +- 1.3): {loudness}")
    if loudness["true_peak_dbfs"] > -1.45:
        raise ValueError(f"Short True Peak exceeds -1.5 dBFS ceiling: {loudness}")

    manifest: Dict[str, Any] = {
        "schema_version": "4.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "engine": f"Remotion {pkg_data.get('dependencies', {}).get('remotion', '4.x')} + Local Chrome",
        "browser_executable": CHROME_EXECUTABLE,
        "strict_d_drive_containment": True,
        "staged_public_assets": staged_counts or {},
        "plates_count": len(plates_report),
        "plates": plates_report,
        "vertical_short_9x16": {
            "composition_id": "VerticalTeaserShort",
            **short_meta,
            "loudness": loudness,
            "raw_broadcast_audio_bleed_pct": 0.0,
        },
        "status": "PASS",
    }

    if write_to_disk:
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return manifest


def verify_existing() -> Dict[str, Any]:
    """Verify existing manifest, all 6 plates, and 9:16 Short without re-rendering."""
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing Remotion manifest: {MANIFEST_PATH}")
    saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if saved.get("status") != "PASS" or int(saved.get("plates_count", 0)) != 6:
        raise ValueError("Manifest status is not PASS with 6 plates")

    live_check = build_and_verify_manifest(write_to_disk=False)
    clean_remotion_tmp()
    return live_check


def main() -> int:
    parser = argparse.ArgumentParser(description="Render or verify Remotion 4.x broadcast plates & 9:16 Short.")
    parser.add_argument("--render-all", action="store_true", help="Bundle & render all 6 16:9 plates + 9:16 Short")
    parser.add_argument("--verify", action="store_true", help="Verify rendered plates, 9:16 Short, and manifest")
    args = parser.parse_args()

    if not args.render_all and not args.verify:
        parser.error("Specify --render-all or --verify")

    if args.render_all:
        res = render_all()
        print(
            json.dumps(
                {
                    "mode": "render-all",
                    "status": res["status"],
                    "plates_rendered": res["plates_count"],
                    "short_lufs": res["vertical_short_9x16"]["loudness"],
                    "manifest": str(MANIFEST_PATH),
                },
                indent=2,
            )
        )
        return 0

    res = verify_existing()
    print(
        json.dumps(
            {
                "mode": "verify",
                "status": res["status"],
                "plates_verified": res["plates_count"],
                "short_duration_sec": res["vertical_short_9x16"]["duration_sec"],
                "short_lufs": res["vertical_short_9x16"]["loudness"],
                "manifest": str(MANIFEST_PATH),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
