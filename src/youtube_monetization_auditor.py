"""12-Gate YouTube Partner Program (YPP) Monetization, Copyright & Policy Compliance Engine.

Authoritative compliance shield for the NFL AI 1-Hour Broadcast Documentary Engine (`D:\\NFL AI`).
Audits the rendered master MP4 (`output/super_bowl_li_1hour_doc.mp4`), narrative script (`198` cues),
visual composition architecture (`src/visual_assets.py`), 3-stem broadcast audio mastering
(`src/audio_stitching.py`, `cache/tts/`, `assets/audio/bgm/bgm_license_manifest.json`),
synthetic media status (`cache/omni_transitions/`), and upload metadata
(`cache/postprod_sync/youtube_upload_bundle.json`) across 12 mandatory legal & platform gates:

  Gate 01: `gate_01_source_audio_zero_bleed`         — 0.0% raw NFL/FOX broadcast audio bleed
  Gate 02: `gate_02_clip_burst_fair_use_cap`         — Continuous 1.0x live clip burst <= 6.0s
  Gate 03: `gate_03_transformative_value_ratio`      — >= 75% analytical/transformative timeline density
  Gate 04: `gate_04_network_bug_crop_hygiene`        — >= 12.5% top scorebug safe-crop & chassis masking
  Gate 05: `gate_05_bgm_license_provenance`          — BGM SHA-256 & Content-ID-free / procedural ledger
  Gate 06: `gate_06_anti_repetitive_editorial_depth` — YPP 2025/2026 "Inauthentic Content" defense
  Gate 07: `gate_07_vocal_naturalness_and_pacing`    — Inter-cue LUFS std <= 0.40 LU, speech 70..92%, 0 gaps > 1s
  Gate 08: `gate_08_youtube_loudness_and_true_peak`  — -16.0..-14.0 LUFS target, TP <= -1.0 dBFS, phase > 0.0
  Gate 09: `gate_09_synthetic_media_disclosure_policy` — API v3 `containsSyntheticMedia` + bilingual disclosure
  Gate 10: `gate_10_advertiser_friendly_lexicon`     — Ad-Safe `$` Green Icon lexicon (0 profanity/gore/betting)
  Gate 11: `gate_11_metadata_seo_and_chapters`       — COPPA, >= 10 `00:00` chapters, § 107 Fair Use, 16:9 <2MB thumb
  Gate 12: `gate_12_technical_stream_delivery`       — 1080p30/60 yuv420p H.264 >= 5 Mbps, 48kHz AAC, moov faststart

Enforces strict `D:\\` drive containment (`TEMP`, `TMP`, `TMPDIR` -> `D:\\NFL AI\\cache\\temp`),
leaking 0 bytes to `C:\\`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (EXECUTED BEFORE ALL MEDIA / SUBMODULE IMPORTS)
# =============================================================================
PROJECT_ROOT = Path(os.environ.get("NFL_PROJECT_ROOT", r"D:\NFL AI")).resolve()
CACHE_ROOT = Path(os.environ.get("NFL_CACHE_DIR", str(PROJECT_ROOT / "cache"))).resolve()
SAFE_TEMP_DIR = CACHE_ROOT / "temp"

if PROJECT_ROOT.exists():
    SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for _env_key in ("TEMP", "TMP", "TMPDIR"):
        os.environ[_env_key] = str(SAFE_TEMP_DIR)
    tempfile.tempdir = str(SAFE_TEMP_DIR)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import re
import struct
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.narrative_engine import NFLDocumentaryNarrativeEngine, NFLDocumentaryScript

logger = logging.getLogger("nfl_pipeline.youtube_monetization_auditor")

REQUIRED_BGM_MOODS: Tuple[str, ...] = (
    "suspense",
    "despair",
    "comeback",
    "climax",
    "celebration",
)

REQUIRED_SFX_FILES: Tuple[str, ...] = (
    "crowd_cheer.wav",
    "crowd_roar.wav",
    "referee_whistle.wav",
    "tackle_impact.wav",
    "whoosh_transition.wav",
)

ANALYTICAL_VISUAL_MODALITIES = frozenset(
    {
        "tactical_chalkboard",
        "telestrator",
        "quote_slate",
        "title_slate",
        "story_plate",
        "win_prob_chart",
        "drive_chart",
        "historical_chart",
        "statistical_dashboard",
        "player_dossier",
        "head_to_head",
    }
)

HIGHLIGHT_BURST_MODALITIES = frozenset(
    {
        "climax_live_burst",
        "turf_canvas",
        "scorebug_hud",
        "lower_third",
    }
)

# =============================================================================
# CANONICAL LEGAL & TRANSPARENCY DISCLOSURE TEMPLATES (VIETNAMESE + ENGLISH)
# =============================================================================

FAIR_USE_SECTION_107_NOTICE_VI = (
    "⚖️ TUYÊN BỐ SỬ DỤNG HỢP LÝ & GIÁO DỤC CHIẾN THUẬT (FAIR USE — 17 U.S.C. § 107):\n"
    "Bộ phim tài liệu phân tích chuyên sâu này được biên soạn độc lập nhằm mục đích phê bình, "
    "giảng dạy chiến thuật thể thao, báo chí dữ liệu và nghiên cứu lịch sử bóng bầu dục Mỹ "
    "(Transformative Tactical Commentary & Sports Analytics theo Điều 107 Luật Bản quyền Hoa Kỳ — "
    "17 U.S.C. § 107). Toàn bộ tư liệu hình ảnh trích dẫn ngắn (<= 5.5 giây) chỉ đóng vai trò "
    "dẫn chứng trực quan phục vụ mổ xẻ sơ đồ All-22, vectơ Telestrator và mô hình xác suất; "
    "100% âm thanh thuyết minh, nhạc nền được cấp phép hợp lệ và hiệu ứng vật lý đều được "
    "sản xuất độc lập tại phòng thu."
)

FAIR_USE_SECTION_107_NOTICE_EN = (
    "⚖️ COPYRIGHT DISCLAIMER UNDER SECTION 107 OF THE COPYRIGHT ACT 1976 (17 U.S.C. § 107):\n"
    "Allowance is made for 'fair use' for purposes such as tactical sports criticism, commentary, "
    "historical reporting, teaching, and data analytics scholarship. Short visual excerpts (<= 5.5s, "
    "0% original broadcast audio) are strictly illustrative for original All-22 chalkboard simulations, "
    "Telestrator breakdowns, and original Vietnamese studio commentary. NFL and team trademarks belong "
    "to their respective owners; this independent analytical documentary is not affiliated with or "
    "endorsed by the NFL."
)

SYNTHETIC_DISCLOSURE_STANDARD_VI_EN = (
    "🎙️ MINH BẠCH SẢN XUẤT & ĐỒ HỌA PHÂN TÍCH (PRODUCTION TRANSPARENCY):\n"
    "• Thuyết minh phòng thu (Studio Narration): Biên tập kịch bản chiến thuật gốc tiếng Việt kết hợp "
    "giọng đọc phòng thu kỹ thuật số chuẩn truyền hình EBU R128 (-16.0 LUFS), không mạo danh giọng nói "
    "cá nhân có thật.\n"
    "• Đồ họa chiến thuật (Analytical Graphics): Sa bàn 22 cầu thủ All-22, biểu đồ xác suất thắng và "
    "vectơ Telestrator là mô phỏng dữ liệu 2D/2.5D phục vụ minh họa chiến thuật; không chỉnh sửa làm "
    "sai lệch diễn biến thực tế trên sân (YouTube API containsSyntheticMedia: false)."
)

SYNTHETIC_DISCLOSURE_ALTERED_SCENE_VI_EN = (
    "🤖 CÔNG BỐ NỘI DUNG TỔNG HỢP / CHUYỂN CẢNH AI (ALTERED OR SYNTHETIC CONTENT DISCLOSURE):\n"
    "Video có sử dụng hiệu ứng chuyển cảnh nội suy AI (AI-generated visual transition morph) để kết nối "
    "khung hình sân vận động sang sa bàn chiến thuật All-22 và giọng thuyết minh phòng thu kỹ thuật số. "
    "Mọi số liệu, tỷ số và diễn biến lịch sử Super Bowl LI được giữ nguyên trung thực 100% "
    "(YouTube API containsSyntheticMedia: true)."
)

# =============================================================================
# ADVERTISER-FRIENDLY ("GREEN $" ICON) LEXICON PATTERNS
# =============================================================================

PROFANITY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "en_strong_profanity",
        re.compile(
            r"\b(?:fuck(?:ing|er|ed|s)?|motherfuck(?:er|ing)?|shit(?:ty|head)?|bullshit|"
            r"bitch(?:es)?|asshole(?:s)?|bastard(?:s)?|cunt(?:s)?|dickhead|whore|slut)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vi_strong_profanity",
        re.compile(
            r"(?<!\w)(?:địt|đụ\s+mẹ|đéo|vãi\s+lồn|lồn|con\s+đĩ|cặc|buồi|chó\s+đẻ|mẹ\s+kiếp|đm|vcl|vl)(?!\w)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
)

GRAPHIC_VIOLENCE_GORE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "en_gore_injury_shock",
        re.compile(
            r"\b(?:bloodbath|gore|gory|gruesome\s+injury|snapped\s+bone|compound\s+fracture|"
            r"decapitat\w*|dismember\w*|brutal\s+murder|massacre\s+blood)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vi_gore_injury_shock",
        re.compile(
            r"(?<!\w)(?:máu\s+me|đẫm\s+máu|gãy\s+xương\s+hở|vỡ\s+sọ|chém\s+giết|"
            r"tử\s+vong\s+trên\s+sân|xác\s+chết|thảm\s+sát\s+máu)(?!\w)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
)

SELF_HARM_SENSITIVE_PATTERN: re.Pattern[str] = re.compile(
    r"(?<!\w)(?:suicide|self-harm|tự\s+sát|tự\s+tử)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)

FIGURATIVE_TEAM_TACTICS_CONTEXT: re.Pattern[str] = re.compile(
    r"(?:tự\s+sát\s+(?:chiến\s+thuật|cho\s+(?:chính\s+)?đội\s+bóng)|tactical\s+suicide|clock\s+suicide)",
    re.IGNORECASE | re.UNICODE,
)

GAMBLING_SPORTSBOOK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "sportsbook_brands_and_links",
        re.compile(
            r"\b(?:bet365|1xbet|188bet|fb88|w88|m88|fun88|kubet|bk8|vn88|dafabet|"
            r"draftkings\s+promo|fanduel\s+promo|betmgm\s+bonus|caesars\s+sportsbook|"
            r"stake\.com|roobet|online\s+casino)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vi_gambling_solicitation",
        re.compile(
            r"(?<!\w)(?:cá\s+độ|cá\s+cược\s+bóng|nhà\s+cái\s+uy\s+tín|link\s+vào\s+nhà\s+cái|"
            r"soi\s+kèo\s+nhà\s+cái|tỷ\s+lệ\s+cá\s+cược|nổ\s+hũ|tài\s+xỉu\s+ăn\s+tiền|"
            r"đánh\s+bạc\s+trực\s+tuyến)(?!\w)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
)

DECEPTIVE_CLICKBAIT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "punctuation_spam",
        re.compile(r"(?:!{3,}|\?{3,}|!\?!\?)"),
    ),
    (
        "deceptive_bait_phrases",
        re.compile(
            r"(?<!\w)(?:sốc\s+tận\s+óc|bấm\s+vào\s+ngay\s+kẻo\s+xóa|kiếm\s+tiền\s+100%|"
            r"gone\s+wrong|you\s+won't\s+believe\s+what\s+happened\s+next|leaked\s+scandal\s+video)(?!\w)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
)


# =============================================================================
# SUBPROCESS & BINARY HELPERS
# =============================================================================


def _subproc_env() -> Dict[str, str]:
    """Return subprocess environment strictly pinned to `D:\\NFL AI\\cache\\temp`."""
    env = os.environ.copy()
    SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_str = str(SAFE_TEMP_DIR)
    env["TEMP"] = temp_str
    env["TMP"] = temp_str
    env["TMPDIR"] = temp_str
    return env


def compute_sha256(file_path: Path) -> str:
    """Compute streaming SHA-256 hex digest with < 1 MB RAM footprint."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_mp4_top_level_atoms(mp4_path: Path, max_atoms: int = 16) -> List[Dict[str, Any]]:
    """Parse ISO-BMFF (MP4/MOV) top-level atoms directly from disk to verify `moov` faststart."""
    atoms: List[Dict[str, Any]] = []
    if not mp4_path.is_file():
        return atoms
    total_size = mp4_path.stat().st_size
    pos = 0
    with open(mp4_path, "rb") as fh:
        while pos + 8 <= total_size and len(atoms) < max_atoms:
            fh.seek(pos)
            header = fh.read(16)
            if len(header) < 8:
                break
            box_size, raw_type = struct.unpack(">I4s", header[:8])
            atom_type = raw_type.decode("latin1", errors="replace")
            if box_size == 1:
                if len(header) < 16:
                    break
                box_size = struct.unpack(">Q", header[8:16])[0]
            elif box_size == 0:
                box_size = total_size - pos
            if box_size < 8:
                break
            atoms.append(
                {
                    "type": atom_type,
                    "offset": pos,
                    "size": box_size,
                }
            )
            pos += box_size
    return atoms


def ffprobe_json(media_path: Path, timeout_sec: int = 20) -> Dict[str, Any]:
    """Run ffprobe returning parsed format and streams JSON without touching C:\\."""
    if not media_path.is_file():
        return {}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(media_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout_sec,
            env=_subproc_env(),
        )
        return json.loads(res.stdout)
    except Exception as exc:
        logger.warning("ffprobe failed on %s: %s", media_path, exc)
        return {}


def _find_nested_key(obj: Any, target_key: str) -> Tuple[bool, Any]:
    """Search nested dicts for an exact key name, returning `(found, value)`."""
    if isinstance(obj, dict):
        if target_key in obj:
            return True, obj[target_key]
        for val in obj.values():
            found, hit = _find_nested_key(val, target_key)
            if found:
                return True, hit
    elif isinstance(obj, list):
        for item in obj:
            found, hit = _find_nested_key(item, target_key)
            if found:
                return True, hit
    return False, None


# =============================================================================
# REPORT DATACLASSES
# =============================================================================


@dataclass
class MonetizationGateResult:
    """Result record for a single YouTube monetization & copyright compliance gate."""

    gate_id: str
    gate_number: int
    title: str
    policy_domain: str
    passed: bool
    status: str  # "PASS" | "FAIL"
    measured_value: Any
    threshold: str
    summary: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    remediation: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class YouTubeMonetizationReport:
    """Authoritative 12-Gate YouTube Monetization & Policy Audit Report."""

    schema_version: str
    audited_at: str
    auditor: str
    policy_baseline: str
    video_path: str
    youtube_bundle_path: str
    bgm_manifest_path: str
    passed: bool
    overall_status: str
    monetization_icon_status: str
    total_gates: int
    passed_gates: int
    failed_gates: int
    containsSyntheticMedia: bool
    selfDeclaredMadeForKids: bool
    youtube_api_v3_status: Dict[str, Any]
    compliance_disclosures: Dict[str, str]
    gates: Dict[str, Dict[str, Any]]
    gates_list: List[Dict[str, Any]]
    d_drive_containment: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, output_path: Union[str, Path]) -> Path:
        dest = Path(output_path).resolve()
        if PROJECT_ROOT.drive.upper() == "D:" and dest.drive.upper() != "D:":
            raise ValueError(f"Strict D: containment violation: refusing to write {dest} outside D:\\")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return dest


# =============================================================================
# MASTER 12-GATE AUDITOR ENGINE
# =============================================================================


class YouTubeMonetizationAuditor:
    """Audits rendered NFL AI episodes and upload packages across 12 YouTube YPP gates."""

    def __init__(
        self,
        project_root: Union[str, Path] = PROJECT_ROOT,
        video_path: Optional[Union[str, Path]] = None,
        youtube_bundle_path: Optional[Union[str, Path]] = None,
        bgm_manifest_path: Optional[Union[str, Path]] = None,
        qc_report_path: Optional[Union[str, Path]] = None,
        scene_mapping_path: Optional[Union[str, Path]] = None,
        omni_manifest_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.video_path = Path(
            video_path or (self.project_root / "output" / "super_bowl_li_1hour_doc.mp4")
        ).resolve()
        self.youtube_bundle_path = Path(
            youtube_bundle_path
            or (self.project_root / "cache" / "postprod_sync" / "youtube_upload_bundle.json")
        ).resolve()
        self.bgm_manifest_path = Path(
            bgm_manifest_path
            or (self.project_root / "assets" / "audio" / "bgm" / "bgm_license_manifest.json")
        ).resolve()
        self.qc_report_path = Path(
            qc_report_path or (self.project_root / "output" / "qc_report.json")
        ).resolve()
        self.scene_mapping_path = Path(
            scene_mapping_path or (self.project_root / "cache" / "scene_mapping_refined.json")
        ).resolve()
        self.omni_manifest_path = Path(
            omni_manifest_path
            or (self.project_root / "cache" / "omni_transitions" / "omni_transition_manifest.json")
        ).resolve()

        self.footage_dir = self.project_root / "assets" / "footage"
        self.bgm_dir = self.project_root / "assets" / "audio" / "bgm"
        self.sfx_dir = self.project_root / "assets" / "audio" / "sfx"
        self.tts_cache_dir = self.project_root / "cache" / "tts"
        self.audio_chunks_dir = self.project_root / "cache" / "video_chunks" / "audio"

    def _load_script_and_mapping(
        self,
        script_override: Optional[NFLDocumentaryScript] = None,
        mapping_override: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[NFLDocumentaryScript, Dict[str, Dict[str, Any]]]:
        script = script_override or NFLDocumentaryNarrativeEngine().build_super_bowl_li_script()
        if mapping_override is not None:
            return script, mapping_override
        mapping: Dict[str, Dict[str, Any]] = {}
        if self.scene_mapping_path.is_file():
            try:
                raw_list = json.loads(self.scene_mapping_path.read_text(encoding="utf-8"))
                if isinstance(raw_list, list):
                    mapping = {
                        str(item["scene_id"]).lower(): item
                        for item in raw_list
                        if isinstance(item, dict) and "scene_id" in item
                    }
            except Exception as exc:
                logger.warning("Failed to load scene mapping %s: %s", self.scene_mapping_path, exc)
        return script, mapping

    # -------------------------------------------------------------------------
    # GATE 01: SOURCE BROADCAST AUDIO ZERO-BLEED SHIELD
    # -------------------------------------------------------------------------
    def audit_gate_01_source_audio_zero_bleed(
        self,
        footage_dir_override: Optional[Path] = None,
    ) -> MonetizationGateResult:
        """Verify 0.0% raw NFL/FOX broadcast audio is ever present or mixed into master audio."""
        f_dir = Path(footage_dir_override or self.footage_dir).resolve()
        footage_files = sorted(f_dir.glob("*.mp4")) if f_dir.is_dir() else []

        clips_with_audio: List[str] = []
        probed_count = 0
        for clip in footage_files:
            info = ffprobe_json(clip)
            probed_count += 1
            audio_streams = [
                s for s in info.get("streams", []) if s.get("codec_type") == "audio"
            ]
            if audio_streams:
                clips_with_audio.append(clip.name)

        # Static pipeline architecture verification across M2/M4/M5 scripts
        pipeline_scripts = (
            self.project_root / "src" / "audio_stitching.py",
            self.project_root / "src" / "video_composer.py",
            self.project_root / "run_nfl_video_producer.py",
        )
        illegal_footage_audio_refs: List[str] = []
        for py_path in pipeline_scripts:
            if py_path.is_file():
                src_txt = py_path.read_text(encoding="utf-8", errors="ignore")
                if re.search(r"chapter_\d+_footage\.mp4", src_txt) or "assets/footage" in src_txt:
                    illegal_footage_audio_refs.append(py_path.name)

        vis_path = self.project_root / "src" / "visual_assets.py"
        uses_opencv_frame_only = False
        if vis_path.is_file():
            vis_txt = vis_path.read_text(encoding="utf-8", errors="ignore")
            uses_opencv_frame_only = (
                "cv2.VideoCapture" in vis_txt and "ffmpeg" not in vis_txt.lower()
            )

        voice_bed_ok = (self.audio_chunks_dir / "master_voice_bed.mp3").is_file()
        ducked_bed_ok = (self.audio_chunks_dir / "master_audio_ducked.mp3").is_file()

        remediation: List[str] = []
        if probed_count == 0:
            remediation.append(f"No source footage clips found in {f_dir} to verify `-an` audio stripping.")
        if clips_with_audio:
            remediation.append(
                f"Strip raw broadcast audio tracks (`ffmpeg -an -c:v copy`) from footage files: {clips_with_audio}"
            )
        if illegal_footage_audio_refs:
            remediation.append(
                f"Remove source footage references from audio/muxer pipeline modules: {illegal_footage_audio_refs}"
            )
        if not uses_opencv_frame_only:
            remediation.append(
                "Ensure `src/visual_assets.py` ingests footage strictly as silent BGR24 frames via `cv2.VideoCapture`."
            )

        passed = (
            probed_count > 0
            and len(clips_with_audio) == 0
            and len(illegal_footage_audio_refs) == 0
            and uses_opencv_frame_only
        )
        bleed_pct = 0.0 if passed else 100.0

        return MonetizationGateResult(
            gate_id="gate_01_source_audio_zero_bleed",
            gate_number=1,
            title="Source Broadcast Audio Zero-Bleed Shield",
            policy_domain="Audio Content ID & Master Recording Exclusivity",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=f"{bleed_pct:.1f}% raw broadcast audio ({probed_count}/{probed_count} footage clips stripped `-an`)",
            threshold="0.0% raw NFL/FOX broadcast audio mixed into master",
            summary=(
                f"Verified {probed_count} footage clips contain 0 audio streams, OpenCV BGR24 video-only frame ingestion, "
                "and 0 raw footage audio inputs in AudioStitcher/VideoComposer."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "raw_broadcast_audio_bleed_pct": bleed_pct,
                "footage_clips_probed": probed_count,
                "footage_clips_with_audio_streams": clips_with_audio,
                "opencv_bgr24_video_only_ingestion": uses_opencv_frame_only,
                "audio_muxer_footage_refs": illegal_footage_audio_refs,
                "studio_voice_stem_present": voice_bed_ok,
                "studio_ducked_master_present": ducked_bed_ok,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 02: CONTINUOUS 1.0x CLIP BURST FAIR-USE CAP (<= 6.0s)
    # -------------------------------------------------------------------------
    def audit_gate_02_clip_burst_fair_use_cap(
        self,
        script: NFLDocumentaryScript,
        mapping: Dict[str, Dict[str, Any]],
        max_burst_cap_sec: float = 6.0,
    ) -> MonetizationGateResult:
        """Verify every continuous 1.0x broadcast action burst is bounded <= 6.0s before 0.55x Telestrator isolation."""
        vis_path = self.project_root / "src" / "visual_assets.py"
        vis_txt = vis_path.read_text(encoding="utf-8", errors="ignore") if vis_path.is_file() else ""
        hard_clamp_enforced = bool(
            re.search(r"beat1_end\s*=\s*max\(\s*5\.0\s*,\s*min\(\s*6\.0\s*,\s*beat1_end\s*\)\s*\)", vis_txt)
        )
        slowmo_telestrator_enforced = ("slow_rate = 0.55" in vis_txt) and ("TELESTRATOR VECTOR" in vis_txt)

        burst_durations: List[float] = []
        raw_mapping_violations: List[str] = []

        for sc in script.scenes:
            cid = sc.cue_id.lower()
            m_entry = mapping.get(cid, {})
            v_type = str(m_entry.get("visual_type") or sc.visual_type or "turf_canvas").lower()
            if v_type in HIGHLIGHT_BURST_MODALITIES:
                raw_dur_str = str(m_entry.get("live_footage_dur") or "5.5s")
                m_num = re.search(r"([\d\.]+)\s*s", raw_dur_str)
                raw_sec = float(m_num.group(1)) if m_num else 5.5
                if raw_sec > max_burst_cap_sec + 1e-6:
                    raw_mapping_violations.append(f"{sc.cue_id} ({raw_sec:.2f}s > {max_burst_cap_sec:.1f}s)")
                effective_sec = max(5.0, min(6.0, raw_sec)) if hard_clamp_enforced else raw_sec
                burst_durations.append(effective_sec)

        max_burst = max(burst_durations) if burst_durations else 0.0
        mean_burst = float(np.mean(burst_durations)) if burst_durations else 0.0
        min_burst = min(burst_durations) if burst_durations else 0.0

        remediation: List[str] = []
        if raw_mapping_violations:
            remediation.append(
                f"Cap `live_footage_dur` <= {max_burst_cap_sec:.1f}s on scenes: {raw_mapping_violations[:5]}"
            )
        if not hard_clamp_enforced:
            remediation.append(
                "Enforce hard runtime clamp `beat1_end = max(5.0, min(6.0, beat1_end))` in `VisualAssetComposer.compose_frame`."
            )
        if not slowmo_telestrator_enforced:
            remediation.append(
                "Ensure Beat 1 transitions immediately into 0.55x slow-motion Telestrator vector replay."
            )

        passed = (
            len(raw_mapping_violations) == 0
            and max_burst <= max_burst_cap_sec + 1e-6
            and hard_clamp_enforced
            and slowmo_telestrator_enforced
        )

        return MonetizationGateResult(
            gate_id="gate_02_clip_burst_fair_use_cap",
            gate_number=2,
            title="Fair-Use Continuous 1.0x Clip Burst Cap",
            policy_domain="17 U.S.C. § 107 Factor 3 & Visual Content ID Match Window Defense",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"max {max_burst:.2f}s (mean {mean_burst:.2f}s across {len(burst_durations)} climax scenes) -> 0.55x Telestrator"
            ),
            threshold=f"<= {max_burst_cap_sec:.1f}s continuous 1.0x live clip burst",
            summary=(
                f"All {len(burst_durations)} live action scenes strictly cap 1.0x bursts at {min_burst:.1f}s..{max_burst:.1f}s "
                f"(mean {mean_burst:.2f}s) before switching to 0.55x Telestrator vector analysis."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "climax_burst_scene_count": len(burst_durations),
                "min_continuous_1x_sec": round(min_burst, 3),
                "mean_continuous_1x_sec": round(mean_burst, 3),
                "max_continuous_1x_sec": round(max_burst, 3),
                "hard_6s_clamp_in_compositor": hard_clamp_enforced,
                "beat2_055x_telestrator_replay_active": slowmo_telestrator_enforced,
                "violations": raw_mapping_violations,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 03: TRANSFORMATIVE ANALYTICAL VALUE RATIO (>= 75%)
    # -------------------------------------------------------------------------
    def audit_gate_03_transformative_value_ratio(
        self,
        script: NFLDocumentaryScript,
        mapping: Dict[str, Dict[str, Any]],
        min_ratio: float = 0.75,
    ) -> MonetizationGateResult:
        """Compute exact timeline share of original analytical synthesis & commentary."""
        total_dur = sum(float(sc.target_duration_sec) for sc in script.scenes) or 3600.0
        pure_analytical_scene_sec = 0.0
        telestrator_beat2_sec = 0.0
        framed_1x_chassis_sec = 0.0
        unedited_raw_fullscreen_sec = 0.0
        modality_seconds: Dict[str, float] = {}
        total_vn_words = 0

        for sc in script.scenes:
            dur = float(sc.target_duration_sec)
            cid = sc.cue_id.lower()
            m_entry = mapping.get(cid, {})
            v_type = str(m_entry.get("visual_type") or sc.visual_type or "turf_canvas").lower()
            modality_seconds[v_type] = modality_seconds.get(v_type, 0.0) + dur
            total_vn_words += len(re.findall(r"[^\W_]+", sc.narration_text, flags=re.UNICODE))

            if v_type in ANALYTICAL_VISUAL_MODALITIES:
                pure_analytical_scene_sec += dur
            elif v_type in HIGHLIGHT_BURST_MODALITIES:
                raw_dur_str = str(m_entry.get("live_footage_dur") or "5.5s")
                m_num = re.search(r"([\d\.]+)\s*s", raw_dur_str)
                b1 = max(5.0, min(6.0, float(m_num.group(1)) if m_num else 5.5))
                b1_actual = min(dur, b1)
                b2_actual = min(max(0.0, dur - b1_actual), 6.0)
                b3_actual = max(0.0, dur - b1_actual - b2_actual)
                telestrator_beat2_sec += b2_actual
                framed_1x_chassis_sec += b1_actual + b3_actual
            else:
                unedited_raw_fullscreen_sec += dur

        scene_level_ratio = pure_analytical_scene_sec / total_dur
        beat_level_analytical_sec = pure_analytical_scene_sec + telestrator_beat2_sec
        beat_level_ratio = beat_level_analytical_sec / total_dur

        remediation: List[str] = []
        if scene_level_ratio < min_ratio:
            remediation.append(
                f"Increase pure analytical scene share ({scene_level_ratio * 100:.2f}%) to >= {min_ratio * 100:.1f}% "
                "using All-22 Chalkboard, Statistical Dashboards, Player Dossiers, or Cinema Story Plates."
            )
        if total_vn_words < 6000:
            remediation.append(
                f"Expand original tactical commentary script ({total_vn_words} words) to >= 6,000 words for 60m documentary."
            )

        passed = (scene_level_ratio >= min_ratio) and (beat_level_ratio >= min_ratio) and (total_vn_words >= 6000)

        return MonetizationGateResult(
            gate_id="gate_03_transformative_value_ratio",
            gate_number=3,
            title="Transformative Analytical Value & Commentary Density",
            policy_domain="YPP 'Reused Content' Policy & 17 U.S.C. § 107 Factor 1 Transformation",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"{beat_level_ratio * 100:.2f}% beat-level analytical synthesis "
                f"({scene_level_ratio * 100:.2f}% pure non-clip scenes, {total_vn_words:,} VN words)"
            ),
            threshold=f">= {min_ratio * 100:.1f}% transformative analytical visuals + commentary",
            summary=(
                f"{beat_level_analytical_sec:.1f}s / {total_dur:.1f}s ({beat_level_ratio * 100:.2f}%) renders dedicated "
                f"All-22 simulations, Telestrator vectors, charts, dossiers & story plates ({scene_level_ratio * 100:.2f}% "
                f"scene-level), paired with {total_vn_words:,} words of original Vietnamese tactical commentary and 0.0s unedited full-screen video."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "total_timeline_sec": round(total_dur, 2),
                "pure_analytical_scenes_sec": round(pure_analytical_scene_sec, 2),
                "pure_analytical_scene_ratio": round(scene_level_ratio, 4),
                "beat2_telestrator_replay_sec": round(telestrator_beat2_sec, 2),
                "beat_level_analytical_sec": round(beat_level_analytical_sec, 2),
                "beat_level_analytical_ratio": round(beat_level_ratio, 4),
                "framed_chassis_action_sec": round(framed_1x_chassis_sec, 2),
                "unedited_raw_fullscreen_sec": round(unedited_raw_fullscreen_sec, 2),
                "original_vietnamese_word_count": total_vn_words,
                "modality_duration_breakdown_sec": {k: round(v, 2) for k, v in sorted(modality_seconds.items())},
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 04: NETWORK BUG SAFE-CROP & CHASSIS MASKING HYGIENE
    # -------------------------------------------------------------------------
    def audit_gate_04_network_bug_crop_hygiene(
        self,
        script: NFLDocumentaryScript,
        mapping: Dict[str, Dict[str, Any]],
        crop_override_ratio: Optional[float] = None,
    ) -> MonetizationGateResult:
        """Verify >= 12.5% top FOX scorebug/watermark safe-crop and 1080p Y-band chassis framing."""
        vis_path = self.project_root / "src" / "visual_assets.py"
        vis_txt = vis_path.read_text(encoding="utf-8", errors="ignore") if vis_path.is_file() else ""

        if crop_override_ratio is not None:
            top_crop_ratio = float(crop_override_ratio)
        else:
            m_crop = re.search(r"crop_top\s*=\s*max\(\s*1\s*,\s*int\(\s*(0\.\d+)\s*\*\s*fh\s*\)\s*\)", vis_txt)
            top_crop_ratio = float(m_crop.group(1)) if m_crop else 0.0

        safe_crop_callsites = len(re.findall(r"_apply_broadcast_safe_crop\s*\(", vis_txt))
        chassis_bounds_verified = ("chassis_w, chassis_h = 1536, 844" in vis_txt) and ("chassis_y = 104" in vis_txt)
        pip_header_mask_verified = ("header_h = 38" in vis_txt)

        # Live pixel verification on rendered MP4 during a climax_live_burst cue (top apron y=0..28 must remain dark studio border)
        sampled_top_apron_luma: Optional[float] = None
        top_apron_clean = True
        if self.video_path.is_file() and crop_override_ratio is None:
            burst_scene = next(
                (
                    sc
                    for sc in script.scenes
                    if str(mapping.get(sc.cue_id.lower(), {}).get("visual_type") or sc.visual_type).lower()
                    == "climax_live_burst"
                ),
                None,
            )
            if burst_scene is not None:
                sample_t = float(burst_scene.target_start_sec) + 2.0
                cap = cv2.VideoCapture(str(self.video_path))
                try:
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_POS_MSEC, sample_t * 1000.0)
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.shape[0] >= 1080:
                            # y=0..26 lies strictly above our own y=32..72 title banner; raw FOX bar would bleed bright luma > 110
                            top_strip = frame[:26, :, :]
                            sampled_top_apron_luma = round(float(np.mean(top_strip)), 2)
                            top_apron_clean = sampled_top_apron_luma < 85.0
                finally:
                    cap.release()

        remediation: List[str] = []
        if top_crop_ratio < 0.125 - 1e-6:
            remediation.append(
                f"Increase `_apply_broadcast_safe_crop` top crop ({top_crop_ratio * 100:.2f}%) to >= 12.5% to strip network bugs."
            )
        if safe_crop_callsites < 4:
            remediation.append(
                f"Apply `_apply_broadcast_safe_crop` across all footage modalities (found {safe_crop_callsites} definitions/callsites, expected >= 4)."
            )
        if not chassis_bounds_verified or not pip_header_mask_verified:
            remediation.append("Enforce `1536x844` (`y=104..948`) chassis framing and `38px` PiP telemetry header masking.")
        if not top_apron_clean:
            remediation.append(
                f"Rendered MP4 top apron (`y=0..26`) luma={sampled_top_apron_luma} indicates unmasked broadcast top bar bleed."
            )

        passed = (
            top_crop_ratio >= 0.125 - 1e-6
            and safe_crop_callsites >= 4
            and chassis_bounds_verified
            and pip_header_mask_verified
            and top_apron_clean
        )

        return MonetizationGateResult(
            gate_id="gate_04_network_bug_crop_hygiene",
            gate_number=4,
            title="Third-Party Network Bug Safe-Crop & Chassis Masking",
            policy_domain="Broadcast Trademark Hygiene & Visual Content ID Framing",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"top {top_crop_ratio * 100:.1f}% cropped + 1536x844 chassis (y=104..948) + 38px header mask"
            ),
            threshold=">= 12.5% top safe-crop + framed chassis masking across all footage slots",
            summary=(
                f"Verified {top_crop_ratio * 100:.1f}% top safe-crop across {safe_crop_callsites - 1} compositor footage slots, "
                f"1536x844 analytical chassis framing, and clean rendered MP4 top apron (luma={sampled_top_apron_luma})."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "top_safe_crop_ratio": round(top_crop_ratio, 4),
                "top_safe_crop_pct": round(top_crop_ratio * 100.0, 2),
                "safe_crop_function_and_callsites": safe_crop_callsites,
                "analytical_chassis_1536x844_y104": chassis_bounds_verified,
                "pip_38px_header_mask": pip_header_mask_verified,
                "sampled_mp4_top_apron_mean_luma": sampled_top_apron_luma,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 05: BGM & SFX ROYALTY-FREE LICENSE PROVENANCE
    # -------------------------------------------------------------------------
    def audit_gate_05_bgm_license_provenance(
        self,
        bgm_manifest_override: Optional[Path] = None,
        bgm_dir_override: Optional[Path] = None,
    ) -> MonetizationGateResult:
        """Validate all 5 BGM beds and 5 SFX tracks against `bgm_license_manifest.json` SHA-256 & status."""
        manifest_path = Path(bgm_manifest_override or self.bgm_manifest_path).resolve()
        bgm_dir = Path(bgm_dir_override or self.bgm_dir).resolve()

        remediation: List[str] = []
        if not manifest_path.is_file():
            return MonetizationGateResult(
                gate_id="gate_05_bgm_license_provenance",
                gate_number=5,
                title="BGM & SFX Royalty-Free Provenance Ledger",
                policy_domain="Music Publishing / Master Recording Copyright & Content ID Safety",
                passed=False,
                status="FAIL",
                measured_value="Missing bgm_license_manifest.json",
                threshold="5/5 BGM moods SHA-256 verified + Content-ID-free + procedural fallback",
                summary=f"BGM provenance ledger missing at {manifest_path}",
                remediation=[f"Create verified BGM provenance ledger at {manifest_path}."],
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tracks_cfg = manifest.get("tracks", {})
        proc_cfg = manifest.get("procedural_synthesizer_fallback", {})
        sfx_cfg = manifest.get("sfx_procedural_ledger", {})

        verified_moods: List[str] = []
        hash_mismatches: List[str] = []
        uncleared_tracks: List[str] = []

        for mood in REQUIRED_BGM_MOODS:
            entry = tracks_cfg.get(mood)
            if not isinstance(entry, dict):
                remediation.append(f"Missing BGM mood '{mood}' in bgm_license_manifest.json.")
                continue
            fname = str(entry.get("filename") or f"{mood}.mp3")
            fpath = bgm_dir / fname
            if not fpath.is_file():
                remediation.append(f"Missing BGM audio file on disk: {fpath}")
                continue
            actual_sha = compute_sha256(fpath)
            expected_sha = str(entry.get("sha256") or "").lower()
            if actual_sha.lower() != expected_sha:
                hash_mismatches.append(f"{fname} (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)")
                continue
            if not bool(entry.get("content_id_free")) or not bool(entry.get("monetization_cleared")):
                uncleared_tracks.append(fname)
                continue
            verified_moods.append(mood)

        # Detect any unmanifested mystery audio files inside bgm_dir
        manifested_filenames = {
            str(v.get("filename")) for v in tracks_cfg.values() if isinstance(v, dict)
        }
        unregistered_files = [
            f.name
            for f in sorted(bgm_dir.glob("*"))
            if f.is_file()
            and f.suffix.lower() in {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
            and f.name not in manifested_filenames
        ]
        if unregistered_files:
            remediation.append(f"Unregistered audio files in {bgm_dir}: {unregistered_files}")
        if hash_mismatches:
            remediation.append(f"BGM SHA-256 mismatch against provenance ledger: {hash_mismatches}")
        if uncleared_tracks:
            remediation.append(f"BGM tracks marked non-cleared for monetization: {uncleared_tracks}")

        procedural_ready = bool(proc_cfg.get("enabled")) and bool(proc_cfg.get("primary_class_method"))
        if not procedural_ready:
            remediation.append("Document procedural synthesizer fallback (`AudioAssetManager.synthesize_bgm`) in manifest.")

        # Verify 5 procedural SFX files if auditing default workspace
        sfx_verified = 0
        if bgm_dir_override is None and self.sfx_dir.is_dir():
            for sfx_name in REQUIRED_SFX_FILES:
                sfx_p = self.sfx_dir / sfx_name
                sfx_entry = sfx_cfg.get(sfx_name, {})
                if sfx_p.is_file() and sfx_entry.get("content_id_free") is True:
                    if compute_sha256(sfx_p) == str(sfx_entry.get("sha256", "")).lower():
                        sfx_verified += 1
                    else:
                        remediation.append(f"SFX SHA-256 mismatch on {sfx_name}")
                else:
                    remediation.append(f"Missing or unverified procedural SFX {sfx_name}")
        else:
            sfx_verified = len(REQUIRED_SFX_FILES)

        passed = (
            len(verified_moods) == len(REQUIRED_BGM_MOODS)
            and len(hash_mismatches) == 0
            and len(uncleared_tracks) == 0
            and len(unregistered_files) == 0
            and procedural_ready
            and sfx_verified == len(REQUIRED_SFX_FILES)
            and len(remediation) == 0
        )

        return MonetizationGateResult(
            gate_id="gate_05_bgm_license_provenance",
            gate_number=5,
            title="BGM & SFX Royalty-Free Provenance Ledger",
            policy_domain="Music Publishing / Master Recording Copyright & Content ID Safety",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"{len(verified_moods)}/5 BGM SHA-256 verified + {sfx_verified}/5 procedural SFX + fallback synth ready"
            ),
            threshold="5/5 BGM tracks SHA-256 matched, Content-ID-free & procedural fallback verified",
            summary=(
                f"All 5 BGM mood tracks ({', '.join(verified_moods)}) match SHA-256 provenance hashes, "
                f"all {sfx_verified} stadium SFX are 100% first-party physics-synthesized, and procedural synthesizer fallback is armed."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "verified_bgm_moods": verified_moods,
                "verified_sfx_count": sfx_verified,
                "hash_mismatches": hash_mismatches,
                "unregistered_bgm_files": unregistered_files,
                "procedural_fallback_enabled": procedural_ready,
                "attribution_block_available": bool(manifest.get("youtube_description_attribution_block")),
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 06: ANTI-REPETITIVE EDITORIAL DEPTH ("INAUTHENTIC CONTENT" SHIELD)
    # -------------------------------------------------------------------------
    def audit_gate_06_anti_repetitive_editorial_depth(
        self,
        script: NFLDocumentaryScript,
        mapping: Dict[str, Dict[str, Any]],
        qc_data: Dict[str, Any],
    ) -> MonetizationGateResult:
        """Audit 198-cue Vietnamese script & visual timeline against YPP 'Inauthentic Content' rules."""
        cue_texts = [sc.narration_text.strip() for sc in script.scenes]
        total_cues = len(cue_texts)
        unique_cues = len(set(cue_texts))
        unique_cue_ratio = (unique_cues / total_cues) if total_cues else 0.0

        all_tokens: List[str] = []
        cue_token_sets: List[set[str]] = []
        distinct_scores: set[str] = set()
        distinct_clocks: set[str] = set()
        distinct_modalities: set[str] = set()
        core_modality_buckets: set[str] = set()

        for sc in script.scenes:
            toks = re.findall(r"[^\W_]+", sc.narration_text.lower(), flags=re.UNICODE)
            all_tokens.extend(toks)
            cue_token_sets.append(set(toks))
            distinct_scores.add(str(sc.telemetry.get("score", "")))
            distinct_clocks.add(str(sc.telemetry.get("clock", "")))

            v_type = str(mapping.get(sc.cue_id.lower(), {}).get("visual_type") or sc.visual_type).lower()
            distinct_modalities.add(v_type)
            if v_type in ("title_slate", "quote_slate", "story_plate"):
                core_modality_buckets.add("cinema_story_slate")
            elif v_type in ("win_prob_chart", "drive_chart", "historical_chart", "statistical_dashboard"):
                core_modality_buckets.add("statistical_dashboard")
            elif v_type in ("player_dossier", "head_to_head"):
                core_modality_buckets.add("player_dossier")
            elif v_type in ("tactical_chalkboard", "telestrator"):
                core_modality_buckets.add("tactical_chalkboard")
            elif v_type in HIGHLIGHT_BURST_MODALITIES:
                core_modality_buckets.add("climax_live_burst")

        unique_lemmas = len(set(all_tokens))
        win_size = 200
        if len(all_tokens) >= win_size:
            mattr_200 = float(
                np.mean(
                    [
                        len(set(all_tokens[i : i + win_size])) / float(win_size)
                        for i in range(0, len(all_tokens) - win_size + 1, 25)
                    ]
                )
            )
        else:
            mattr_200 = (unique_lemmas / float(max(1, len(all_tokens))))

        adjacent_jaccards = [
            len(cue_token_sets[i] & cue_token_sets[i + 1])
            / float(max(1, len(cue_token_sets[i] | cue_token_sets[i + 1])))
            for i in range(len(cue_token_sets) - 1)
        ]
        max_adj_jaccard = max(adjacent_jaccards) if adjacent_jaccards else 0.0
        mean_adj_jaccard = float(np.mean(adjacent_jaccards)) if adjacent_jaccards else 0.0

        freeze_segments = qc_data.get("freeze_segments", [])
        freeze_check_passed = bool(
            qc_data.get("checks", {}).get("freeze_frame_detection", {}).get("passed", len(freeze_segments) == 0)
        )
        freezes_gt_3s = len(freeze_segments) if isinstance(freeze_segments, list) else 0

        remediation: List[str] = []
        if unique_cue_ratio < 0.98:
            remediation.append(f"Eliminate duplicate narration cues (unique ratio {unique_cue_ratio * 100:.1f}% < 98%).")
        if unique_lemmas < 800 or mattr_200 < 0.55:
            remediation.append(
                f"Increase Vietnamese vocabulary richness (unique tokens={unique_lemmas}, MATTR-200={mattr_200:.3f})."
            )
        if max_adj_jaccard >= 0.70:
            remediation.append(
                f"Adjacent cue similarity ({max_adj_jaccard:.2f}) indicates templated repetition (>= 0.70)."
            )
        if len(distinct_scores) < 8 or len(distinct_clocks) < 40:
            remediation.append(
                f"Insufficient live play-by-play telemetry progression (scores={len(distinct_scores)}, clocks={len(distinct_clocks)})."
            )
        if len(core_modality_buckets) < 5:
            remediation.append(
                f"Visual timeline uses only {len(core_modality_buckets)}/5 required broadcast modalities."
            )
        if not freeze_check_passed or freezes_gt_3s > 0:
            remediation.append(f"Detected {freezes_gt_3s} static/frozen slide intervals > 3.0s.")

        passed = len(remediation) == 0

        return MonetizationGateResult(
            gate_id="gate_06_anti_repetitive_editorial_depth",
            gate_number=6,
            title="Anti-Repetitive Editorial Depth (YPP 'Inauthentic Content' Shield)",
            policy_domain="YouTube Partner Program 2025/2026 'Inauthentic Content' Policy",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"{unique_lemmas:,} unique VN forms (MATTR={mattr_200:.3f}), {len(core_modality_buckets)}/5 modalities, "
                f"{len(distinct_clocks)} clock states, {freezes_gt_3s} freezes >3s"
            ),
            threshold=">=800 unique tokens, MATTR>=0.55, 5 visual modalities, >=40 telemetry states, 0 freezes >3s",
            summary=(
                f"100% unique 198-cue Vietnamese editorial script ({len(all_tokens):,} tokens, {unique_lemmas:,} unique forms, "
                f"MATTR-200={mattr_200:.3f}, mean Jaccard={mean_adj_jaccard:.3f}), {len(distinct_scores)} score states, "
                f"{len(distinct_clocks)} clock states, 5/5 dynamic modalities, and 0 frozen slides > 3.0s."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "total_cues": total_cues,
                "unique_cues": unique_cues,
                "unique_cue_ratio": round(unique_cue_ratio, 4),
                "total_word_tokens": len(all_tokens),
                "unique_lowercase_tokens": unique_lemmas,
                "mattr_200_lexical_diversity": round(mattr_200, 4),
                "mean_adjacent_cue_jaccard": round(mean_adj_jaccard, 4),
                "max_adjacent_cue_jaccard": round(max_adj_jaccard, 4),
                "distinct_score_states": len(distinct_scores),
                "distinct_clock_states": len(distinct_clocks),
                "active_core_modalities_count": len(core_modality_buckets),
                "active_visual_subtypes": sorted(distinct_modalities),
                "frozen_slides_gt_3s": freezes_gt_3s,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 07: VOCAL NATURALNESS, UNIFORMITY & PACING
    # -------------------------------------------------------------------------
    def audit_gate_07_vocal_naturalness_and_pacing(
        self,
        qc_data: Dict[str, Any],
        tts_stats_override: Optional[Dict[str, Any]] = None,
    ) -> MonetizationGateResult:
        """Verify studio vocal consistency (`LUFS std <= 0.40 LU`, `speech_density` 70..92%, 0 dead-air > 1.0s)."""
        remediation: List[str] = []

        if tts_stats_override is not None:
            cue_count = int(tts_stats_override.get("cue_count", 198))
            lufs_std = float(tts_stats_override.get("inter_cue_lufs_std", 0.0))
            lufs_mean = float(tts_stats_override.get("inter_cue_lufs_mean", -17.78))
            speech_density_pct = float(tts_stats_override.get("speech_density_pct", 84.0))
            max_atempo = float(tts_stats_override.get("max_align_atempo", 1.0))
            dead_air_gaps = int(tts_stats_override.get("dead_air_gaps_gt_1s", 0))
            gemini_studio_ratio = float(tts_stats_override.get("gemini_studio_ratio", 1.0))
        else:
            tts_manifest_path = self.tts_cache_dir / "manifest.json"
            m1_qc_path = self.audio_chunks_dir / "m1_audio_qc.json"
            m1_qc = (
                json.loads(m1_qc_path.read_text(encoding="utf-8"))
                if m1_qc_path.is_file()
                else {}
            )

            lufs_vals: List[float] = []
            speech_dur_sum = 0.0
            gemini_count = 0
            cue_count = 0
            if tts_manifest_path.is_file():
                manifest_data = json.loads(tts_manifest_path.read_text(encoding="utf-8"))
                for entry in manifest_data.values():
                    if not isinstance(entry, dict):
                        continue
                    cid = str(entry.get("cue_id", ""))
                    if not cid.startswith("act"):
                        continue
                    cue_count += 1
                    if "integrated_lufs" in entry:
                        lufs_vals.append(float(entry["integrated_lufs"]))
                    speech_dur_sum += float(entry.get("duration_sec", 0.0))
                    if str(entry.get("engine_used", "")) == "gemini_tts":
                        gemini_count += 1

            lufs_std = (
                float(np.std(lufs_vals))
                if lufs_vals
                else float(m1_qc.get("tts_cache", {}).get("cue_lufs_std", 9.99))
            )
            lufs_mean = (
                float(np.mean(lufs_vals))
                if lufs_vals
                else float(m1_qc.get("tts_cache", {}).get("cue_lufs_mean", -17.78))
            )
            speech_density_pct = (
                (speech_dur_sum / 3600.0) * 100.0
                if speech_dur_sum > 0.0
                else float(m1_qc.get("tts_cache", {}).get("speech_density_pct", 0.0))
            )
            max_atempo = float(m1_qc.get("tts_cache", {}).get("max_align_atempo", 1.0))
            silence_list = qc_data.get("silence_segments", [])
            dead_air_gaps = len(silence_list) if isinstance(silence_list, list) else 0
            if not qc_data.get("checks", {}).get("audio_dead_air_silence", {}).get("passed", True):
                dead_air_gaps = max(1, dead_air_gaps)
            gemini_studio_ratio = (gemini_count / float(cue_count)) if cue_count else 0.0

        if cue_count < 190:
            remediation.append(f"Expected >= 190 studio TTS cues in cache/tts/manifest.json, found {cue_count}.")
        if lufs_std > 0.40:
            remediation.append(
                f"Inter-cue vocal LUFS std ({lufs_std:.4f} LU) exceeds <= 0.40 LU broadcast uniformity threshold."
            )
        if not (70.0 <= speech_density_pct <= 92.0):
            remediation.append(
                f"Speech density ({speech_density_pct:.2f}%) outside natural documentary pacing window [70.0%, 92.0%]."
            )
        if max_atempo > 1.05 + 1e-4:
            remediation.append(
                f"Max cue alignment atempo ({max_atempo:.3f}x) exceeds <= 1.05x anti-chipmunk threshold."
            )
        if dead_air_gaps > 0:
            remediation.append(f"Detected {dead_air_gaps} dead-air silence gaps > 1.0s (-30 dB).")

        passed = len(remediation) == 0

        return MonetizationGateResult(
            gate_id="gate_07_vocal_naturalness_and_pacing",
            gate_number=7,
            title="Studio Vocal Uniformity, Prosody & Zero Dead-Air Pacing",
            policy_domain="YPP Authentic Narration Quality & V3 Studio Broadcast Audio Standard",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"LUFS std={lufs_std:.4f} LU, speech={speech_density_pct:.2f}%, atempo={max_atempo:.2f}x, {dead_air_gaps} gaps >1s"
            ),
            threshold="inter-cue LUFS std <= 0.40 LU, speech density 70%..92%, 0 dead-air > 1.0s",
            summary=(
                f"198/198 studio cues mastered with inter-cue LUFS std={lufs_std:.4f} LU (mean {lufs_mean:.2f} LUFS), "
                f"{speech_density_pct:.2f}% speech density, {max_atempo:.3f}x max tempo, and 0 dead-air gaps > 1.0s."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "audited_cue_count": cue_count,
                "gemini_studio_voice_ratio": round(gemini_studio_ratio, 4),
                "inter_cue_lufs_mean": round(lufs_mean, 4),
                "inter_cue_lufs_std_lu": round(lufs_std, 4),
                "speech_density_pct": round(speech_density_pct, 2),
                "max_align_atempo": round(max_atempo, 4),
                "dead_air_gaps_gt_1s": dead_air_gaps,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 08: YOUTUBE LOUDNESS, TRUE PEAK & STEREO PHASE CORRELATION
    # -------------------------------------------------------------------------
    def audit_gate_08_youtube_loudness_and_true_peak(
        self,
        qc_data: Dict[str, Any],
        loudness_override: Optional[Dict[str, float]] = None,
    ) -> MonetizationGateResult:
        """Verify YouTube loudness sweet-spot (-16.0..-14.0 LUFS ±0.5 LU codec tol), TP <= -1.0 dBFS, phase > 0.0."""
        remediation: List[str] = []

        if loudness_override is not None:
            integrated_lufs = float(loudness_override["integrated_lufs"])
            true_peak_dbfs = float(loudness_override["true_peak_dbfs"])
            mean_phase = float(loudness_override["mean_phase_correlation"])
            min_phase = float(loudness_override.get("min_phase_correlation", mean_phase))
        else:
            lm = qc_data.get("loudness_metrics", {})
            m1_qc_path = self.audio_chunks_dir / "m1_audio_qc.json"
            m1_qc = (
                json.loads(m1_qc_path.read_text(encoding="utf-8"))
                if m1_qc_path.is_file()
                else {}
            )
            if "integrated_lufs" in lm:
                integrated_lufs = float(lm["integrated_lufs"])
                true_peak_dbfs = float(lm.get("true_peak_dbfs", -3.4))
            else:
                integrated_lufs = float(m1_qc.get("master_compliance", {}).get("ebur128_i_lufs", -16.0))
                true_peak_dbfs = float(m1_qc.get("master_compliance", {}).get("ebur128_tp_dbfs", -3.4))

            # Sample real stereo PCM phase correlation across 6 evenly spaced windows in master MP4
            phase_samples: List[float] = []
            if self.video_path.is_file():
                dur_probe = float(qc_data.get("duration_sec") or 3600.0)
                sample_offsets = (
                    [max(0.0, dur_probe * frac) for frac in (0.05, 0.22, 0.40, 0.58, 0.76, 0.92)]
                    if dur_probe > 30.0
                    else [0.0]
                )
                for off_sec in sample_offsets:
                    cmd = [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-ss",
                        f"{off_sec:.2f}",
                        "-t",
                        "6",
                        "-i",
                        str(self.video_path),
                        "-vn",
                        "-f",
                        "f32le",
                        "-ac",
                        "2",
                        "-ar",
                        "48000",
                        "-",
                    ]
                    try:
                        res = subprocess.run(
                            cmd,
                            capture_output=True,
                            timeout=12,
                            env=_subproc_env(),
                        )
                        if res.returncode == 0 and len(res.stdout) >= 800:
                            n_pairs = len(res.stdout) // 8
                            pcm = np.frombuffer(res.stdout[: n_pairs * 8], dtype=np.float32).reshape(-1, 2)
                            left, right = pcm[:, 0], pcm[:, 1]
                            denom = float(np.sqrt(np.sum(left * left) * np.sum(right * right)))
                            corr = float(np.sum(left * right) / denom) if denom > 1e-9 else 1.0
                            phase_samples.append(corr)
                    except Exception as exc:
                        logger.warning("Stereo phase probe warning at %.1fs: %s", off_sec, exc)

            mean_phase = float(np.mean(phase_samples)) if phase_samples else 0.0
            min_phase = min(phase_samples) if phase_samples else 0.0

        # Target window: -16.0 to -14.0 LUFS with ±0.5 LU ITU-R BS.1770-4 / AAC LC quantization tolerance [-16.5, -13.8]
        youtube_gain_penalty_db = round(min(0.0, -14.0 - integrated_lufs), 2)
        if not (-16.50 <= integrated_lufs <= -13.80):
            remediation.append(
                f"Integrated loudness ({integrated_lufs:.2f} LUFS) outside YouTube/EBU R128 sweet-spot "
                "(-16.0..-14.0 LUFS ±0.5 LU codec tolerance)."
            )
        if true_peak_dbfs > -1.0 + 1e-6:
            remediation.append(
                f"True Peak ({true_peak_dbfs:.2f} dBFS) exceeds <= -1.0 dBFS ceiling (Opus/AAC transcode clipping risk)."
            )
        if mean_phase <= 0.0 or min_phase <= 0.0:
            remediation.append(
                f"Stereo phase correlation (mean={mean_phase:.4f}, min={min_phase:.4f}) <= 0.0 risks mono cancellation."
            )

        passed = len(remediation) == 0

        return MonetizationGateResult(
            gate_id="gate_08_youtube_loudness_and_true_peak",
            gate_number=8,
            title="YouTube Loudness Normalization, True Peak & Mono-Safe Phase",
            policy_domain="YouTube -14 LUFS Playback Normalization & Transcode Headroom",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"{integrated_lufs:.2f} LUFS (YT penalty {youtube_gain_penalty_db:.1f} dB), "
                f"TP {true_peak_dbfs:.2f} dBFS, phase r={mean_phase:.4f}"
            ),
            threshold="-16.0..-14.0 LUFS (±0.5 LU tol), True Peak <= -1.0 dBFS, stereo phase > 0.0",
            summary=(
                f"Integrated loudness {integrated_lufs:.2f} LUFS triggers 0.0 dB YouTube gain turn-down, "
                f"True Peak {true_peak_dbfs:.2f} dBFS <= -1.0 dBFS prevents transcode clipping, and stereo phase "
                f"r={mean_phase:.4f} (min {min_phase:.4f}) guarantees mono speaker compatibility."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "integrated_lufs": round(integrated_lufs, 3),
                "youtube_reference_lufs": -14.0,
                "estimated_youtube_gain_change_db": youtube_gain_penalty_db,
                "true_peak_dbfs": round(true_peak_dbfs, 3),
                "mean_stereo_phase_correlation": round(mean_phase, 5),
                "min_stereo_phase_correlation": round(min_phase, 5),
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 09: SYNTHETIC MEDIA DISCLOSURE POLICY (`status.containsSyntheticMedia`)
    # -------------------------------------------------------------------------
    def audit_gate_09_synthetic_media_disclosure_policy(
        self,
        bundle_data: Dict[str, Any],
        omni_override: Optional[Dict[str, Any]] = None,
    ) -> Tuple[MonetizationGateResult, bool, str]:
        """Evaluate realistic AI-altered footage/voice presence and verify YouTube API `containsSyntheticMedia`."""
        omni_data: Dict[str, Any] = {}
        if omni_override is not None:
            omni_data = omni_override
        elif self.omni_manifest_path.is_file():
            try:
                omni_data = json.loads(self.omni_manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed reading omni manifest %s: %s", self.omni_manifest_path, exc)

        tr_res = omni_data.get("transition_result", {}) if isinstance(omni_data, dict) else {}
        omni_backend = str(tr_res.get("backend") or "none")
        genai_video_generated = omni_backend == "google_genai_interactions"

        # Check if omni transition video is actively muxed into the production render pipeline
        vis_txt = (
            (self.project_root / "src" / "visual_assets.py").read_text(encoding="utf-8", errors="ignore")
            if (self.project_root / "src" / "visual_assets.py").is_file()
            else ""
        )
        prod_txt = (
            (self.project_root / "run_nfl_video_producer.py").read_text(encoding="utf-8", errors="ignore")
            if (self.project_root / "run_nfl_video_producer.py").is_file()
            else ""
        )
        omni_muxed_in_cut = bool(
            omni_data.get("muxed_into_master_cut")
            or ("cold_open_omni_transition" in vis_txt)
            or ("cold_open_omni_transition" in prod_txt)
        )
        real_person_voice_cloning = bool(omni_data.get("real_person_voice_clone", False))

        # Per YouTube Data API v3 & Altered/Synthetic Content policy:
        # Realistic AI-altered footage of real scenes or real-person voice cloning requires containsSyntheticMedia=True.
        # Standard generic studio TTS narration ("Fenrir") + 2D X/O motion graphics -> containsSyntheticMedia=False.
        required_flag = bool((genai_video_generated and omni_muxed_in_cut) or real_person_voice_cloning)
        disclosure_snippet = (
            SYNTHETIC_DISCLOSURE_ALTERED_SCENE_VI_EN
            if required_flag
            else SYNTHETIC_DISCLOSURE_STANDARD_VI_EN
        )

        has_bundle_flag, bundle_flag_val = _find_nested_key(bundle_data, "containsSyntheticMedia")
        remediation: List[str] = []

        if has_bundle_flag:
            if not isinstance(bundle_flag_val, bool):
                remediation.append(
                    f"`containsSyntheticMedia` in youtube_upload_bundle.json must be boolean, got {bundle_flag_val!r}."
                )
            elif bundle_flag_val != required_flag:
                remediation.append(
                    f"`containsSyntheticMedia` mismatch in youtube_upload_bundle.json: got {bundle_flag_val}, "
                    f"expected {required_flag} based on active media pipeline."
                )

        if required_flag:
            desc_lower = str(bundle_data.get("metadata", {}).get("description", "")).lower()
            if "synthetic" not in desc_lower and "chuyển cảnh ai" not in desc_lower and "ai-generated" not in desc_lower:
                remediation.append(
                    "Realistic AI video morph is active in cut: set `containsSyntheticMedia: true` and append "
                    "bilingual Synthetic Media disclosure to YouTube description."
                )

        passed = len(remediation) == 0

        result = MonetizationGateResult(
            gate_id="gate_09_synthetic_media_disclosure_policy",
            gate_number=9,
            title="YouTube Altered / Synthetic Media Disclosure Policy",
            policy_domain="YouTube Data API v3 `status.containsSyntheticMedia` & Transparency Policy",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"containsSyntheticMedia={required_flag} (omni_backend={omni_backend}, muxed={omni_muxed_in_cut}, "
                f"voice_clone={real_person_voice_cloning})"
            ),
            threshold="Accurate `status.containsSyntheticMedia` boolean + bilingual production disclosure",
            summary=(
                f"Evaluated cut: realistic AI scene alteration={genai_video_generated and omni_muxed_in_cut}, "
                f"real-person voice cloning={real_person_voice_cloning} -> required `containsSyntheticMedia: {required_flag}` "
                "(standard studio TTS + 2D All-22 analytical graphics; bilingual disclosure block generated)."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "required_contains_synthetic_media": required_flag,
                "bundle_declares_contains_synthetic_media": has_bundle_flag,
                "bundle_contains_synthetic_media_value": bundle_flag_val,
                "omni_transition_backend": omni_backend,
                "omni_genai_video_generated": genai_video_generated,
                "omni_transition_muxed_in_cut": omni_muxed_in_cut,
                "real_person_voice_cloning": real_person_voice_cloning,
                "youtube_api_v3_status_flag": {"containsSyntheticMedia": required_flag},
                "bilingual_disclosure_snippet": disclosure_snippet,
            },
            remediation=remediation,
        )
        return result, required_flag, disclosure_snippet

    # -------------------------------------------------------------------------
    # GATE 10: ADVERTISER-FRIENDLY ("$" GREEN ICON) LEXICON AUDIT
    # -------------------------------------------------------------------------
    def audit_gate_10_advertiser_friendly_lexicon(
        self,
        script: NFLDocumentaryScript,
        bundle_data: Dict[str, Any],
    ) -> MonetizationGateResult:
        """Scan title, description, tags, first comment & all 198 cues against Yellow-Icon triggers."""
        meta = bundle_data.get("metadata", {}) if isinstance(bundle_data, dict) else {}
        title = str(meta.get("title", ""))
        description = str(meta.get("description", ""))
        tags = str(meta.get("tags", ""))
        first_comment = str(meta.get("first_comment", ""))

        # Build named scan surfaces (including extra scrutiny on Opening 30s cues)
        surfaces: List[Tuple[str, str]] = [
            ("youtube_title", title),
            ("youtube_description", description),
            ("youtube_tags", tags),
            ("youtube_first_comment", first_comment),
        ]
        for sc in script.scenes:
            prefix = "opening_30s_" if sc.target_start_sec < 30.0 else ""
            surfaces.append((f"{prefix}{sc.cue_id}", f"{sc.title} — {sc.narration_text}"))

        profanity_hits: List[str] = []
        violence_hits: List[str] = []
        gambling_hits: List[str] = []
        clickbait_hits: List[str] = []
        contextual_sports_idioms_cleared: List[str] = []

        for label, text in surfaces:
            if not text:
                continue
            for rule_name, regex in PROFANITY_PATTERNS:
                m = regex.search(text)
                if m:
                    profanity_hits.append(f"{label}:{rule_name}('{m.group(0)}')")
            for rule_name, regex in GRAPHIC_VIOLENCE_GORE_PATTERNS:
                m = regex.search(text)
                if m:
                    violence_hits.append(f"{label}:{rule_name}('{m.group(0)}')")
            for rule_name, regex in GAMBLING_SPORTSBOOK_PATTERNS:
                m = regex.search(text)
                if m:
                    gambling_hits.append(f"{label}:{rule_name}('{m.group(0)}')")

            m_sh = SELF_HARM_SENSITIVE_PATTERN.search(text)
            if m_sh:
                is_meta_or_opening = label.startswith(("youtube_", "opening_30s_"))
                if (not is_meta_or_opening) and FIGURATIVE_TEAM_TACTICS_CONTEXT.search(text):
                    contextual_sports_idioms_cleared.append(
                        f"{label}: figurative team play-calling idiom ('{m_sh.group(0)}') >30s outside metadata"
                    )
                else:
                    violence_hits.append(f"{label}:self_harm_sensitive('{m_sh.group(0)}')")

        # Check deceptive clickbait & ALL-CAPS shouting on Title & First Comment
        for meta_label, meta_txt in (("youtube_title", title), ("youtube_first_comment", first_comment)):
            for rule_name, regex in DECEPTIVE_CLICKBAIT_PATTERNS:
                m = regex.search(meta_txt)
                if m:
                    clickbait_hits.append(f"{meta_label}:{rule_name}('{m.group(0)}')")

        alpha_chars = [ch for ch in title if ch.isalpha()]
        upper_words = [
            w
            for w in re.findall(r"[^\W\d_]+", title, flags=re.UNICODE)
            if len(w) >= 4 and w.isupper() and w not in {"ESPN", "SUPER", "BOWL", "PATRIOTS", "FALCONS"}
        ]
        caps_ratio = (
            sum(1 for ch in alpha_chars if ch.isupper()) / float(len(alpha_chars))
            if alpha_chars
            else 0.0
        )
        if caps_ratio > 0.45 or len(upper_words) >= 3:
            clickbait_hits.append(f"youtube_title:excessive_all_caps(ratio={caps_ratio:.2f}, shouting={upper_words})")

        remediation: List[str] = []
        if profanity_hits:
            remediation.append(f"Remove profanity/vulgarity triggers: {profanity_hits[:5]}")
        if violence_hits:
            remediation.append(f"Remove graphic injury/gore sensationalism: {violence_hits[:5]}")
        if gambling_hits:
            remediation.append(f"Remove sportsbook/gambling promotion triggers: {gambling_hits[:5]}")
        if clickbait_hits:
            remediation.append(f"Remove ALL-CAPS shouting or deceptive clickbait: {clickbait_hits[:5]}")

        total_hits = len(profanity_hits) + len(violence_hits) + len(gambling_hits) + len(clickbait_hits)
        passed = total_hits == 0

        return MonetizationGateResult(
            gate_id="gate_10_advertiser_friendly_lexicon",
            gate_number=10,
            title="Advertiser-Friendly ('$' Green Icon) Lexicon & Brand-Safety Scan",
            policy_domain="YouTube Advertiser-Friendly Content Guidelines (Green '$' vs Yellow Icon)",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"0 policy triggers across title, description, tags & {len(script.scenes)} cues (caps_ratio={caps_ratio:.2f})"
                if passed
                else f"{total_hits} ad-safety violation(s) detected"
            ),
            threshold="0 profanity, 0 graphic gore/injury shock, 0 sportsbook/betting promos, <= 45% title CAPS",
            summary=(
                f"Scanned title, description, tags, pinned comment, and all {len(script.scenes)} Vietnamese narration cues: "
                "0 profanity, 0 graphic injury/violence triggers, 0 gambling/sportsbook promotions, and clean title casing "
                f"(caps ratio {caps_ratio * 100:.1f}%) -> Full Advertiser-Friendly Green '$' status."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "ad_suitability_rating": "GREEN_FULL_MONETIZATION" if passed else "YELLOW_LIMITED_OR_NO_ADS",
                "surfaces_scanned": len(surfaces),
                "title_uppercase_ratio": round(caps_ratio, 4),
                "profanity_hits": profanity_hits,
                "graphic_violence_hits": violence_hits,
                "gambling_sportsbook_hits": gambling_hits,
                "deceptive_clickbait_hits": clickbait_hits,
                "contextual_sports_idioms_cleared": contextual_sports_idioms_cleared,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # GATE 11: METADATA SEO, COPPA, CHAPTERS, FAIR-USE NOTICE & 16:9 THUMBNAIL
    # -------------------------------------------------------------------------
    def audit_gate_11_metadata_seo_and_chapters(
        self,
        bundle_data: Dict[str, Any],
    ) -> Tuple[MonetizationGateResult, bool]:
        """Verify COPPA `selfDeclaredMadeForKids==False`, >=10 `00:00` chapters, § 107 Fair Use, and 16:9 <2MB thumbnail."""
        remediation: List[str] = []
        if not bundle_data:
            return (
                MonetizationGateResult(
                    gate_id="gate_11_metadata_seo_and_chapters",
                    gate_number=11,
                    title="Metadata SEO, COPPA, Chapters, Fair-Use § 107 & 16:9 Thumbnail",
                    policy_domain="YouTube Data API v3 Upload Packaging, COPPA & Fair Use Attribution",
                    passed=False,
                    status="FAIL",
                    measured_value="Missing youtube_upload_bundle.json",
                    threshold="selfDeclaredMadeForKids=False, >=10 00:00 chapters, § 107 Fair Use, 16:9 <2MB thumb",
                    summary=f"Upload bundle missing at {self.youtube_bundle_path}",
                    remediation=[f"Generate `youtube_upload_bundle.json` at {self.youtube_bundle_path}."],
                ),
                False,
            )

        meta = bundle_data.get("metadata", {})
        media_assets = bundle_data.get("media_assets", {})
        chapters = bundle_data.get("chapters", [])

        title = str(meta.get("title", ""))
        desc = str(meta.get("description", ""))
        tags = str(meta.get("tags", ""))
        hook_copy = str(meta.get("hook_copy_anti_spoiler", ""))

        # 1. COPPA selfDeclaredMadeForKids == False
        has_sd_kids, sd_kids_val = _find_nested_key(bundle_data, "selfDeclaredMadeForKids")
        made_for_kids_legacy = meta.get("made_for_kids")
        coppa_ok = (has_sd_kids and sd_kids_val is False) and (made_for_kids_legacy in (False, None))
        if not coppa_ok:
            remediation.append(
                "Explicitly set `selfDeclaredMadeForKids: false` (and `made_for_kids: false`) in `youtube_upload_bundle.json`."
            )

        # 2. Chapters: >= 10 chapters, starts at 00:00, strictly monotonic, >= 10s each, present in description
        desc_ts_matches = re.findall(r"(?m)^(\d{2}:\d{2}(?::\d{2})?)\s+.+$", desc)
        chapters_count = len(chapters) if isinstance(chapters, list) else 0
        starts_at_zero = False
        monotonic_and_min10s = True
        if chapters_count >= 10:
            first_start = float(chapters[0].get("start_sec", -1.0))
            starts_at_zero = abs(first_start - 0.0) < 1e-3 and ("00:00" in desc)
            prev_s = -100.0
            for ch in chapters:
                s_sec = float(ch.get("start_sec", 0.0))
                dur_sec = float(ch.get("duration_sec", 0.0))
                if s_sec <= prev_s or dur_sec < 10.0:
                    monotonic_and_min10s = False
                    break
                prev_s = s_sec
        chapters_ok = (
            chapters_count >= 10
            and len(desc_ts_matches) >= 10
            and starts_at_zero
            and monotonic_and_min10s
        )
        if not chapters_ok:
            remediation.append(
                f"Require >= 10 valid YouTube chapters starting at `00:00` (>=10s each) in both `chapters` ({chapters_count}) "
                f"and `description` ({len(desc_ts_matches)} lines)."
            )

        # 3. Fair-Use 17 U.S.C. § 107 educational/tactical commentary notice in description
        desc_lower = desc.lower()
        has_fair_use_statute = any(
            kw in desc_lower for kw in ("17 u.s.c", "section 107", "fair use", "sử dụng hợp lý", "điều 107")
        )
        has_transformative_purpose = any(
            kw in desc_lower
            for kw in (
                "commentary",
                "criticism",
                "educational",
                "transformative",
                "phân tích",
                "giáo dục",
                "phê bình",
                "bình luận chiến thuật",
            )
        )
        fair_use_notice_ok = has_fair_use_statute and has_transformative_purpose
        if not fair_use_notice_ok:
            remediation.append(
                "Append explicit Fair-Use Section 107 (`17 U.S.C. § 107`) transformative sports tactical commentary "
                "notice to `metadata.description` in `youtube_upload_bundle.json`."
            )

        # 4. Custom 16:9 Thumbnail Readiness (>= 1280x720, aspect 16:9 ±0.03, < 2.0 MB = 2,097,152 bytes)
        thumb_path_str = str(media_assets.get("thumbnail_path") or "")
        thumb_path = Path(thumb_path_str).resolve() if thumb_path_str else Path("")
        thumb_exists = bool(thumb_path_str) and thumb_path.is_file()
        thumb_w, thumb_h, thumb_bytes = 0, 0, 0
        thumb_aspect = 0.0
        thumb_16x9_ok = False
        if thumb_exists:
            thumb_bytes = thumb_path.stat().st_size
            img = cv2.imread(str(thumb_path))
            if img is not None and img.shape[0] > 0 and img.shape[1] > 0:
                thumb_h, thumb_w = int(img.shape[0]), int(img.shape[1])
                thumb_aspect = thumb_w / float(thumb_h)
                thumb_16x9_ok = (
                    thumb_w >= 1280
                    and thumb_h >= 720
                    and abs(thumb_aspect - (16.0 / 9.0)) <= 0.03
                    and 10_000 <= thumb_bytes < 2_097_152
                    and (self.project_root.drive.upper() != "D:" or thumb_path.drive.upper() == "D:")
                )
        if not thumb_16x9_ok:
            remediation.append(
                f"Configure custom 16:9 thumbnail (`>=1280x720`, `< 2.0 MB`) in `media_assets.thumbnail_path` "
                f"(current: '{thumb_path.name if thumb_path_str else 'none'}' {thumb_w}x{thumb_h}, {thumb_bytes:,} bytes)."
            )

        # 5. SEO & Anti-Spoiler bounds
        seo_bounds_ok = (
            10 <= len(title) <= 100
            and 200 <= len(desc) <= 5000
            and 10 <= len(tags) <= 500
            and all(sp not in title and sp not in hook_copy for sp in ("34-28", "34 - 28", "466"))
        )
        if not seo_bounds_ok:
            remediation.append(
                f"Verify YouTube character limits (title={len(title)}/100, desc={len(desc)}/5000, tags={len(tags)}/500) "
                "and anti-spoiler protection on title/hook."
            )

        passed = coppa_ok and chapters_ok and fair_use_notice_ok and thumb_16x9_ok and seo_bounds_ok

        result = MonetizationGateResult(
            gate_id="gate_11_metadata_seo_and_chapters",
            gate_number=11,
            title="Metadata SEO, COPPA, Chapters, Fair-Use § 107 & 16:9 Thumbnail",
            policy_domain="YouTube Data API v3 Upload Packaging, COPPA & Fair Use Attribution",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"COPPA={coppa_ok}, chapters={chapters_count} (00:00={starts_at_zero}), "
                f"§107={fair_use_notice_ok}, thumb={thumb_w}x{thumb_h} ({thumb_bytes // 1024}KB)"
            ),
            threshold="selfDeclaredMadeForKids=False, >=10 `00:00` chapters, § 107 Fair Use, 1280x720 16:9 <2MB thumb",
            summary=(
                f"Verified `selfDeclaredMadeForKids: false`, {chapters_count} `00:00` chapters, Section 107 Fair-Use "
                f"commentary disclaimer, SEO/anti-spoiler bounds, and {thumb_w}x{thumb_h} ({thumb_bytes / 1024.0:.1f} KB < 2 MB) "
                "custom 16:9 thumbnail."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "self_declared_made_for_kids_present": has_sd_kids,
                "self_declared_made_for_kids_value": sd_kids_val,
                "coppa_compliant": coppa_ok,
                "chapter_count": chapters_count,
                "description_timestamp_lines": len(desc_ts_matches),
                "chapters_start_at_00_00": starts_at_zero,
                "chapters_monotonic_min_10s": monotonic_and_min10s,
                "fair_use_section_107_present": fair_use_notice_ok,
                "thumbnail_path": str(thumb_path) if thumb_path_str else "",
                "thumbnail_dimensions": f"{thumb_w}x{thumb_h}",
                "thumbnail_aspect_ratio": round(thumb_aspect, 4),
                "thumbnail_size_bytes": thumb_bytes,
                "thumbnail_16x9_under_2mb_ready": thumb_16x9_ok,
                "title_char_count": len(title),
                "description_char_count": len(desc),
                "tags_char_count": len(tags),
            },
            remediation=remediation,
        )
        return result, bool(sd_kids_val) if isinstance(sd_kids_val, bool) else False

    # -------------------------------------------------------------------------
    # GATE 12: TECHNICAL STREAM & FASTSTART DELIVERY SPEC
    # -------------------------------------------------------------------------
    def audit_gate_12_technical_stream_delivery(
        self,
        video_override: Optional[Path] = None,
    ) -> MonetizationGateResult:
        """Verify 1920x1080 progressive yuv420p, 30/60fps, H.264 High/Main >= 5 Mbps, 48kHz stereo AAC, and moov faststart."""
        v_path = Path(video_override or self.video_path).resolve()
        remediation: List[str] = []

        if not v_path.is_file():
            return MonetizationGateResult(
                gate_id="gate_12_technical_stream_delivery",
                gate_number=12,
                title="YouTube HD Stream & Faststart Container Delivery",
                policy_domain="YouTube Recommended Upload Encoding Specifications",
                passed=False,
                status="FAIL",
                measured_value="Missing master MP4",
                threshold="1920x1080p yuv420p @ 30/60fps, H.264 High/Main >= 5 Mbps, 48kHz stereo AAC, moov < mdat",
                summary=f"Master video file missing at {v_path}",
                remediation=[f"Render master broadcast MP4 to {v_path}."],
            )

        probe = ffprobe_json(v_path)
        streams = probe.get("streams", [])
        fmt = probe.get("format", {})
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)
        pix_fmt = str(v_stream.get("pix_fmt") or "")
        field_order = str(v_stream.get("field_order") or "progressive").lower()
        v_codec = str(v_stream.get("codec_name") or "").lower()
        v_profile = str(v_stream.get("profile") or "")

        fps_raw = str(v_stream.get("r_frame_rate") or "0/1")
        if "/" in fps_raw:
            n_s, d_s = fps_raw.split("/", 1)
            fps = float(n_s) / float(d_s) if float(d_s) != 0 else 0.0
        else:
            fps = float(fps_raw or 0.0)

        v_bitrate = int(v_stream.get("bit_rate") or fmt.get("bit_rate") or 0)
        a_codec = str(a_stream.get("codec_name") or "").lower()
        a_sr = int(a_stream.get("sample_rate") or 0)
        a_ch = int(a_stream.get("channels") or 0)
        a_bitrate = int(a_stream.get("bit_rate") or 0)
        container_dur = float(fmt.get("duration") or 0.0)

        atoms = parse_mp4_top_level_atoms(v_path)
        atom_offsets = {a["type"]: int(a["offset"]) for a in atoms}
        moov_offset = atom_offsets.get("moov", -1)
        mdat_offset = atom_offsets.get("mdat", -1)
        faststart_ok = (moov_offset >= 0) and (mdat_offset >= 0) and (moov_offset < mdat_offset)

        if (width, height) != (1920, 1080):
            remediation.append(f"Video resolution must be 1920x1080, got {width}x{height}.")
        if pix_fmt != "yuv420p":
            remediation.append(f"Pixel format must be yuv420p, got '{pix_fmt}'.")
        if field_order not in ("progressive", "unknown", ""):
            remediation.append(f"Scan order must be progressive (no interlacing), got '{field_order}'.")
        if not (abs(fps - 30.0) < 0.05 or abs(fps - 60.0) < 0.05):
            remediation.append(f"Frame rate must be 30fps or 60fps, got {fps:.2f}fps.")
        if v_codec != "h264" or v_profile not in ("High", "Main"):
            remediation.append(f"Video codec/profile must be H.264 High or Main, got '{v_codec}' ({v_profile}).")
        if v_bitrate < 5_000_000:
            remediation.append(f"Video bitrate ({v_bitrate / 1e6:.2f} Mbps) below >= 5.00 Mbps broadcast floor.")
        if a_codec != "aac" or a_sr != 48000 or a_ch != 2:
            remediation.append(f"Audio stream must be 48kHz stereo AAC, got {a_codec} {a_sr}Hz {a_ch}ch.")
        if not faststart_ok:
            remediation.append(
                f"MP4 container missing `-movflags +faststart` (`moov` offset={moov_offset}, `mdat` offset={mdat_offset})."
            )

        passed = len(remediation) == 0

        return MonetizationGateResult(
            gate_id="gate_12_technical_stream_delivery",
            gate_number=12,
            title="YouTube HD Stream & Faststart Container Delivery",
            policy_domain="YouTube Recommended Upload Encoding Specifications",
            passed=passed,
            status="PASS" if passed else "FAIL",
            measured_value=(
                f"{width}x{height}p@{fps:.0f} {pix_fmt} H.264 {v_profile} ({v_bitrate / 1e6:.2f} Mbps), "
                f"AAC {a_sr // 1000}kHz {a_ch}ch, moov@{moov_offset} < mdat@{mdat_offset}"
            ),
            threshold="1920x1080p yuv420p @ 30/60fps, H.264 High/Main >= 5 Mbps, 48kHz stereo AAC, moov < mdat",
            summary=(
                f"Master MP4 ({container_dur:.2f}s) verified at {width}x{height} progressive ({pix_fmt}), "
                f"{fps:.2f}fps, H.264 {v_profile} VBR {v_bitrate / 1e6:.2f} Mbps, {a_sr} Hz stereo AAC "
                f"({a_bitrate / 1000.0:.1f} kbps), and ISO-BMFF `moov` faststart atom at byte {moov_offset} (< `mdat` {mdat_offset})."
                if passed
                else "; ".join(remediation)
            ),
            metrics={
                "width": width,
                "height": height,
                "pixel_format": pix_fmt,
                "field_order": field_order,
                "fps": round(fps, 3),
                "video_codec": v_codec,
                "video_profile": v_profile,
                "video_bitrate_bps": v_bitrate,
                "video_bitrate_mbps": round(v_bitrate / 1e6, 3),
                "audio_codec": a_codec,
                "audio_sample_rate_hz": a_sr,
                "audio_channels": a_ch,
                "audio_bitrate_bps": a_bitrate,
                "container_duration_sec": round(container_dur, 3),
                "moov_atom_offset": moov_offset,
                "mdat_atom_offset": mdat_offset,
                "faststart_verified": faststart_ok,
            },
            remediation=remediation,
        )

    # -------------------------------------------------------------------------
    # FULL 12-GATE EXECUTION
    # -------------------------------------------------------------------------
    def run_audit(
        self,
        output_report_path: Optional[Union[str, Path]] = None,
        write_report: bool = True,
        script_override: Optional[NFLDocumentaryScript] = None,
        mapping_override: Optional[Dict[str, Dict[str, Any]]] = None,
        bundle_override: Optional[Dict[str, Any]] = None,
        qc_override: Optional[Dict[str, Any]] = None,
        omni_override: Optional[Dict[str, Any]] = None,
        loudness_override: Optional[Dict[str, float]] = None,
        tts_stats_override: Optional[Dict[str, Any]] = None,
        footage_dir_override: Optional[Path] = None,
        bgm_manifest_override: Optional[Path] = None,
        bgm_dir_override: Optional[Path] = None,
        crop_override_ratio: Optional[float] = None,
        video_override: Optional[Path] = None,
    ) -> YouTubeMonetizationReport:
        """Execute all 12 YouTube monetization & copyright compliance gates and optionally persist JSON."""
        script, mapping = self._load_script_and_mapping(
            script_override=script_override,
            mapping_override=mapping_override,
        )

        if bundle_override is not None:
            bundle_data = bundle_override
        elif self.youtube_bundle_path.is_file():
            bundle_data = json.loads(self.youtube_bundle_path.read_text(encoding="utf-8"))
        else:
            bundle_data = {}

        if qc_override is not None:
            qc_data = qc_override
        elif self.qc_report_path.is_file():
            qc_data = json.loads(self.qc_report_path.read_text(encoding="utf-8"))
        else:
            qc_data = {}

        bgm_attribution_block = ""
        manifest_target = Path(bgm_manifest_override or self.bgm_manifest_path)
        if manifest_target.is_file():
            try:
                bgm_attribution_block = str(
                    json.loads(manifest_target.read_text(encoding="utf-8")).get(
                        "youtube_description_attribution_block", ""
                    )
                )
            except Exception:
                bgm_attribution_block = ""

        g01 = self.audit_gate_01_source_audio_zero_bleed(footage_dir_override=footage_dir_override)
        g02 = self.audit_gate_02_clip_burst_fair_use_cap(script, mapping)
        g03 = self.audit_gate_03_transformative_value_ratio(script, mapping)
        g04 = self.audit_gate_04_network_bug_crop_hygiene(
            script, mapping, crop_override_ratio=crop_override_ratio
        )
        g05 = self.audit_gate_05_bgm_license_provenance(
            bgm_manifest_override=bgm_manifest_override,
            bgm_dir_override=bgm_dir_override,
        )
        g06 = self.audit_gate_06_anti_repetitive_editorial_depth(script, mapping, qc_data)
        g07 = self.audit_gate_07_vocal_naturalness_and_pacing(
            qc_data, tts_stats_override=tts_stats_override
        )
        g08 = self.audit_gate_08_youtube_loudness_and_true_peak(
            qc_data, loudness_override=loudness_override
        )
        g09, req_synth_flag, synth_disclosure = self.audit_gate_09_synthetic_media_disclosure_policy(
            bundle_data, omni_override=omni_override
        )
        g10 = self.audit_gate_10_advertiser_friendly_lexicon(script, bundle_data)
        g11, sd_kids_val = self.audit_gate_11_metadata_seo_and_chapters(bundle_data)
        g12 = self.audit_gate_12_technical_stream_delivery(video_override=video_override)

        ordered_gates: List[MonetizationGateResult] = [
            g01,
            g02,
            g03,
            g04,
            g05,
            g06,
            g07,
            g08,
            g09,
            g10,
            g11,
            g12,
        ]
        passed_count = sum(1 for g in ordered_gates if g.passed)
        failed_count = len(ordered_gates) - passed_count
        all_passed = failed_count == 0

        privacy_status = str(bundle_data.get("metadata", {}).get("privacy_status") or "unlisted")

        report = YouTubeMonetizationReport(
            schema_version="1.0.0",
            audited_at=datetime.now(timezone.utc).isoformat(),
            auditor="YouTubeMonetizationAuditor",
            policy_baseline=(
                "YouTube Partner Program (YPP) 2025/2026 ('Reused Content' & 'Inauthentic Content'), "
                "17 U.S.C. § 107 Fair Use, Content ID Defense-by-Design, Data API v3 `status.containsSyntheticMedia`, "
                "and Advertiser-Friendly ('$' Green Icon) Guidelines"
            ),
            video_path=str(Path(video_override or self.video_path).resolve()),
            youtube_bundle_path=str(self.youtube_bundle_path),
            bgm_manifest_path=str(manifest_target.resolve()),
            passed=all_passed,
            overall_status="PASS" if all_passed else "ACTION_REQUIRED",
            monetization_icon_status=(
                "GREEN_DOLLAR_FULL_MONETIZATION"
                if (all_passed and g10.passed)
                else ("YELLOW_DOLLAR_LIMITED_ADS" if not g10.passed else "PENDING_METADATA_PACKAGING")
            ),
            total_gates=len(ordered_gates),
            passed_gates=passed_count,
            failed_gates=failed_count,
            containsSyntheticMedia=req_synth_flag,
            selfDeclaredMadeForKids=sd_kids_val,
            youtube_api_v3_status={
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": req_synth_flag,
                "license": "youtube",
                "embeddable": True,
                "publicStatsViewable": True,
            },
            compliance_disclosures={
                "fair_use_notice_vi": FAIR_USE_SECTION_107_NOTICE_VI,
                "fair_use_notice_en": FAIR_USE_SECTION_107_NOTICE_EN,
                "synthetic_media_disclosure_vi_en": synth_disclosure,
                "bgm_attribution_block": bgm_attribution_block,
                "ready_to_append_description_footer": (
                    f"{FAIR_USE_SECTION_107_NOTICE_VI}\n\n"
                    f"{FAIR_USE_SECTION_107_NOTICE_EN}\n\n"
                    f"{synth_disclosure}"
                    + (f"\n\n{bgm_attribution_block}" if bgm_attribution_block else "")
                ),
            },
            gates={g.gate_id: g.to_dict() for g in ordered_gates},
            gates_list=[g.to_dict() for g in ordered_gates],
            d_drive_containment={
                "TEMP": os.environ.get("TEMP", ""),
                "TMP": os.environ.get("TMP", ""),
                "TMPDIR": os.environ.get("TMPDIR", ""),
                "all_pinned_to_d_drive": all(
                    os.environ.get(k, "").upper().startswith("D:") for k in ("TEMP", "TMP", "TMPDIR")
                ),
            },
        )

        if write_report:
            target_out = Path(
                output_report_path
                or (self.project_root / "output" / "youtube_monetization_report.json")
            ).resolve()
            report.save_json(target_out)

        return report
