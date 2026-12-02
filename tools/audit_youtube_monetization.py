#!/usr/bin/env python3
"""CLI Runner & Adversarial Self-Test Suite for the 12-Gate YouTube Monetization Shield.

Audits the rendered NFL AI 1-Hour Broadcast Documentary (`output/super_bowl_li_1hour_doc.mp4`),
audio provenance ledger (`assets/audio/bgm/bgm_license_manifest.json`), script/visual pipeline,
and YouTube upload bundle (`cache/postprod_sync/youtube_upload_bundle.json`) across all 12
YouTube Partner Program (YPP) 2025/2026, Copyright / Fair Use (§ 107), Content ID,
Synthetic Media (`status.containsSyntheticMedia`), and Advertiser-Friendly (`$` Green Icon) gates.

Usage:
  python "D:\\NFL AI\\tools\\audit_youtube_monetization.py"
  python "D:\\NFL AI\\tools\\audit_youtube_monetization.py" --dry-run
  python "D:\\NFL AI\\tools\\audit_youtube_monetization.py" --self-test
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

# =============================================================================
# STRICT D: DRIVE CONTAINMENT (PINNED BEFORE ALL IMPORTS & SUBPROCESSES)
# =============================================================================
PROJECT_ROOT = Path(os.environ.get("NFL_PROJECT_ROOT", r"D:\NFL AI")).resolve()
CACHE_ROOT = Path(os.environ.get("NFL_CACHE_DIR", str(PROJECT_ROOT / "cache"))).resolve()
SAFE_TEMP_DIR = CACHE_ROOT / "temp"

if PROJECT_ROOT.exists():
    SAFE_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    for _env_var in ("TEMP", "TMP", "TMPDIR"):
        os.environ[_env_var] = str(SAFE_TEMP_DIR)
    tempfile.tempdir = str(SAFE_TEMP_DIR)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import copy
import json
import shutil
import subprocess
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from src.youtube_monetization_auditor import (
    FAIR_USE_SECTION_107_NOTICE_EN,
    FAIR_USE_SECTION_107_NOTICE_VI,
    SYNTHETIC_DISCLOSURE_STANDARD_VI_EN,
    YouTubeMonetizationAuditor,
    YouTubeMonetizationReport,
)


def _configure_utf8_console() -> None:
    """Ensure Windows PowerShell / CMD stdout & stderr safely emit UTF-8 text."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_report_summary(
    report: YouTubeMonetizationReport,
    output_path: Path | None,
    dry_run: bool = False,
) -> None:
    banner = "=" * 96
    mode_tag = " [DRY-RUN]" if dry_run else ""
    print(banner)
    print(f"NFL AI — 12-GATE YOUTUBE MONETIZATION, COPYRIGHT & POLICY SHIELD{mode_tag}")
    print(banner)
    print(f"Video Path           : {report.video_path}")
    print(f"Upload Bundle Path   : {report.youtube_bundle_path}")
    print(f"BGM Provenance Ledger: {report.bgm_manifest_path}")
    print(f"Overall Status       : {report.overall_status} ({report.passed_gates}/{report.total_gates} gates passed)")
    print(f"Monetization Icon    : {report.monetization_icon_status}")
    print(f"API v3 Synthetic Flag: containsSyntheticMedia = {report.containsSyntheticMedia}")
    print(f"API v3 COPPA Flag    : selfDeclaredMadeForKids = {report.selfDeclaredMadeForKids}")
    print(f"D:\\ Containment      : all_pinned_to_d_drive = {report.d_drive_containment.get('all_pinned_to_d_drive')}")
    print("-" * 96)

    for g in report.gates_list:
        badge = "[PASS]" if g["passed"] else "[FAIL]"
        print(f"  {badge} Gate {g['gate_number']:02d} | {g['gate_id']:<42} | {g['measured_value']}")
        if not g["passed"]:
            for rem in g.get("remediation", []):
                print(f"         -> Remediation: {rem}")

    print("-" * 96)
    if output_path is not None and not dry_run:
        print(f"Saved JSON Report    : {output_path}")
    elif dry_run:
        print("Dry-Run Complete     : No files written to output/.")
    print(banner)


def _build_compliant_test_bundle(auditor: YouTubeMonetizationAuditor, scratch_dir: Path) -> Dict[str, Any]:
    """Build a guaranteed compliant bundle + 1280x720 JPEG (<2MB) inside D:\\NFL AI\\test_tmp for self-tests."""
    if auditor.youtube_bundle_path.is_file():
        base_bundle: Dict[str, Any] = json.loads(
            auditor.youtube_bundle_path.read_text(encoding="utf-8")
        )
    else:
        base_bundle = {"metadata": {}, "media_assets": {}, "chapters": []}

    thumb_path = scratch_dir / "selftest_thumb_1280x720.jpg"
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas[:, :] = (28, 36, 58)
    cv2.rectangle(canvas, (40, 40), (1240, 680), (40, 180, 245), 6)
    cv2.putText(
        canvas,
        "SUPER BOWL LI TACTICAL FILM STUDY",
        (90, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(thumb_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    bundle = copy.deepcopy(base_bundle)
    meta = bundle.setdefault("metadata", {})
    meta["selfDeclaredMadeForKids"] = False
    meta["made_for_kids"] = False
    meta["containsSyntheticMedia"] = False
    desc = str(meta.get("description", ""))
    if "17 u.s.c" not in desc.lower():
        desc = f"{desc}\n\n{FAIR_USE_SECTION_107_NOTICE_VI}\n{FAIR_USE_SECTION_107_NOTICE_EN}\n{SYNTHETIC_DISCLOSURE_STANDARD_VI_EN}"
        meta["description"] = desc[:4950]
    bundle.setdefault("youtube_api_v3_status", {})["selfDeclaredMadeForKids"] = False
    bundle["youtube_api_v3_status"]["containsSyntheticMedia"] = False
    media_assets = bundle.setdefault("media_assets", {})
    media_assets["thumbnail_path"] = str(thumb_path)
    return bundle


def run_self_tests(auditor: YouTubeMonetizationAuditor) -> int:
    """Execute positive + 12 gate-by-gate adversarial violation self-tests inside D:\\NFL AI\\test_tmp."""
    test_root = PROJECT_ROOT / "test_tmp" / f"yt_monetization_selftest_{os.getpid()}"
    if PROJECT_ROOT.drive.upper() == "D:" and test_root.drive.upper() != "D:":
        raise RuntimeError(f"Self-test directory {test_root} must reside on D:\\")

    checks_run: List[Tuple[str, bool, str]] = []
    test_root.mkdir(parents=True, exist_ok=True)
    subproc_env = os.environ.copy()
    subproc_env["TEMP"] = str(test_root)
    subproc_env["TMP"] = str(test_root)
    subproc_env["TMPDIR"] = str(test_root)

    try:
        script, base_mapping = auditor._load_script_and_mapping()
        qc_data = (
            json.loads(auditor.qc_report_path.read_text(encoding="utf-8"))
            if auditor.qc_report_path.is_file()
            else {}
        )
        compliant_bundle = _build_compliant_test_bundle(auditor, test_root)

        # 0. Positive 12/12 Baseline Check
        temp_report_out = test_root / "positive_report.json"
        pos_report = auditor.run_audit(
            output_report_path=temp_report_out,
            write_report=True,
            bundle_override=compliant_bundle,
        )
        checks_run.append(
            (
                "positive_12_of_12_baseline",
                pos_report.passed
                and pos_report.passed_gates == 12
                and temp_report_out.is_file()
                and pos_report.containsSyntheticMedia is False
                and pos_report.d_drive_containment.get("all_pinned_to_d_drive") is True,
                f"passed={pos_report.passed_gates}/12, icon={pos_report.monetization_icon_status}",
            )
        )

        # 1. Gate 01 Adversarial: Footage clip containing raw audio stream MUST fail
        bad_footage_dir = test_root / "bad_footage"
        bad_footage_dir.mkdir(parents=True, exist_ok=True)
        bleed_clip = bad_footage_dir / "chapter_01_footage.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=320x180:r=30:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(bleed_clip),
            ],
            check=True,
            timeout=20,
            env=subproc_env,
        )
        g01_bad = auditor.audit_gate_01_source_audio_zero_bleed(footage_dir_override=bad_footage_dir)
        checks_run.append(
            (
                "adversarial_gate_01_audio_bleed_blocked",
                not g01_bad.passed and "chapter_01_footage.mp4" in g01_bad.metrics["footage_clips_with_audio_streams"],
                g01_bad.summary,
            )
        )

        # 2. Gate 02 Adversarial: 9.5s continuous 1.0x live burst (> 6.0s cap) MUST fail
        bad_map_g02 = copy.deepcopy(base_mapping)
        first_burst_cid = next(
            sc.cue_id.lower()
            for sc in script.scenes
            if str(base_mapping.get(sc.cue_id.lower(), {}).get("visual_type") or sc.visual_type).lower()
            == "climax_live_burst"
        )
        bad_map_g02.setdefault(first_burst_cid, {})["visual_type"] = "climax_live_burst"
        bad_map_g02[first_burst_cid]["live_footage_dur"] = "9.5s"
        g02_bad = auditor.audit_gate_02_clip_burst_fair_use_cap(script, bad_map_g02)
        checks_run.append(
            (
                "adversarial_gate_02_overlong_burst_blocked",
                not g02_bad.passed and len(g02_bad.metrics["violations"]) >= 1,
                g02_bad.summary,
            )
        )

        # 3. Gate 03 Adversarial: < 75% transformative value ratio MUST fail
        bad_map_g03 = {
            sc.cue_id.lower(): {"visual_type": "climax_live_burst", "live_footage_dur": "5.5s"}
            for sc in script.scenes
        }
        g03_bad = auditor.audit_gate_03_transformative_value_ratio(script, bad_map_g03)
        checks_run.append(
            (
                "adversarial_gate_03_low_transformation_blocked",
                not g03_bad.passed and g03_bad.metrics["pure_analytical_scene_ratio"] < 0.75,
                g03_bad.summary,
            )
        )

        # 4. Gate 04 Adversarial: 5% top crop (< 12.5%) MUST fail
        g04_bad = auditor.audit_gate_04_network_bug_crop_hygiene(
            script, base_mapping, crop_override_ratio=0.05
        )
        checks_run.append(
            (
                "adversarial_gate_04_shallow_crop_blocked",
                not g04_bad.passed,
                g04_bad.summary,
            )
        )

        # 5. Gate 05 Adversarial: Tampered BGM SHA-256 hash MUST fail
        tampered_manifest = json.loads(auditor.bgm_manifest_path.read_text(encoding="utf-8"))
        tampered_manifest["tracks"]["suspense"]["sha256"] = "0" * 64
        tampered_manifest_path = test_root / "tampered_bgm_manifest.json"
        tampered_manifest_path.write_text(json.dumps(tampered_manifest), encoding="utf-8")
        g05_bad = auditor.audit_gate_05_bgm_license_provenance(bgm_manifest_override=tampered_manifest_path)
        checks_run.append(
            (
                "adversarial_gate_05_unverified_bgm_blocked",
                not g05_bad.passed and len(g05_bad.metrics["hash_mismatches"]) == 1,
                g05_bad.summary,
            )
        )

        # 6. Gate 06 Adversarial: Static/frozen slide > 3.0s MUST fail
        bad_qc_g06 = copy.deepcopy(qc_data)
        bad_qc_g06["freeze_segments"] = [{"start": 100.0, "end": 106.5, "duration": 6.5}]
        g06_bad = auditor.audit_gate_06_anti_repetitive_editorial_depth(script, base_mapping, bad_qc_g06)
        checks_run.append(
            (
                "adversarial_gate_06_frozen_slides_blocked",
                not g06_bad.passed and g06_bad.metrics["frozen_slides_gt_3s"] == 1,
                g06_bad.summary,
            )
        )

        # 7. Gate 07 Adversarial: Uneven vocal LUFS std & dead-air gaps MUST fail
        g07_bad = auditor.audit_gate_07_vocal_naturalness_and_pacing(
            qc_data,
            tts_stats_override={
                "cue_count": 198,
                "inter_cue_lufs_std": 0.92,
                "speech_density_pct": 58.0,
                "max_align_atempo": 1.18,
                "dead_air_gaps_gt_1s": 3,
            },
        )
        checks_run.append(
            (
                "adversarial_gate_07_vocal_instability_blocked",
                not g07_bad.passed,
                g07_bad.summary,
            )
        )

        # 8. Gate 08 Adversarial: Over-compressed -9.5 LUFS, clipping +0.3 dBFS & out-of-phase stereo MUST fail
        g08_bad = auditor.audit_gate_08_youtube_loudness_and_true_peak(
            qc_data,
            loudness_override={
                "integrated_lufs": -9.5,
                "true_peak_dbfs": 0.3,
                "mean_phase_correlation": -0.45,
                "min_phase_correlation": -0.60,
            },
        )
        checks_run.append(
            (
                "adversarial_gate_08_loudness_clipping_phase_blocked",
                not g08_bad.passed,
                g08_bad.summary,
            )
        )

        # 9. Gate 09 Adversarial: Active AI scene morph without `containsSyntheticMedia=True` MUST fail
        undisclosed_bundle = copy.deepcopy(compliant_bundle)
        undisclosed_bundle["metadata"]["containsSyntheticMedia"] = False
        undisclosed_bundle["metadata"]["description"] = "Bình luận chiến thuật Super Bowl LI."
        g09_bad, req_flag_bad, _ = auditor.audit_gate_09_synthetic_media_disclosure_policy(
            undisclosed_bundle,
            omni_override={
                "transition_result": {"backend": "google_genai_interactions"},
                "muxed_into_master_cut": True,
            },
        )
        checks_run.append(
            (
                "adversarial_gate_09_undisclosed_synthetic_media_blocked",
                (not g09_bad.passed) and (req_flag_bad is True),
                g09_bad.summary,
            )
        )

        # 10. Gate 10 Adversarial: Sportsbook link, profanity & ALL-CAPS shouting MUST fail
        yellow_bundle = copy.deepcopy(compliant_bundle)
        yellow_bundle["metadata"]["title"] = "SHOCKING BRUTAL BLOODBATH INSANE SCANDAL!!!"
        yellow_bundle["metadata"]["description"] += "\nLink vào nhà cái bet365 cá độ bóng ngay!"
        g10_bad = auditor.audit_gate_10_advertiser_friendly_lexicon(script, yellow_bundle)
        checks_run.append(
            (
                "adversarial_gate_10_yellow_icon_lexicon_blocked",
                not g10_bad.passed
                and g10_bad.metrics["ad_suitability_rating"] == "YELLOW_LIMITED_OR_NO_ADS",
                g10_bad.summary,
            )
        )

        # 11. Gate 11 Adversarial: COPPA `selfDeclaredMadeForKids=True` + missing § 107 + square thumb MUST fail
        bad_meta_bundle = copy.deepcopy(compliant_bundle)
        bad_meta_bundle["metadata"]["selfDeclaredMadeForKids"] = True
        bad_meta_bundle["metadata"]["description"] = "00:00 Intro\nTóm tắt nhanh trận đấu."
        sq_thumb = test_root / "square_600x600.jpg"
        cv2.imwrite(str(sq_thumb), np.zeros((600, 600, 3), dtype=np.uint8))
        bad_meta_bundle["media_assets"]["thumbnail_path"] = str(sq_thumb)
        g11_bad, _ = auditor.audit_gate_11_metadata_seo_and_chapters(bad_meta_bundle)
        checks_run.append(
            (
                "adversarial_gate_11_coppa_chapters_thumb_blocked",
                not g11_bad.passed,
                g11_bad.summary,
            )
        )

        # 12. Gate 12 Adversarial: Low-res / non-faststart MP4 stream MUST fail
        bad_stream_mp4 = test_root / "low_res_nofaststart.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=navy:s=640x360:r=24:d=0.5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=220:sample_rate=44100:duration=0.5",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-b:v",
                "400k",
                "-c:a",
                "aac",
                "-ac",
                "1",
                str(bad_stream_mp4),
            ],
            check=True,
            timeout=20,
            env=subproc_env,
        )
        g12_bad = auditor.audit_gate_12_technical_stream_delivery(video_override=bad_stream_mp4)
        checks_run.append(
            (
                "adversarial_gate_12_bad_stream_nofaststart_blocked",
                not g12_bad.passed and g12_bad.metrics["faststart_verified"] is False,
                g12_bad.summary,
            )
        )

    finally:
        if test_root.exists():
            shutil.rmtree(test_root, ignore_errors=True)

    banner = "=" * 96
    print(banner)
    print("YOUTUBE MONETIZATION SHIELD — DETERMINISTIC ADVERSARIAL SELF-TEST SUITE")
    print(banner)
    failed_selftests = 0
    for name, ok, detail in checks_run:
        badge = "[PASS]" if ok else "[FAIL]"
        if not ok:
            failed_selftests += 1
        print(f"  {badge} {name:<54} | {detail[:110]}")
    print("-" * 96)
    print(
        f"Self-Test Result: {len(checks_run) - failed_selftests}/{len(checks_run)} assertions passed "
        f"(scratch cleaned: {not test_root.exists()})"
    )
    print(banner)
    return 0 if failed_selftests == 0 else 1


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit NFL AI episode & metadata across 12 YouTube YPP Monetization & Copyright gates."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=PROJECT_ROOT / "output" / "super_bowl_li_1hour_doc.mp4",
        help="Path to rendered master MP4.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=PROJECT_ROOT / "cache" / "postprod_sync" / "youtube_upload_bundle.json",
        help="Path to YouTube upload bundle JSON.",
    )
    parser.add_argument(
        "--bgm-manifest",
        type=Path,
        default=PROJECT_ROOT / "assets" / "audio" / "bgm" / "bgm_license_manifest.json",
        help="Path to BGM royalty-free provenance ledger JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "output" / "youtube_monetization_report.json",
        help="Destination path for 12-Gate compliance report JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Execute all 12 gates in memory without writing output/youtube_monetization_report.json.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run positive baseline + 12 adversarial gate violation tests in D:\\NFL AI\\test_tmp.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    _configure_utf8_console()
    args = parse_args(argv)

    auditor = YouTubeMonetizationAuditor(
        project_root=PROJECT_ROOT,
        video_path=args.video,
        youtube_bundle_path=args.bundle,
        bgm_manifest_path=args.bgm_manifest,
    )

    if args.self_test:
        return run_self_tests(auditor)

    if args.dry_run:
        report = auditor.run_audit(write_report=False)
        _print_report_summary(report, output_path=None, dry_run=True)
        return 0 if report.passed else 1

    out_path = args.output.resolve()
    report = auditor.run_audit(output_report_path=out_path, write_report=True)
    _print_report_summary(report, output_path=out_path, dry_run=False)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
