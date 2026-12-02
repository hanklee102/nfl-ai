"""
Independent Empirical Challenger Test for Audio Conformance & Zero Dead-Air
File: tests/test_challenger_m5_v4_audio.py
Target: output/super_bowl_li_1hour_doc.mp4
"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

@pytest.fixture
def video_path() -> Path:
    target = Path("output/super_bowl_li_1hour_doc.mp4")
    if not target.exists():
        pytest.skip(f"Target video {target} does not exist")
    return target

def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode, res.stdout, res.stderr

def test_audio_stream_metadata(video_path: Path):
    print("=" * 60)
    print("TEST 1: AUDIO STREAM METADATA & CONTAINER INTEGRITY")
    print("=" * 60)
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "stream=index,codec_name,codec_type,sample_rate,channels,channel_layout,bit_rate,duration",
        "-show_entries", "format=duration,size,bit_rate",
        "-of", "json", str(video_path)
    ]
    rc, stdout, stderr = run_cmd(cmd)
    assert rc == 0, f"ffprobe failed: {stderr}"
    data = json.loads(stdout)
    
    audio_stream = None
    for st in data.get("streams", []):
        if st.get("codec_type") == "audio":
            audio_stream = st
            break
            
    assert audio_stream is not None, "No audio stream found in container!"
    codec = audio_stream.get("codec_name")
    sr = int(audio_stream.get("sample_rate", 0))
    ch = int(audio_stream.get("channels", 0))
    layout = audio_stream.get("channel_layout")
    stream_dur = float(audio_stream.get("duration", 0.0))
    container_dur = float(data.get("format", {}).get("duration", 0.0))
    file_size = int(data.get("format", {}).get("size", 0))
    
    print(f"File Size: {file_size} bytes ({file_size / (1024**3):.2f} GB)")
    print(f"Audio Codec: {codec}")
    print(f"Sample Rate: {sr} Hz (Expected: 48000 Hz)")
    print(f"Channels: {ch} (Expected: 2)")
    print(f"Channel Layout: {layout} (Expected: stereo)")
    print(f"Stream Duration: {stream_dur:.3f}s")
    print(f"Container Duration: {container_dur:.3f}s")
    
    assert codec == "aac", f"Expected aac, got {codec}"
    assert sr == 48000, f"Expected 48000 Hz, got {sr}"
    assert ch == 2, f"Expected 2 channels, got {ch}"
    assert abs(container_dur - 3600.0) <= 2.0, f"Duration outside 3600 ± 2s: {container_dur}"
    print(">> TEST 1 RESULT: PASS\n")
    return {
        "codec": codec, "sample_rate": sr, "channels": ch,
        "layout": layout, "duration": container_dur, "file_size": file_size
    }

def test_silencedetect(video_path: Path):
    print("=" * 60)
    print("TEST 2: ZERO DEAD-AIR SCAN (silencedetect=noise=-30dB:d=1.0)")
    print("=" * 60)
    print("Scanning entire 3,600s timeline for any silence > 1.0s at -30dB...")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-af", "silencedetect=noise=-30dB:d=1.0",
        "-f", "null", "-"
    ]
    rc, stdout, stderr = run_cmd(cmd)
    assert rc == 0, f"ffmpeg silencedetect failed: {stderr}"
    
    # Parse silence entries
    # [silencedetect @ ...] silence_start: 123.456
    # [silencedetect @ ...] silence_end: 125.678 | silence_duration: 2.222
    silence_starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*([-\d\.]+)", stderr)]
    silence_ends = []
    for m in re.finditer(r"silence_end:\s*([-\d\.]+)\s*\|\s*silence_duration:\s*([-\d\.]+)", stderr):
        silence_ends.append((float(m.group(1)), float(m.group(2))))
        
    print(f"Detected silence intervals > 1.0s at -30dB: {len(silence_ends)}")
    for end_time, dur in silence_ends:
        start_time = end_time - dur
        print(f"  [VIOLATION] Silence from {start_time:.3f}s to {end_time:.3f}s (duration: {dur:.3f}s)")
        
    # Also scan tail specifically (last 10 seconds)
    print("Scanning outro tail (last 10s: 3590.0s to 3600.0s)...")
    cmd_tail = [
        "ffmpeg", "-y", "-ss", "3590.0", "-i", str(video_path),
        "-vn", "-af", "silencedetect=noise=-30dB:d=1.0",
        "-f", "null", "-"
    ]
    rc_t, stdout_t, stderr_t = run_cmd(cmd_tail)
    tail_silence = re.findall(r"silence_duration:\s*([-\d\.]+)", stderr_t)
    print(f"Outro tail silence intervals > 1.0s: {len(tail_silence)}")
    
    assert len(silence_ends) == 0, f"Found {len(silence_ends)} dead-air intervals > 1.0s!"
    assert len(tail_silence) == 0, f"Found {len(tail_silence)} dead-air intervals in outro tail!"
    print(">> TEST 2 RESULT: PASS (0 dead-air intervals > 1.0s)\n")
    return {"total_violations": len(silence_ends), "tail_violations": len(tail_silence)}

def test_ebur128_loudness(video_path: Path):
    print("=" * 60)
    print("TEST 3: EBU R128 LOUDNESS & TRUE PEAK AUDIT")
    print("=" * 60)
    print("Measuring EBU R128 integrated loudness, LRA, and true peak...")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-af", "ebur128=peak=true",
        "-f", "null", "-"
    ]
    rc, stdout, stderr = run_cmd(cmd)
    assert rc == 0, f"ffmpeg ebur128 failed: {stderr}"
    
    i_match = re.search(r"Integrated loudness:\s+I:\s+([-\d\.\+inf]+)\s+LUFS", stderr)
    lra_match = re.search(r"Loudness range:\s+LRA:\s+([-\d\.\+inf]+)\s+LU", stderr)
    tp_match = re.search(r"True peak:\s+Peak:\s+([-\d\.\+inf]+)\s+dBFS", stderr)
    thresh_match = re.search(r"Threshold:\s+([-\d\.\+inf]+)\s+LUFS", stderr)
    
    integrated_lufs = float(i_match.group(1)) if i_match else None
    lra_lu = float(lra_match.group(1)) if lra_match else None
    true_peak_dbfs = float(tp_match.group(1)) if tp_match else None
    thresh_lufs = float(thresh_match.group(1)) if thresh_match else None
    
    print(f"Integrated Loudness: {integrated_lufs} LUFS (Target: -16.0 ± 1.0 LUFS)")
    print(f"True Peak:           {true_peak_dbfs} dBFS (Requirement: <= -1.5 dBFS)")
    print(f"Loudness Range (LRA): {lra_lu} LU")
    print(f"Gating Threshold:    {thresh_lufs} LUFS")
    
    assert integrated_lufs is not None, "Failed to parse Integrated Loudness!"
    assert true_peak_dbfs is not None, "Failed to parse True Peak!"
    assert -17.0 <= integrated_lufs <= -15.0, f"Integrated Loudness {integrated_lufs} LUFS outside -16.0 ± 1.0 LUFS"
    assert true_peak_dbfs <= -1.5, f"True Peak {true_peak_dbfs} dBFS exceeds -1.5 dBFS ceiling"
    print(">> TEST 3 RESULT: PASS\n")
    return {
        "integrated_lufs": integrated_lufs,
        "true_peak_dbfs": true_peak_dbfs,
        "lra_lu": lra_lu,
        "threshold_lufs": thresh_lufs
    }

def test_astats_detailed(video_path: Path):
    print("=" * 60)
    print("TEST 4: AUDIO SIGNAL DYNAMICS & RMS STATISTICS (astats)")
    print("=" * 60)
    cmd_summary = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-af", "astats",
        "-f", "null", "-"
    ]
    rc, stdout, stderr = run_cmd(cmd_summary)
    assert rc == 0, f"ffmpeg astats failed: {stderr}"
    
    peak_match = re.search(r"Peak level dB:\s+([-\d\.\+inf]+)", stderr)
    rms_match = re.search(r"RMS level dB:\s+([-\d\.\+inf]+)", stderr)
    rms_peak_match = re.search(r"RMS peak dB:\s+([-\d\.\+inf]+)", stderr)
    rms_trough_match = re.search(r"RMS trough dB:\s+([-\d\.\+inf]+)", stderr)
    
    peak_db = float(peak_match.group(1)) if peak_match else None
    rms_db = float(rms_match.group(1)) if rms_match else None
    rms_peak = float(rms_peak_match.group(1)) if rms_peak_match else None
    rms_trough = float(rms_trough_match.group(1)) if rms_trough_match else None
    
    print(f"Overall Peak Level:  {peak_db} dB")
    print(f"Overall RMS Level:   {rms_db} dB")
    print(f"RMS Peak Level:      {rms_peak} dB")
    print(f"RMS Trough Level:    {rms_trough} dB")
    
    assert peak_db is not None and peak_db <= -1.5, f"Peak level {peak_db} dB > -1.5 dB"
    assert rms_db is not None and -25.0 <= rms_db <= -15.0, f"RMS level {rms_db} dB abnormal"
    print(">> TEST 4 RESULT: PASS\n")
    return {
        "peak_db": peak_db, "rms_db": rms_db,
        "rms_peak": rms_peak, "rms_trough": rms_trough
    }

def test_speech_density_and_tracks():
    print("=" * 60)
    print("TEST 5: MULTI-TRACK AUDIO BED & SPEECH DENSITY AUDIT")
    print("=" * 60)
    audio_cache = Path("cache/video_chunks/audio")
    voice_bed = audio_cache / "master_voice_bed.mp3"
    bgm_bed = audio_cache / "master_bgm_bed.mp3"
    sfx_bed = audio_cache / "master_sfx_timeline.mp3"
    ducked_mix = audio_cache / "master_audio_ducked.mp3"
    
    assert voice_bed.exists(), f"Missing {voice_bed}"
    assert bgm_bed.exists(), f"Missing {bgm_bed}"
    assert sfx_bed.exists(), f"Missing {sfx_bed}"
    assert ducked_mix.exists(), f"Missing {ducked_mix}"
    
    print(f"Voice Bed:   {voice_bed.stat().st_size} bytes (MTime: {voice_bed.stat().st_mtime})")
    print(f"BGM Bed:     {bgm_bed.stat().st_size} bytes (MTime: {bgm_bed.stat().st_mtime})")
    print(f"SFX Bed:     {sfx_bed.stat().st_size} bytes (MTime: {sfx_bed.stat().st_mtime})")
    print(f"Ducked Mix:  {ducked_mix.stat().st_size} bytes (MTime: {ducked_mix.stat().st_mtime})")
    
    from src.narrative_engine import NFLDocumentaryNarrativeEngine
    from src.tts_generator import GeminiTTSGenerator
    from src.audio_stitching import AudioStitcher
    from collections import Counter
    
    script = NFLDocumentaryNarrativeEngine().build_super_bowl_li_master_script()
    total_scenes = len(script.scenes)
    speaker_counts = Counter(s.speaker for s in script.scenes)
    print(f"Master Script Scenes: {total_scenes}")
    print(f"Speaker Distribution: {dict(speaker_counts)}")
    
    assert total_scenes == 198, f"Expected 198 scenes, got {total_scenes}"
    assert len(speaker_counts) == 1, f"Expected exactly 1 distinct speaker (Fenrir), got {len(speaker_counts)}: {dict(speaker_counts)}"
    assert "Fenrir" in speaker_counts, "Speaker Fenrir missing from master script!"
    assert speaker_counts["Fenrir"] == 198, f"Expected exactly 198 Fenrir cues, got {speaker_counts['Fenrir']}"
        
    tts_cache = Path("cache/tts")
    gen = GeminiTTSGenerator(cache_dir=tts_cache)
    cues_map = gen.synthesize_script(script)
    print(f"Synthesized TTS Cues in Cache: {len(cues_map)}/198")
    assert len(cues_map) == 198, f"Incomplete TTS cache: {len(cues_map)}/198 cues!"
    
    stitcher = AudioStitcher()
    total_speech_sec = sum(stitcher.get_duration(cues_map[s.cue_id]) for s in script.scenes)
    speech_ratio = (total_speech_sec / 3600.0) * 100.0
    print(f"Total Speech Duration: {total_speech_sec:.2f}s ({speech_ratio:.2f}% timeline density)")
    assert speech_ratio >= 75.0, f"Speech density {speech_ratio:.2f}% below 75% threshold!"
    
    print(">> TEST 5 RESULT: PASS\n")
    return {
        "total_scenes": total_scenes,
        "speaker_counts": dict(speaker_counts),
        "total_speech_sec": total_speech_sec,
        "speech_ratio_pct": speech_ratio
    }

def test_spectral_richness_and_sfx():
    print("=" * 60)
    print("TEST 6: SPECTRAL RICHNESS & ASSET INTEGRITY (BGM & SFX)")
    print("=" * 60)
    bgm_dir = Path("assets/audio/bgm")
    sfx_dir = Path("assets/audio/sfx")
    
    bgm_files = sorted(bgm_dir.glob("*.mp3"))
    sfx_files = sorted(sfx_dir.glob("*.wav"))
    
    print(f"BGM Files Found ({len(bgm_files)}): {[f.name for f in bgm_files]}")
    print(f"SFX Files Found ({len(sfx_files)}): {[f.name for f in sfx_files]}")
    
    assert len(bgm_files) >= 5, f"Expected at least 5 BGM files, got {len(bgm_files)}"
    assert len(sfx_files) >= 5, f"Expected at least 5 SFX files, got {len(sfx_files)}"
    
    for f in bgm_files:
        cmd = ["ffmpeg", "-ss", "10.0", "-t", "5.0", "-i", str(f), "-f", "f32le", "-ar", "48000", "-ac", "2", "-"]
        res = subprocess.run(cmd, capture_output=True)
        samples = np.frombuffer(res.stdout, dtype=np.float32)[0::2]
        fft_vals = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(len(samples), d=1.0 / 48000.0)
        high_mask = (freqs >= 8000.0) & (freqs <= 18000.0)
        high_energy = float(np.mean(fft_vals[high_mask] ** 2))
        peak_val = float(np.max(fft_vals))
        active_bins = int(np.sum(fft_vals > (peak_val * 0.01)))
        
        print(f"BGM {f.name:<25} | Size: {f.stat().st_size / (1024*1024):.2f}MB | High-Freq (8-18kHz): {high_energy:.4e} | Active Bins: {active_bins}")
        assert active_bins > 500, f"BGM {f.name} lacks spectral complexity (active bins: {active_bins})!"
        assert high_energy > 1e-6, f"BGM {f.name} lacks high frequency acoustic energy!"
        
    for f in sfx_files:
        cmd = ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels", "-of", "json", str(f)]
        rc, out, _ = run_cmd(cmd)
        st = json.loads(out)["streams"][0]
        print(f"SFX {f.name:<25} | Codec: {st['codec_name']} | SR: {st['sample_rate']}Hz | Channels: {st['channels']} | Size: {f.stat().st_size}B")
        assert f.stat().st_size > 1000, f"SFX {f.name} too small ({f.stat().st_size} bytes)"
        
    print(">> TEST 6 RESULT: PASS\n")
    return {"bgm_count": len(bgm_files), "sfx_count": len(sfx_files)}

def test_timeline_fft_probe(video_path: Path):
    print("=" * 60)
    print("TEST 7: TIMELINE FFT PROBE ACROSS 7 ACTS IN OUTPUT MP4")
    print("=" * 60)
    probe_timestamps = [60.0, 500.0, 1200.0, 1800.0, 2400.0, 3100.0, 3550.0]
    for ts in probe_timestamps:
        cmd = ["ffmpeg", "-ss", str(ts), "-t", "5.0", "-i", str(video_path), "-f", "f32le", "-ar", "48000", "-ac", "2", "-"]
        res = subprocess.run(cmd, capture_output=True)
        samples = np.frombuffer(res.stdout, dtype=np.float32)[0::2]
        assert len(samples) > 0, f"Failed to extract samples at t={ts}s"
        fft_vals = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(len(samples), d=1.0 / 48000.0)
        peak_val = float(np.max(fft_vals))
        rms = float(np.sqrt(np.mean(samples ** 2)))
        active_bins = int(np.sum(fft_vals > (peak_val * 0.01)))
        
        print(f"Timestamp t={ts:6.1f}s | RMS: {rms:.4f} ({20*np.log10(rms + 1e-9):.2f} dBFS) | Active FFT Bins: {active_bins:5d} | Peak: {peak_val:.2f}")
        assert rms > 0.01, f"Signal near silence at t={ts}s! RMS={rms}"
        assert active_bins > 300, f"Audio lacks harmonic density at t={ts}s (active bins: {active_bins})!"
        
    print(">> TEST 7 RESULT: PASS\n")

if __name__ == "__main__":
    target = Path("output/super_bowl_li_1hour_doc.mp4")
    if not target.exists():
        print(f"Error: {target} does not exist!")
        sys.exit(1)
        
    results = {}
    results["metadata"] = test_audio_stream_metadata(target)
    results["silence"] = test_silencedetect(target)
    results["loudness"] = test_ebur128_loudness(target)
    results["astats"] = test_astats_detailed(target)
    results["speech_tracks"] = test_speech_density_and_tracks()
    results["spectral_richness"] = test_spectral_richness_and_sfx()
    test_timeline_fft_probe(target)
    
    print("=" * 60)
    print("ALL 7 AUDIO CONFORMANCE TESTS EMPIRICALLY PASSED!")
    print("=" * 60)
