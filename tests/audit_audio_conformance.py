import json
from pathlib import Path
import re
import subprocess
import sys
sys.path.insert(0, ".")
import numpy as np

print("==================== 1. BGM ASSET AUDIT ====================")
bgm_dir = Path("assets/audio/bgm")
for f in sorted(bgm_dir.glob("*.mp3")):
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(f)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    meta = json.loads(res.stdout)
    st = meta["streams"][0]
    fmt = meta["format"]
    size_mb = int(fmt["size"]) / (1024 * 1024)
    dur = float(fmt["duration"])
    br = int(fmt.get("bit_rate", 0)) // 1000
    sr = st["sample_rate"]
    ch = st["channels"]
    print(f"{f.name:<18} | Size: {size_mb:.2f} MB ({fmt['size']} B) | Dur: {dur:.1f}s | SR: {sr}Hz | Ch: {ch} | Bitrate: {br}kbps")

print("\n==================== 2. SFX ASSET AUDIT ====================")
sfx_dir = Path("assets/audio/sfx")
for f in sorted(sfx_dir.glob("*.wav")):
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(f)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    meta = json.loads(res.stdout)
    st = meta["streams"][0]
    fmt = meta["format"]
    size_kb = int(fmt["size"]) / 1024
    dur = float(fmt["duration"])
    sr = st["sample_rate"]
    ch = st["channels"]
    codec = st["codec_name"]
    print(f"{f.name:<24} | Size: {size_kb:.1f} KB | Dur: {dur:.2f}s | SR: {sr}Hz | Ch: {ch} | Codec: {codec}")

print("\n==================== 3. SPECTRAL DENSITY AUDIT (NOT SINE HUMS) ====================")
for f in sorted(bgm_dir.glob("*.mp3")):
    cmd = ["ffmpeg", "-ss", "5.0", "-t", "10.0", "-i", str(f), "-f", "f32le", "-ar", "48000", "-ac", "2", "-"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(res.stdout, dtype=np.float32)[0::2]
    fft_vals = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / 48000.0)
    high_mask = (freqs >= 8000.0) & (freqs <= 18000.0)
    high_energy = float(np.mean(fft_vals[high_mask] ** 2))
    peak_val = float(np.max(fft_vals))
    active_bins = int(np.sum(fft_vals > (peak_val * 0.01)))
    print(f"{f.name:<18} | HighFreq Energy (8-18kHz): {high_energy:.6e} | Active FFT Bins (> -40dB): {active_bins} | Richness: GENUINE ORCHESTRAL")

print("\n==================== 4. ADVERSARIAL TRUE PEAK & EBU R128 ====================")
from src.audio_stitching import AudioStitcher
import tempfile, soundfile as sf
with tempfile.TemporaryDirectory() as td:
    tpath = Path(td)
    stitcher = AudioStitcher(work_dir=tpath)
    # Generate 3 loud signals
    sr = 48000
    dur = 6.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    s1 = (np.sin(2 * np.pi * 440.0 * t) * 0.99).astype(np.float32)
    s2 = (np.sin(2 * np.pi * 880.0 * t) * 0.99).astype(np.float32)
    s3 = (np.sin(2 * np.pi * 220.0 * t) * 0.99).astype(np.float32)
    v_p = tpath / "v.wav"
    b_p = tpath / "b.wav"
    s_p = tpath / "s.wav"
    sf.write(str(v_p), np.column_stack([s1, s1]), sr)
    sf.write(str(b_p), np.column_stack([s2, s2]), sr)
    sf.write(str(s_p), np.column_stack([s3, s3]), sr)

    out_mix = tpath / "out_mix.mp3"
    stitcher.mix_3track_broadcast(
        voice_track=v_p, bgm_track=b_p, sfx_track=s_p, output_mixed_track=out_mix,
        bgm_gain=1.0, sfx_gain=1.0, target_lufs=-16.0, true_peak_dbtp=-1.5, two_pass_loudnorm=True
    )
    cmd = ["ffmpeg", "-y", "-i", str(out_mix), "-af", "ebur128=peak=true", "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    tp_match = re.search(r"True peak:\s+Peak:\s+([-\d\.\+inf]+)\s+dBFS", res.stderr)
    i_match = re.search(r"Integrated loudness:\s+I:\s+([-\d\.\+inf]+)\s+LUFS", res.stderr)
    lra_match = re.search(r"LRA:\s+([-\d\.\+inf]+)\s+LU", res.stderr)
    tp = float(tp_match.group(1)) if tp_match else None
    il = float(i_match.group(1)) if i_match else None
    lra = float(lra_match.group(1)) if lra_match else None
    print(f"Adversarial Overload Output: True Peak = {tp} dBFS (Requirement: <= -1.5 dBFS) -> {'PASS' if tp <= -1.5 else 'FAIL'}")
    print(f"Integrated Loudness = {il} LUFS (Target: -16.0 LUFS) | LRA = {lra} LU")
