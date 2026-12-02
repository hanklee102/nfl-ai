---
name: blender-prime-vision-cinema
description: >-
  Builds V7.5 Prime Vision x NFL Films 3D Real-Player Freeze-Parallax climax sequences on D:\NFL AI using headless Blender 4.2 LTS (Cycles OPTIX), 39-frame homography clean-turf plates, full-body 22-player neural mattes, 4K Chrome RGBA headshot HUDs, and Spotify pedalboard -16 LUFS cinema foley.
---

# Blender 4.2 + Prime Vision × NFL Films 3D Freeze-Parallax Runbook (V7.5 Engine 4)

Actionable workflow for producing network-grade hero climax sequences (`1920x1080 @ 30fps`) combining **3D Camera-Mapped Real-Player Freeze Parallax on Real Turf**, **Full-Body 22-Player Turf Occlusion**, **4K Smoked-Glass Portrait HUD**, **Optical `1.62x` RIFE `0.38x` Slow-Mo**, and **`pedalboard` `48kHz` Sound Design** with **0 bytes written to `C:\`**.

---

## 1. Portable `D:\` Environment & Headless Cycles `OPTIX` GPU Guard

Blender (`D:\NFL AI\tools\blender\blender-4.2.8-windows-x64\blender.exe`, fallback `D:\NFL AI\tools\bin\blender\blender.exe`) stores `compute_device_type = 'OPTIX'` in `userpref.blend`, **not** inside scene `.blend` files. Launching `blender.exe -b scene.blend -a` without `-P` silently falls back to CPU (`~59s/frame` vs `~0.92s/frame` on RTX 3050).

1. **Mandatory Portable Env Vars (`%APPDATA%\Blender Foundation` MUST stay absent)**:
   ```powershell
   $env:TEMP = "D:\NFL AI\cache\blender_env\tmp"; $env:TMP = "D:\NFL AI\cache\blender_env\tmp"; $env:TMPDIR = "D:\NFL AI\cache\blender_env\tmp"
   $env:BLENDER_USER_CONFIG = "D:\NFL AI\cache\blender_env\config"
   $env:BLENDER_USER_SCRIPTS = "D:\NFL AI\cache\blender_env\scripts"
   $env:BLENDER_USER_DATAFILES = "D:\NFL AI\cache\blender_env\datafiles"
   ```
2. **Always Force `OPTIX` + Single `ViewLayer` via `-P` Script**:
   - In every headless render script, explicitly enable `prefs.addons['cycles'].preferences.compute_device_type = 'OPTIX'`, activate only CUDA/OptiX GPU devices, call `bpy.ops.wm.save_userpref()`, and render inside `-P` (`bpy.ops.render.render(animation=True)`).
   - Keep **1 `ViewLayer` only** (`samples = 24–32` + OptiX denoiser). Never render 3D floating text cards in Blender; export 2D screen coordinates (`v75_screen_anchors_*.json`) to the 4K HTML/Canvas HUD (`2x` render speedup + sub-pixel typography).
   - On Windows PowerShell, avoid nested quotes in `python -c`; pass CLI flags or pipe single-quoted here-strings (`@' ... '@ | python -`).
3. **Blender 4.2 Compositor & Live Tracking Gotchas**:
   - **Premultiplied Holdout (`0%` Color Spill)**: Cycles `film_transparent = True` outputs premultiplied RGBA. Always multiply turf AR overlays by `(1 - fg_matte)` using `CompositorNodeSetAlpha` with `mode = 'APPLY'` (NEVER `'REPLACE_ALPHA'`, which leaves non-zero RGB and bleeds color onto players inside green zones or foot rings).
   - **Rec.709 Broadcast Fidelity & Sockets**: When compositing pre-graded broadcast video plates in Blender Compositor, set `scene.view_settings.view_transform = 'Standard'` (not `'AgX'`). On `CompositorNodeValToRGB`, link `outputs[0]` (`"Image"`), not `"Color"`.
   - **Fast Crisp Emission-AR Path**: Enable `scene.render.compositor_device = 'GPU'` and `scene.render.use_persistent_data = True`. For shadeless emission/alpha telestrator graphics (0 GI bounces), set `scene.cycles.use_denoising = False` (`samples = 10–12`, `diffuse_bounces = 0`, `glossy_bounces = 0`) for 2.5–3x faster renders and sharper thin vector rings/arrows; reuse bit-identical static freeze-hold frames.
   - **Zero-Swap Pocket Tracking Gate**: In congested pocket/trench traffic, cap MaskRCNN nearest-instance snapping at `<= 28px` (720p source) with dense seed knots across crossing maneuvers, and audit a **consecutive multi-frame live strip** (not just isolated keyframes) before signing off tracked foot rings or pass-arc release origins.

---

## 2. Three-Beat V7.5 Visual Architecture (`tools/blender_v75_cinema_parallax.py`)

### 2.1 Plate Grading & Full-Body 22-Player Holdout Matte
- **Bug-Free Cinema Plate**: Aspect-preserving `>= 21.5%` 16:9 top-crop (`0%` FOX/CBS scorebug bleed) -> trilinear `assets/luts/nfl_films_broadcast_33.cube` -> FidelityFX CAS micro-contrast + peripheral stadium vignette.
- **Zero-Bleed Turf Graphics**: Fuse `MaskRCNN_ResNet50_FPN_V2` (`0.35` + `0.22` dual-threshold) + non-turf HSV chroma refinement + `cv2.DISOpticalFlow` temporal smoothing into full-body foreground mattes (`fg_fullbody_%04d.png`). Composite all 3D turf rings, curved velocity vapor trails, QB pocket countdown arcs, and shockwave ripples **strictly underneath the full-body matte** (`0%` lines crossing jerseys/helmets, `0` dark matte fringes).

### 2.2 Beat 1 (`0.0s–4.5s`): Pre-Snap Spotlight Hold -> Live AR Telemetry
- **Pre-Snap Hold (`Frames 1..24`)**: Brief `0.8s` tactical hold spotlighting key playmakers before snap motion begins.
- **Live AR (`Frames 25..135`)**: Perspective-foreshortened turf rings + rush velocity vapor trail + shrinking QB blind-side pocket arc + blocker assignment/whiff state transition.

### 2.3 Beat 2 (`4.5s–10.0s`): Real-Player 3D Freeze Parallax on Clean Stadium Turf
- **NEVER render synthetic CG chess pawns or black outer space.**
- **100% Ghost-Free Turf Reconstruction**: Warp `35–40` neighboring broadcast frames onto the freeze anchor via chained LK-optical-flow + RANSAC homography and take the per-pixel **non-player temporal median** (`clean_turf_plate.png`), extending out-of-frame parallax margins seamlessly (`clean_turf_extended.png`).
- **Seam-Free 3D Depth Planes (`Z = 0` Cleat Grounding)**:
  - Isolate non-overlapping focal players (e.g., blitzing LB, QB, chipping RB) onto individual upright alpha planes anchored accurately at cleat contact `Z = 0`.
  - **Unified Trench Rule**: Group overlapping O-Line/D-Line scrums onto **one unified depth plane** so the `~15°` Bezier camera parallax orbit (`f/2.6` shallow DoF + `1 - Facing` rim spotlighting over `50%` dimmed turf) never exposes rectangular scissor seams inside player piles.

### 2.4 Beat 3 (`10.0s–15.0s`): `1.62x` Optical Camera Punch-In + `0.38x` RIFE Slow-Mo
- Animate camera focal length & principal-point shift (`1.00x -> 1.62x`) onto the exact turnover/impact point, paired with `Practical-RIFE` CUDA `0.38x` optical-flow slow-motion locked to the impact frame.
- Trigger razor-thin concentric turf ripples (`minor_radius <= 0.015 yd`) **strictly underneath full-body player mattes**, decaying smoothly to `0.0` alpha within `~1.0s`, then ease zoom out (`1.15x`) onto the recovery playmaker.

---

## 3. 4K Vector Smoked-Glass Headshot HUD (`tools/v75_prime_vision_hud.py`)

1. Ingest `v75_screen_anchors_*.json` into `v7_motion_studio/hud_stage_v75.html` and capture deterministic `1920x1080 @ 30fps` `png rgba` (`v75_hud_overlay_rgba.mov`) via local Chrome (`--browser-executable="C:\Program Files\Google\Chrome\Application\chrome.exe"`).
2. **Anti-Clutter Layout Rules**:
   - **Beat 1 & 3**: Smoked-glass pills (`backdrop-filter: blur(14px)`) with **circular real player headshots**, live MPH/EPA/pocket bars, tapered SVG shoulder leader lines, and 2D AABB collision repulsion (`0` overlaps).
   - **Beat 2 Parallax**: Dock telemetry cards along the top peripheral header (`y = 108..204`), keeping the center 3D turf diorama (`x = 360..1560, y = 220..830`) **`100%` unobstructed**.
   - **Y-Band Discipline**: Kinetic Vietnamese subtitles inside `y = 894..948` (suppressed during the Golden Breath impact window) with `>= 24px` clean separation above the Next-Gen Scorebug (`y = 975..1051`).

---

## 4. Pure-Gemini `vi-VN` TTS, Zero-Pumping Cinema Bed & NVENC Mux (`tools/v75_cinema_audio_and_mux.py`)

1. **Cohesive Pure-Vietnamese Google Gemini TTS (`0%` Vietlish / `0.0 st` PitchShift)**:
   - Synthesize via `google.genai` (`models/gemini-3.8-flash-tts` or `models/gemini-2.5-flash-preview-tts`, `allow_fallback=False`, `SpeechConfig(language_code="vi-VN")`) using idiomatic Vietnamese NFL prose (`0` hyphenated Franken-phonetics, `0` English stage-direction prompt prefixes, `0` soccer calques).
   - Generate all clauses in **one single cohesive paragraph take** (`cohesive_full_take_48k.wav`) and slice at natural acoustic pauses (`0.0 st` PitchShift — never warp vocal formants); sync HUD kinetic subtitle anchors directly to measured clause durations, enforcing **`max_abs == 0.0` vocal silence during the Golden Breath impact window**.
2. **3-Layer Zero-Pumping Music Bed + `pedalboard` Foley (`src/spectral_unmasking_ducking.py`)**:
   - Never stack broadband `voice_activity` multipliers or `35ms` guillotine fades. Process `stem_a2_bgm_steady_48k.wav` through `ZeroPumpingSpectralDucker`: (L1) `650ms` zero-phase RMS bed leveler + `3:1` comp; (L2) `min_bridge_gap_sec = 2.00s` phrase-bridged macro envelope (`0.000 dB` dip across `< 2.0s` pauses; `+3.0..+3.5 dB` Golden Breath bloom via `>= 450ms` $C^2$ raised-cosine S-curves); (L3) 32-band `2048/1536` STFT pocket carving `-4.5..-5.5 dB` strictly in `280–3,600 Hz` while leaving `< 170 Hz` & `> 5,200 Hz` untouched.
   - Layer bespoke `48kHz` impact chop, pad crunch, sub-drop, and Blumlein stereo (`L != R`, `min_0p5s_window_phase_corr >= +0.85`) stadium roar at **`-16.0 ± 0.5 LUFS`**, **`TP <= -1.5 dBTP`**, speech-band (`200–4,000 Hz`) SNR **`[+15.0, +21.5] dB`**.
3. **Strict Grain-Before-HUD Mux & Showcase Cache-Busting**:
   - Apply highlight halation + **35mm film grain (`noise=alls=3:allf=t+u`) strictly to `v75_parallax_base_15s.mp4` BEFORE alpha-compositing `v75_hud_overlay_rgba.mov`** (`h264_nvenc -preset p5 -cq 16 -pix_fmt yuv420p`).
   - Append fresh `?v=<tag>` query strings to HTML showcase `<video>`/`<source>` URLs and keep legacy archive comparison `<video>` elements hard-locked `muted`.

---

## 5. Mandatory Verification Checklist

1. **Visual Frame Audit (`read_file`)**: Inspect Beat-1 AR, Beat-2 Parallax (`0` pawns, `0` turf ghosts, `0` trench cutout seams), Beat-3 `1.62x` impact (`0` rings over jerseys), and `2.2x` comparison loupes.
2. **Multimodal Ear-Check & Hard Acoustic Gates**: Listen via `read_file` to **both** `stem_a2_bgm_steady_48k.wav` and `hightower_v75_cinema_48k.wav`; verify BGM speech `400ms` RMS std `<= 1.20 dB`, speech-span BGM range `<= 2.60 dB`, Golden Breath swell `<= +3.80 dB`, post-AAC `-16.0 ± 0.5 LUFS`, `4x` TP `<= -1.5 dBTP`, `0.0` Golden Breath vocal bleed, and `FasterWhisper` `autodetect_language == "vi"` (`prob >= 0.95`, `0` English words, `100%` word recall).
3. **Containment Guard**: Confirm `Test-Path "$env:APPDATA\Blender Foundation"` is `False` and `.agents/scripts/stop_cache_guard.py` returns `{"decision": "allow"}`.
