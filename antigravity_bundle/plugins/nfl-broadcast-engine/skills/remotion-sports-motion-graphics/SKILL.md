---
name: remotion-sports-motion-graphics
description: >-
  Operates Remotion 4.x Broadcast Motion Studio (D:\NFL AI\remotion_studio\) and the CapCut Pro 4-Pane Draft Gate: 6 anti-spoiler 16:9 3D plates, 9:16 VerticalTeaserShort, 74-sequence DocumentaryDraftTimeline.tsx, and output/remotion_draft_preview.html.
---

# Remotion 4.x Sports Motion Studio & CapCut 4-Pane Draft Gate (V6.2 Engine 2)

Production runbook for **Engine 2 (`D:\NFL AI\remotion_studio\`)** and the **CapCut Desktop Pro 4-Pane NLE Draft Gate**, delivering `1920x1080 @ 30fps` 3D motion plates, `1080x1920 @ 30fps` `9:16` Shorts, decluttered `74`-sequence live NLE scrubbing, and zero-blind-render draft inspection with **0 bytes written to `C:\`**.

---

## 1. V6.2 Hybrid Role & Mandatory CapCut Draft-First Gate

Never Chromium-scrape the full `3,600.0s` (`108,000`-frame) master documentary, and never launch a blind 1-hour NVENC encode before Draft sign-off:

| Workflow Target | Composition / Tool | Role in V6.2 Pipeline |
| :--- | :--- | :--- |
| **CapCut Pro 4-Pane Draft Gate** | `tools/build_remotion_draft_preview.py` -> `output/remotion_draft_preview.html` + `DocumentaryDraftTimeline` (`108,000` frames, instant scrubbing) | **MANDATORY FIRST STEP**: Compiles 6-track EDL (`draft_timeline_edl.json`), sets `draft_review_manifest.json` `"awaiting_user_approval": true` (enforced by `.agents/scripts/pre_tool_render_guard.py`), and exposes 1x–32x magnetic timeline, V4/V6 slider, & `2.4x` ankle loupe |
| **6 Master 16:9 3D Plates** | `HeadToHead{Pre,In,Post}Game`, `WinProbMiracle998`, `HistoricalAutopsy93Snaps`, `PlayerSpotlightLoop` (`240` frames = `8.0s` each) | Pre-rendered via local Chrome into `cache/remotion_plates/*.mp4`; streamed at **`>= 60 FPS`** by `VisualAssetComposer` (`FastFootageStream`) and referenced unbaked on `V2` in `output/super_bowl_li_v6_unbaked.otio` |
| **Pro-Edit Showcase Clips** | `FootHaloDraftPreview` (`360` frames = `12.0s`) + `v6_upgraded_draft_15s.mp4` | Fast `12–15s` preview renders verifying `SAM2`+`PnLCalib` under-boot foot-halos, `Practical-RIFE` `0.55x` slow-mo, and J/L-cut badges in seconds |
| **9:16 Discovery Short** | `VerticalTeaserShort` (`870` frames = `29.0s`, `1080x1920`) | Standalone vertical YouTube Short (`output/super_bowl_li_teaser_short_9x16.mp4`, `-15.5 LUFS`, `0%` source audio bleed) |

---

## 2. Strict `D:\` Containment & Zero-Download Local Chrome Policy

Keep `npm`, Remotion, and Puppeteer 100% off `C:\` and reuse the pre-installed system Chrome binary (`C:\Program Files\Google\Chrome\Application\chrome.exe`):

```powershell
$env:TEMP = "D:\NFL AI\cache\remotion_tmp"; $env:TMP = "D:\NFL AI\cache\remotion_tmp"; $env:TMPDIR = "D:\NFL AI\cache\remotion_tmp"
$env:npm_config_cache = "D:\NFL AI\cache\npm"; $env:XDG_CACHE_HOME = "D:\NFL AI\cache\xdg"
$env:PUPPETEER_CACHE_DIR = "D:\NFL AI\cache\browsers"
```

Pin local Chrome in **both** `remotion_studio/remotion.config.ts` (`Config.setBrowserExecutable('C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe')`) and every `npx remotion` CLI call (`--browser-executable="C:\Program Files\Google\Chrome\Application\chrome.exe"`). Stage static images inside `remotion_studio/public/{headshots,action,editorial,draft}/` via `staticFile(...)`, and drive all motion deterministically from `useCurrentFrame()` + `spring()` / clamped `interpolate()`.

---

## 3. Decluttered `74`-Sequence `DocumentaryDraftTimeline.tsx` & CapCut 4-Pane Shell

### 3.1 Clean `74`-Sequence Remotion Studio Tree (`src/components/DocumentaryDraftTimeline.tsx`)
Instead of flooding Remotion Studio's timeline sidebar with hundreds of redundant track wrappers, `DocumentaryDraftTimeline.tsx` mounts **exact `74` high-signal `<Sequence layout="none">` rows** across `108,000` frames (`60:00 @ 30fps`):
1. **`13` Chapter Master Sequences** (`🎬 Ch01..Ch13` with act/telemetry context)
2. **`37` Active Pro-Edit Foot-Halo + RIFE Sequences** (`🎯` neural Faster-RCNN/SAM2 cleat-anchored replays, suppressing non-turf/ceremonial cues)
3. **`24` Remotion 3D Motion Plate Sequences** (`🧊` live-mounted `HeadToHeadPlate`, `WinProbMiraclePlate`, `HistoricalAutopsyPlate`, and `PlayerSpotlightPlate` instances)

Launch interactive live scrubbing on `D:\` via:
```powershell
powershell -ExecutionPolicy Bypass -File "D:\NFL AI\tools\launch_remotion_draft_studio.ps1"
```

### 3.2 CapCut Desktop Pro 4-Pane Draft Preview (`tools/build_remotion_draft_preview.py`)
Running `python "D:\NFL AI\tools\build_remotion_draft_preview.py"` builds `output/remotion_draft_preview.html` using Progressive Disclosure:
- **Top `48px` Studio Bar**: Switches cleanly between `🎬 Bàn Dựng Timeline`, `🔬 Đối Chiếu Trước/Sau & Bằng Chứng V6` (V4 vs. V6 slider + `SAM2`/`RIFE` proofs), and `📦 Xuất Hậu Kỳ (.OTIO / .SRT / Remotion Studio)`.
- **Upper 3-Pane Row (`grid-cols-12`)**: Hotspots & 13-Chapter Bin (`col-span-3`), `16:9` Player Monitor with `2.4x` Ankle Occlusion Loupe (`col-span-6`), and Deep Pro-Edit Inspector (`🎯 Hình & CV` | `🔊 Âm & J/L-Cut` | `🏈 Dữ Liệu NFL`, `col-span-3`).
- **Bottom Magnetic Multi-Track Dock**: 60-minute mini-map + `1x..32x` smooth zoom (`16x` default at `2300s / 38:20` Hightower strip-sack), synchronized `T1`/`V3`/`V2`/`V1`/`A1`/`A2-A3` lanes, `width >= 54px` anti-clutter label rule, and SVG waveforms.
- **`PreToolUse` Render Lock**: Writes `"awaiting_user_approval": true` in `cache/remotion_draft/draft_review_manifest.json` so `.agents/scripts/pre_tool_render_guard.py` blocks accidental 1-hour renders until user sign-off.

---

## 4. `1920x1080` Y-Band Safe Zone & 6 Anti-Spoiler Master Plates

### 4.1 Non-Negotiable `1920x1080` Canvas Segregation
Every 16:9 Remotion plate restricts cards, portraits, SVG curves, and typography strictly inside **`x = 120..1800, y = 100..855`**:
- **`y = 0..95`**: Clean dark studio perimeter for Top Title Banner (`y = 30..75`).
- **`x = 120..1800, y = 100..855`**: Active 3D perspective stage (`perspective(1200px)`).
- **`y = 860..965`**: Clean dark backdrop protecting bottom yard numerals (`y = 895`) & Vietnamese subtitles (`y = 880..960`).
- **`y = 960..1080`**: `>= 15px` buffer (`960..975`) + `BroadcastScorebugHUD` (`y = 975..1051`).

### 4.2 Canonical 6 Master Plates (`cache/remotion_plates/*.mp4` & `.otio` Track `V2`)

| Plate File (`1920x1080 @ 30fps`, `8.0s`) | Composition ID & Act Gate | Anti-Spoiler & Visual Contract |
| :--- | :--- | :--- |
| `head_to_head_pre_game.mp4` | `HeadToHeadPreGame` (`act_idx <= 3` / `ch_idx <= 3`) | **`pre_game` ONLY**: 2016 regular-season stats (`3,554 YDS` vs `4,944 YDS`). Zero `466 YDS`, `28-3`, or `34-28`! |
| `head_to_head_in_game.mp4` | `HeadToHeadInGame` (`4 <= act_idx <= 6`, `ch_idx < 12`) | **`in_game` ONLY**: Live momentum & deficit pressure meters; zero `34-28` or `FINAL` spoiler! |
| `head_to_head_post_game.mp4` | `HeadToHeadPostGame` (`act_idx >= 7` or `ch_idx >= 12`) | **`post_game` unlock**: `34-28 OT`, `Brady 43/62 • 466 YDS • SB MVP`, `93` snaps. |
| `win_prob_miracle_998.mp4` | `WinProbMiracle998` (`act_idx >= 7` ONLY; `0` leaks in Acts 1–5) | Animated SVG Win-Prob curve (`50%` -> ATL `99.8%` at `Q3 8:31` -> NE `100%` OT). |
| `historical_autopsy_93snaps.mp4` | `HistoricalAutopsy93Snaps` (`act7_ch13_cue002` post-game autopsy) | Exhaustion dashboard: `93 vs 46` snaps, `40:31 vs 19:29` TOP, `37` first downs. |
| `player_spotlight_loop.mp4` | `PlayerSpotlightLoop` (Single-player `player_dossier` cues) | 3D glassmorphic studio light beams & tactical gridlines behind dossier cards. |

---

## 5. `9:16` Vertical Short & Verification Commands

`VerticalTeaserShort` renders `output/super_bowl_li_teaser_short_9x16.mp4` (`1080x1920 @ 30fps`, `29.0s`, 4 beats: `"28-3"` hook -> All-22 Bezier vectors -> `99.8%` cliff dive -> 60-minute CTA) muxed with studio Vietnamese TTS + ducked BGM/SFX at **`-15.5 LUFS`**, `TP <= -1.5 dBFS`, and `0.0%` raw broadcast audio bleed.

```powershell
$env:TEMP="D:\NFL AI\cache\remotion_tmp"; $env:TMP="D:\NFL AI\cache\remotion_tmp"; $env:TMPDIR="D:\NFL AI\cache\remotion_tmp"
$env:npm_config_cache="D:\NFL AI\cache\npm"; $env:XDG_CACHE_HOME="D:\NFL AI\cache\xdg"; $env:PUPPETEER_CACHE_DIR="D:\NFL AI\cache\browsers"

# 1. Verify all 6 16:9 plates + 9:16 Short + zero C:\ cache leakage
python "D:\NFL AI\tools\render_remotion_plates.py" --verify

# 2. Rebuild / refresh CapCut Desktop Pro 4-Pane Draft & 74-sequence timeline data (never touches 1-hour MP4)
python "D:\NFL AI\tools\build_remotion_draft_preview.py"
```

Inspect sample frames (`read_file`) to confirm crisp Vietnamese UTF-8 diacritics, strict `x=120..1800, y=100..855` bounds, `74` clean sequences in `DocumentaryDraftTimeline.tsx`, and `0` anti-spoiler violations.
