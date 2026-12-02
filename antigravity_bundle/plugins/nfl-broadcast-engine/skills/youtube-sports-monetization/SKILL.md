---
name: youtube-sports-monetization
description: >-
  YouTube Partner Program (YPP 2025/2026) monetization compliance, Transformative Fair Use (17 U.S.C. § 107), Content ID defense-by-design, Synthetic Media Disclosure (containsSyntheticMedia), and Advertiser-Friendly ($) green-icon audit runbook for NFL and sports documentary channels. Use when validating zero broadcast audio bleed, <= 5.5s clip burst caps, >= 75% transformative visual/commentary density, YPP Reused/Inauthentic Content compliance, BGM license provenance, AI/synthetic disclosures, or running tools/audit_youtube_monetization.py before upload.
---

# YouTube Sports Monetization & YPP Shield (2025/2026 Compliance)

Policy-hardened runbook guaranteeing genuine **Transformative Fair Use**, **Content ID safety**, **YPP Reused & Inauthentic Content eligibility**, **Synthetic Media transparency**, and **Advertiser-Friendly (`$` Green Icon)** monetization across `D:\NFL AI\`.

> [!IMPORTANT]
> **Fair Use (17 U.S.C. § 107) ≠ Automatic YPP Monetization.**
> Fair Use is a statutory copyright defense against infringement claims; the YouTube Partner Program (YPP) is a private monetization agreement. YouTube reviewers do **not** accept description-box "Fair Use disclaimers" alone — they ask whether a viewer sees unmistakable, transformative original commentary and visual authorship. Compliance must be engineered directly into audio, visuals, pacing, and metadata.

---

## 1. Transformative Fair Use & Content ID Defense-by-Design (Gates 01–05)

Audio fingerprinting triggers instant Content ID claims far faster than short visual clips. Defeat Content ID claims cleanly through genuine transformation:

1. **Zero Broadcast Audio Bleed (`gate_01_source_audio_zero_bleed`)**
   - **Rule**: `0.0%` of raw FOX/CBS/NBC/NFL broadcast audio may enter the master timeline.
   - **Enforcement**: Strip audio during ingestion/cutting (`ffmpeg -an` inside `tools/smart_footage_cutter.py`) and read video frames exclusively (`cv2.VideoCapture` via `FastFootageStream`). Replace 100% of audio with original multi-voice Vietnamese commentary (`Fenrir`, `Charon`, `Puck`), verified royalty-free/procedural BGM, and stadium SFX.
2. **Continuous Live Clip Burst Cap `<= 5.5s` (`gate_02_clip_burst_fair_use_cap`)**
   - **Rule**: Never play uninterrupted `1.0x` broadcast action for more than `5.5s` (`6.0s` hard cap).
   - **Enforcement**: `ShotBoundaryAnalyzer` + `climax_live_burst` bound every `1.0x` live burst (`beat_phase=1`) to `<= 5.5s` before transitioning into `0.55x` slow-motion Telestrator vector isolation (`beat_phase=2`), 2D All-22 chalkboard schematics, or statistical dashboards.
3. **Transformative Value Ratio `>= 75%` (`gate_03_transformative_value_ratio`)**
   - **Rule**: At least **`75%`** of the `3,600.0s` runtime must feature original analytical synthesis rather than raw unmodified highlights.
   - **Enforcement**: Combine All-22 22-player tactical simulations, Cubic Bezier Telestrator overlays, Cinema split-stage editorial plates, progressive anti-spoiler player dossiers, Win-Probability/Drive charts, and ~8,000 words of analytical play-by-play commentary (`SceneCue` timeline).
4. **Network Bug & Scorebug Safe-Crop Hygiene (`gate_04_network_bug_crop_hygiene`)**
   - **Rule**: Remove third-party broadcast scorebugs, corner watermarks, and bottom tickers across all footage viewports.
   - **Enforcement**: `_apply_broadcast_safe_crop` (`src/visual_assets.py`) strips **`12.5%` top**, `1.5%` bottom, and `7.0%` left/right margins before placing footage inside the `1536x844` Analytical Chassis or `854x480` PiP frame above our original `BroadcastScorebugHUD`.
5. **BGM Royalty-Free Provenance Ledger (`gate_05_bgm_license_provenance`)**
   - **Rule**: Every music bed must carry verifiable Content-ID-free / procedural provenance.
   - **Enforcement**: Record SHA-256 checksums, duration, source provenance, and procedural fallback status for all 5 mood tracks (`suspense.mp3`, `despair.mp3`, `comeback.mp3`, `climax.mp3`, `celebration.mp3`) inside `D:\NFL AI\assets\audio\bgm\bgm_license_manifest.json`.

---

## 2. YPP "Reused Content" & "Inauthentic / Repetitive Content" (2025/2026 Rules, Gates 06–08)

YouTube's updated **Inauthentic Content** policy (evolving from "Repetitious Content") targets mass-produced templates, robotic TTS over scraped articles, and static slideshows.

| Policy Risk | Rejection Trigger | NFL AI Pipeline Compliance Mechanism |
| :--- | :--- | :--- |
| **Reused Content** | Highlight compilations with sparse reaction or silent gaps; reading box scores over unmodified broadcast clips. | `>= 75%` transformative visual/analytical density; play-by-play tactical script pausing/slowing action to explain formations, B-gap blitzes, and Win Probability swings. |
| **Inauthentic / Repetitive Content** | Identical slide templates, looped stock clips, frozen frames, or monotone single-voice TTS reading templated copy. | Rotate **5 distinct visual modalities** (`climax_live_burst`, `tactical_chalkboard`, `quote_slate`, `statistical_dashboard`, `player_dossier`); enforce **`0` freeze frames `> 3.0s`** (`qc_inspector.py`); vary vocabulary and game telemetry across ~198–200 cues (`gate_06_anti_repetitive_editorial_depth`). |
| **Vocal Naturalness & Pacing** | Robotic pitch drift, harsh speed-stretching (`atempo > 1.2x`), dead-air silence `> 1.0s`, or severe loudness jumps. | 3-voice broadcaster cast (`Fenrir`/`Charon`/`Puck`), **2-pass linear `loudnorm`** keeping **inter-cue `LUFS std <= 0.40 LU`**, `max atempo <= 1.05x`, `speech_density` in `70%..92%`, `0` silence gaps `> 1.0s` (`gate_07_vocal_naturalness_and_pacing`). |
| **Loudness & Mono-Safe Delivery** | Over-compressed clipping (`TP > -1.0 dBFS`), severe YouTube `-14 LUFS` turn-down, or out-of-phase stereo cancellation. | Deliver integrated **`-16.0` to `-14.0 LUFS`** (target `-16.0 ± 1.0 LUFS`), **`True Peak <= -1.5 dBFS`**, and positive stereo phase correlation `> 0.0` (`gate_08_youtube_loudness_and_true_peak`). |

---

## 3. Synthetic Media Disclosure (`containsSyntheticMedia`) Decision Matrix (Gate 09)

YouTube Data API v3 (`status.containsSyntheticMedia`) and Studio's **Altered or Synthetic Content** toggle depend strictly on whether realistic media could mislead viewers into mistaking synthetic depictions for real events or people:

| Element in Cut | Disclosure Required (`containsSyntheticMedia`)? | Policy Rationale & Action |
| :--- | :--- | :--- |
| **`omni_transitions` AI realistic video morphs** bridging real stadium/player frames (or photorealistic AI athlete reenactments) | **`true`** (Required) | Realistic altered/synthetic video of real-world people/places/events must set `containsSyntheticMedia: true` AND include a clear bilingual disclosure in the video description. |
| **2D All-22 Chalkboard diagrams, Telestrator Bezier arrows, Win-Probability charts, custom thumbnails** | **`false`** (Not required) | Clearly stylized/illustrative editorial graphics and color-graded motion graphics are exempt from synthetic-realism disclosure. |
| **Original Vietnamese studio TTS commentary (`Fenrir`/`Charon`/`Puck`)** (not impersonating real NFL players/coaches) | **`false`** (Not required) | Original voiceover / translation narration is production assistance; **never** deepfake a real coach's or player's voice in press quotes. |
| **Fabricated injuries, fake quotes, or fake game outcomes presented as real** | **PROHIBITED** | Violates Misinformation & Advertiser-Friendly policies even if disclosed. Strictly enforce factual historical telemetry. |

---

## 4. Advertiser-Friendly (`$` Green Icon) Metadata & Delivery Gates (Gates 10–12)

1. **Safe Sports Lexicon (`gate_10_advertiser_friendly_lexicon`)**
   - **Normal NFL Gameplay Allowed (`$` Green)**: Standard tackles, sacks, interceptions, and non-graphic sports analysis are fully advertiser-friendly.
   - **Hard Exclusions (Avoid `$` Yellow / Limited Ads)**:
     - Zero graphic blood/gore or sensationalized catastrophic-injury framing in titles, thumbnails, or the opening `30s`.
     - Zero unsanctioned fan/sideline brawls highlighted as focal entertainment.
     - Zero sportsbook links, betting promos, odds-affiliate CTAs, or gambling tutorials (`Win Probability %` analytics only).
     - Zero profanity in titles, thumbnails, tags, or opening `30s`; avoid deceptive ALL-CAPS clickbait.
2. **Metadata, SEO & Kids Flag (`gate_11_metadata_seo_and_chapters`)**
   - Set **`selfDeclaredMadeForKids: false`** (`made_for_kids: false`) — sports documentaries target general audiences; Made-for-Kids disables personalized ads, comments, and end screens.
   - Include **`>= 10` valid `00:00` YouTube chapter timestamps** (all 13 documentary chapters), transparent Section 107 educational/tactical framing (never relying on boilerplate disclaimers alone), and a custom `< 2.0 MB` `1280x720` JPEG thumbnail (`output/super_bowl_li_thumbnail_1280x720.jpg`).
   - Pair longform uploads with a `9:16` teaser Short (`output/super_bowl_li_teaser_short_9x16.mp4`) linking back to the 1-hour documentary to build monetized watch hours.
3. **Technical Stream Delivery (`gate_12_technical_stream_delivery`)**
   - Verify `1920x1080` progressive (`yuv420p`), `30fps` (or `60fps`), H.264 High/Main VBR **`>= 5 Mbps`**, `48 kHz` stereo AAC, and `moov` faststart container integrity.

---

## 5. Mandatory 12-Gate Automated Audit Before Upload

Before invoking `youtube-auto-uploader` MCP (`cache/postprod_sync/youtube_upload_bundle.json`), run the 12-gate auditor with strict `D:\` containment and require **`12/12 PASS`**:

```powershell
$env:TEMP = "D:\NFL AI\cache\temp"; $env:TMP = "D:\NFL AI\cache\temp"; $env:TMPDIR = "D:\NFL AI\cache\temp"
python "D:\NFL AI\tools\audit_youtube_monetization.py"
```

Expected output artifact: `D:\NFL AI\output\youtube_monetization_report.json` with all 12 gates reporting `PASS`:
- `gate_01_source_audio_zero_bleed`
- `gate_02_clip_burst_fair_use_cap`
- `gate_03_transformative_value_ratio`
- `gate_04_network_bug_crop_hygiene`
- `gate_05_bgm_license_provenance`
- `gate_06_anti_repetitive_editorial_depth`
- `gate_07_vocal_naturalness_and_pacing`
- `gate_08_youtube_loudness_and_true_peak`
- `gate_09_synthetic_media_disclosure_policy`
- `gate_10_advertiser_friendly_lexicon`
- `gate_11_metadata_seo_and_chapters`
- `gate_12_technical_stream_delivery`

*(Use `--dry-run` or `--self-test` during rapid pre-flight iteration into `D:\NFL AI\test_tmp\`, and default `privacy_status` to `"unlisted"` or `"private"` until human review signs off on the green `$` check in YouTube Studio.)*
