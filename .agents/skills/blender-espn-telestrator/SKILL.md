---
name: blender-espn-telestrator
description: >-
  Builds ESPN / Viz Libero-style 6-effect NFL broadcast Telestrator breakdowns on D:\NFL AI
  using CUDA MaskRCNN_ResNet50_FPN_V2 auto-matting, yardline homography pan tracking, and
  headless Blender 4.2.8 LTS (Cycles OPTIX + GPU Compositor). Use when creating or customizing
  tracked turf foot-halos, QB red/green vision cones, green landing zones with curved route
  arrows, 3D airborne pass trajectory arcs, or B&W freeze-frame player spotlights.
---

# Blender 4.2 ESPN Broadcast Telestrator Runbook

Reusable workflow based on [blender_espn_telestrator_demo.py](../../../tools/blender_espn_telestrator_demo.py) for generating all 6 broadcast Telestrator effects with `0` manual rotoscoping and `0` bytes leaked to `C:\`.

## 1. Strict `D:\` Containment & Portable Blender Binary
- Resolve Blender from `D:\NFL AI\tools\blender\blender-4.2.8-windows-x64\blender.exe` (fallback `tools\bin\blender\blender.exe`).
- Pin `TEMP`, `TMP`, `TMPDIR`, `TORCH_HOME`, `BLENDER_USER_RESOURCES`, `BLENDER_USER_CONFIG`, `BLENDER_USER_SCRIPTS`, `BLENDER_USER_DATAFILES`, `CUDA_CACHE_PATH`, and `OPTIX_CACHE_PATH` inside `D:\NFL AI\cache\`. Confirm `Test-Path "$env:APPDATA\Blender Foundation"` stays `False`.

## 2. Two-ViewLayer Architecture (`TurfAR` vs `AirAR`)
1. **`TurfAR` ViewLayer (Occluded Strictly Under Players)**:
   - Perspective-calibrated press-box camera (`Z = 0` turf plane, exact ray-plane `px_to_world_z` mapping).
   - Objects: concentric double foot-halos (`vy - 16px` cleat centering), emerald landing zone ellipse, curved white route arrow with dark outline.
   - Compositor occlusion: feed `(1 - fg_matte) * white_yardline_preserve` into `CompositorNodeSetAlpha(mode='APPLY')` BEFORE `CompositorNodeAlphaOver(use_premultiply=False)`. Never use `REPLACE_ALPHA` on premultiplied Cycles output.
   - On `CompositorNodeValToRGB`, always link `outputs[0]` (`"Image"`), not `"Color"`.
2. **`AirAR` ViewLayer (Above Field + Broadcast Bloom)**:
   - Objects: 3D translucent gradient QB vision cones (red look-off, green read) anchored at QB helmet (`z = 1.75 yd`), and 3D `NURBS` pass trajectory arc with custom `taper_object` + animated `bevel_factor_end` + chained homography camera-pan lock.
   - Apply `CompositorNodeGlare(glare_type='FOG_GLOW')` on `AirAR`.
3. **Selective B&W Freeze-Frame Spotlight (Blender Compositor)**:
   - Set `scene.view_settings.view_transform = 'Standard'` to preserve Rec.709 broadcast colors.
   - Drive `CompositorNodeHueSat(Saturation=0.0, Value=0.44)` via an animated `BWStrength` value node masked by `(1 - hero_matte)` (from MaskRCNN instance segmentation).
   - Keep `exclude_pts` defender subtraction tight (`max_dist <= 68px`, subtract only where `(exclude_m > 0.55) & (hero_m < 0.72)`), and include a small non-turf football keep circle at the catch hands.

## 3. Anti-ID-Swap Tracking & 2-Stage Render Workflow
1. **Scout First with Coordinate Grids**: Extract labeled source-pixel grids across the entire play (especially pocket crossing traffic and exact ball release/flight frames) before writing seeds.
2. **Tight Pocket Gating**: Use `max_dist <= 28px` (720p) for QB/congested players and verify the exact ball release frame + throwing hand before anchoring the 3D pass arc.
3. **Stage 1 — Fast 6-Effect Keyframe Gate**:
   ```powershell
   python "D:\NFL AI\tools\blender_espn_telestrator_demo.py" --prep --test-frames --samples 12
   ```
   Inspect all rendered test frames via `read_file` before committing to full rendering.
4. **Stage 2 — Fast GPU Full / Surgical Render**:
   - Enable `compositor_device = 'GPU'`, `use_persistent_data = True`, `use_denoising = False` (`samples = 10`, `0` diffuse/glossy bounces), and copy bit-identical static freeze-hold frames.
   - Use `--frame-range START END --angle angle1|angle2` for fast surgical fixes without re-running `--prep` or unaffected angles:
   ```powershell
   python "D:\NFL AI\tools\blender_espn_telestrator_demo.py" --render-blender --angle angle1 --frame-range 160 300 --samples 10 --encode
   ```

## 4. Mandatory Verification Checklist
- [ ] **Continuous Live-Motion Ring Audit**: Inspect a 12–16 frame cropped diagnostic strip across every live pocket/route segment (not only static freezes) to confirm `0` ring ID swaps onto crossing linemen/defenders.
- [ ] **Zero Color Spill Audit**: Inspect players standing on foot rings and inside the green landing zone (`0%` green/white tint over jerseys/legs).
- [ ] **Pass Arc Lock**: Confirm the 3D white arc launches from the QB's actual throwing hand, tracks the visible football through camera pan, and terminates at the catch hands without overshooting.
- [ ] **B&W Spotlight & Containment**: Confirm only spotlighted player(s) + football stay colored, watch the final MP4 via `read_file`, and verify `AppData\Roaming\Blender Foundation` is absent.
