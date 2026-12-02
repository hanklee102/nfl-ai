#!/usr/bin/env python3
"""NFL AI V9.0 — Persistent TCP `127.0.0.1:9876` Blender 4.2.8 LTS MCP Addon & Daemon.

Supports BOTH:
1. Interactive Blender 4.2 GUI Addon mode (`bpy.app.timers` main-thread command pump + 3D Viewport N-panel).
2. Headless / Background Daemon mode (`blender.exe -b --factory-startup -P nfl_blender_mcp_addon.py -- --daemon --port 9876`).

Strict `D:\\` Containment:
- `0` bytes written to `C:\\` (`TEMP`, `TMP`, `PYTHONPYCACHEPREFIX`, `BLENDER_USER_*`, `CUDA_CACHE_PATH`,
  `OPTIX_CACHE_PATH`, PolyHaven downloads, and screenshots all live under `D:\\NFL AI\\cache\\blender_mcp`).
- Acquires `D:\\NFL AI\\cache\\v85_cinema\\.gpu_heavy.lock` around Cycles `OPTIX` renders.
"""

from __future__ import annotations

bl_info = {
    "name": "NFL AI V9.0 Blender MCP Bridge",
    "author": "NFL AI Broadcast Engine (v90-blender-mcp-daemon)",
    "version": (9, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > NFL MCP",
    "description": "Persistent TCP 127.0.0.1:9876 JSON-RPC bridge for Antigravity FastMCP & V9.0 3D Stadiums",
    "category": "Interface",
}

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import queue
import socket
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

# Ensure `D:\NFL AI\tools\mcp` and `D:\NFL AI` are on sys.path before importing builder
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent
for _p in (str(_THIS_DIR), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nfl_3d_assets_builder as nfl3d  # noqa: E402

nfl3d.ensure_d_drive_env()

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("NFL_BLENDER_PORT", "9876"))
POLYHAVEN_DIR = nfl3d.POLYHAVEN_CACHE_DIR
SCREENSHOTS_DIR = nfl3d.SCREENSHOTS_DIR


# ==============================================================================
# POLYHAVEN CC0 ASSET HELPERS (`D:\NFL AI\cache\blender_mcp\polyhaven\`)
# ==============================================================================
_POLYHAVEN_HEADERS = {"User-Agent": "NFL-AI-Blender-MCP/9.0 (Windows; D-Drive-Contained)"}


def _http_get_json(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(url, headers=_POLYHAVEN_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: float = 30.0) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 256:
        return str(dest)
    req = urllib.request.Request(url, headers=_POLYHAVEN_HEADERS)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp_dest.write_bytes(data)
    tmp_dest.replace(dest)
    return str(dest)


def handle_polyhaven_categories(asset_type: str = "hdris") -> Dict[str, Any]:
    POLYHAVEN_DIR.mkdir(parents=True, exist_ok=True)
    try:
        cats = _http_get_json(f"https://api.polyhaven.com/categories/{urllib.parse.quote(asset_type)}")
        return {"ok": True, "asset_type": asset_type, "categories": cats, "cache_dir": str(POLYHAVEN_DIR)}
    except Exception as exc:
        return {"ok": False, "asset_type": asset_type, "error": str(exc), "cache_dir": str(POLYHAVEN_DIR)}


def handle_search_polyhaven_assets(
    asset_type: str = "all",
    categories: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 20,
) -> Dict[str, Any]:
    POLYHAVEN_DIR.mkdir(parents=True, exist_ok=True)
    params = {}
    if asset_type and asset_type != "all":
        params["t"] = asset_type
    if categories:
        params["c"] = categories
    qs = ("?" + urllib.parse.urlencode(params)) if params else ""
    try:
        assets = _http_get_json(f"https://api.polyhaven.com/assets{qs}")
        q_low = (query or "").strip().lower()
        matches = []
        for aid, meta in assets.items():
            if q_low and q_low not in aid.lower() and q_low not in json.dumps(meta.get("tags", [])).lower():
                continue
            matches.append(
                {
                    "asset_id": aid,
                    "name": meta.get("name", aid),
                    "type": meta.get("type"),
                    "categories": meta.get("categories", []),
                    "download_count": meta.get("download_count", 0),
                }
            )
        matches.sort(key=lambda x: int(x.get("download_count", 0)), reverse=True)
        return {"ok": True, "count": len(matches[:limit]), "assets": matches[:limit], "cache_dir": str(POLYHAVEN_DIR)}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "cache_dir": str(POLYHAVEN_DIR)}


def handle_download_polyhaven_asset(
    asset_id: str,
    asset_type: str = "hdris",
    resolution: str = "2k",
    file_format: Optional[str] = None,
    apply_to_scene: bool = True,
) -> Dict[str, Any]:
    import bpy

    target_dir = POLYHAVEN_DIR / asset_type / asset_id / resolution
    target_dir.mkdir(parents=True, exist_ok=True)
    files_meta = _http_get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(asset_id)}")

    if asset_type == "hdris":
        fmt = file_format or "hdr"
        hdri_branch = files_meta.get("hdri", {}).get(resolution, {})
        if fmt not in hdri_branch and hdri_branch:
            fmt = next(iter(hdri_branch.keys()))
        url = hdri_branch[fmt]["url"]
        local_path = _download_file(url, target_dir / f"{asset_id}_{resolution}.{fmt}")
        if apply_to_scene:
            scn = bpy.context.scene
            if scn.world is None:
                scn.world = bpy.data.worlds.new("PolyHavenWorld")
            scn.world.use_nodes = True
            wnt = scn.world.node_tree
            wnt.nodes.clear()
            n_env = wnt.nodes.new("ShaderNodeTexEnvironment")
            n_env.image = bpy.data.images.load(local_path)
            n_bg = wnt.nodes.new("ShaderNodeBackground")
            n_bg.inputs["Strength"].default_value = 1.0
            n_out = wnt.nodes.new("ShaderNodeOutputWorld")
            wnt.links.new(n_env.outputs["Color"], n_bg.inputs["Color"])
            wnt.links.new(n_bg.outputs["Background"], n_out.inputs["Surface"])
        return {"ok": True, "asset_id": asset_id, "asset_type": asset_type, "local_path": local_path}

    # PBR Textures (`Diffuse`/`nor_gl`/`Rough`)
    downloaded: Dict[str, str] = {}
    for map_key in ("Diffuse", "Rough", "nor_gl", "arm"):
        branch = files_meta.get(map_key, {}).get(resolution, {})
        if not branch:
            continue
        fmt = file_format if (file_format and file_format in branch) else ("jpg" if "jpg" in branch else next(iter(branch.keys())))
        url = branch[fmt]["url"]
        downloaded[map_key] = _download_file(url, target_dir / f"{asset_id}_{map_key}_{resolution}.{fmt}")

    mat_name = f"Mat_PolyHaven_{asset_id}"
    if apply_to_scene and downloaded:
        mat = bpy.data.materials.get(mat_name) or bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
        if "Diffuse" in downloaded:
            n_d = nt.nodes.new("ShaderNodeTexImage")
            n_d.image = bpy.data.images.load(downloaded["Diffuse"])
            nt.links.new(n_d.outputs["Color"], bsdf.inputs["Base Color"])
        if "Rough" in downloaded:
            n_r = nt.nodes.new("ShaderNodeTexImage")
            n_r.image = bpy.data.images.load(downloaded["Rough"])
            n_r.image.colorspace_settings.name = "Non-Color"
            nt.links.new(n_r.outputs["Color"], bsdf.inputs["Roughness"])
    return {
        "ok": True,
        "asset_id": asset_id,
        "asset_type": asset_type,
        "downloaded_maps": downloaded,
        "material_name": mat_name,
    }


def handle_set_texture(object_name: str, material_or_asset_id: str) -> Dict[str, Any]:
    import bpy

    obj = bpy.data.objects.get(object_name)
    if obj is None or obj.data is None or not hasattr(obj.data, "materials"):
        raise ValueError(f"Mesh object {object_name!r} not found.")
    mat = bpy.data.materials.get(material_or_asset_id) or bpy.data.materials.get(f"Mat_PolyHaven_{material_or_asset_id}")
    if mat is None:
        dl = handle_download_polyhaven_asset(material_or_asset_id, asset_type="textures", apply_to_scene=True)
        mat = bpy.data.materials.get(dl["material_name"])
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    return {"ok": True, "object_name": object_name, "assigned_material": mat.name}


# ==============================================================================
# SCENE / OBJECT / VIEWPORT SCREENSHOT / CODE EXECUTION HANDLERS
# ==============================================================================
def handle_get_scene_info() -> Dict[str, Any]:
    import bpy

    scn = bpy.context.scene
    mesh_objs = [o for o in scn.objects if o.type == "MESH"]
    total_verts = sum(len(o.data.vertices) for o in mesh_objs if o.data is not None)
    total_polys = sum(len(o.data.polygons) for o in mesh_objs if o.data is not None)
    return {
        "scene_name": scn.name,
        "blender_version": bpy.app.version_string,
        "background_mode": bool(bpy.app.background),
        "engine": scn.render.engine,
        "cycles_device": getattr(scn.cycles, "device", "UNKNOWN") if hasattr(scn, "cycles") else "N/A",
        "optix_samples": getattr(scn.cycles, "samples", 0) if hasattr(scn, "cycles") else 0,
        "view_transform": scn.view_settings.view_transform,
        "look": scn.view_settings.look,
        "compositor_device": getattr(scn.render, "compositor_device", "CPU"),
        "resolution": [scn.render.resolution_x, scn.render.resolution_y],
        "fps": scn.render.fps,
        "frame_range": [scn.frame_start, scn.frame_end],
        "frame_current": scn.frame_current,
        "active_camera": scn.camera.name if scn.camera else None,
        "object_count": len(scn.objects),
        "mesh_count": len(mesh_objs),
        "light_count": sum(1 for o in scn.objects if o.type == "LIGHT"),
        "athlete_count": sum(1 for o in scn.objects if o.parent is None and o.get("nfl_team")),
        "base_mesh_vertices": total_verts,
        "base_mesh_polygons": total_polys,
        "collections": [c.name for c in bpy.data.collections],
        "top_level_objects": [o.name for o in scn.objects if o.parent is None][:60],
    }


def handle_get_object_info(object_name: str) -> Dict[str, Any]:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view

    scn = bpy.context.scene
    obj = bpy.data.objects.get(object_name)
    if obj is None:
        raise ValueError(f"Object {object_name!r} not found in bpy.data.objects.")

    deps = bpy.context.evaluated_depsgraph_get()
    pts = nfl3d._collect_world_sample_points(obj, deps)
    world_bbox = None
    screen_bbox_px = None
    if pts:
        xs = [float(p.x) for p in pts]
        ys = [float(p.y) for p in pts]
        zs = [float(p.z) for p in pts]
        world_bbox = {
            "min": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
            "max": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
        }
        if scn.camera is not None:
            rw, rh = float(scn.render.resolution_x), float(scn.render.resolution_y)
            sxs, sys_l = [], []
            for wp in pts:
                ndc = world_to_camera_view(scn, scn.camera, wp)
                if ndc.z > 0.0:
                    sxs.append(float(ndc.x) * rw)
                    sys_l.append((1.0 - float(ndc.y)) * rh)
            if sxs:
                screen_bbox_px = [round(min(sxs), 1), round(min(sys_l), 1), round(max(sxs), 1), round(max(sys_l), 1)]

    mats = []
    if obj.data is not None and hasattr(obj.data, "materials"):
        mats = [m.name for m in obj.data.materials if m is not None]

    return {
        "name": obj.name,
        "type": obj.type,
        "location": [round(float(v), 4) for v in obj.location],
        "rotation_euler_deg": [round(float(v) * 180.0 / 3.141592653589793, 2) for v in obj.rotation_euler],
        "scale": [round(float(v), 4) for v in obj.scale],
        "children_count": len(obj.children_recursive),
        "modifiers": [m.type for m in obj.modifiers],
        "constraints": [c.type for c in obj.constraints],
        "materials": mats,
        "nfl_team": obj.get("nfl_team"),
        "nfl_jersey": obj.get("nfl_jersey"),
        "world_bbox_yd": world_bbox,
        "screen_bbox_px": screen_bbox_px,
    }


def _annotate_yband_guides_inplace(
    image_path: Path,
    audit_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Overlay crisp NFL AI Y-Band guides (`y=110`, `y=860`, `y=880`, `y=975`) & Hero AABBs via `bpy.data.images` + `numpy`."""
    import bpy
    import numpy as np

    im = bpy.data.images.load(str(image_path))
    w, h = int(im.size[0]), int(im.size[1])
    arr_bu = np.empty((h * w * 4,), dtype=np.float32)
    im.pixels.foreach_get(arr_bu)
    bpy.data.images.remove(im)

    # Convert bottom-up to top-down `[H, W, 4]` for screen-space Y-band drawing
    td = arr_bu.reshape((h, w, 4))[::-1].copy()
    sx = w / 1920.0
    sy = h / 1080.0

    def _hline(y_1080: float, rgb: Tuple[float, float, float], alpha: float = 0.75, thick: int = 2):
        ry = int(round(y_1080 * sy))
        r0, r1 = max(0, ry - thick // 2), min(h, ry + thick // 2 + 1)
        c = np.array(rgb, dtype=np.float32)
        td[r0:r1, :, :3] = td[r0:r1, :, :3] * (1.0 - alpha) + c * alpha

    def _rect_border(x1: float, y1: float, x2: float, y2: float, rgb: Tuple[float, float, float], thick: int = 2):
        ix1, iy1 = max(0, int(round(x1 * sx))), max(0, int(round(y1 * sy)))
        ix2, iy2 = min(w - 1, int(round(x2 * sx))), min(h - 1, int(round(y2 * sy)))
        if ix2 <= ix1 or iy2 <= iy1:
            return
        c = np.array(rgb, dtype=np.float32)
        td[iy1 : min(h, iy1 + thick), ix1 : ix2 + 1, :3] = c
        td[max(0, iy2 - thick + 1) : iy2 + 1, ix1 : ix2 + 1, :3] = c
        td[iy1 : iy2 + 1, ix1 : min(w, ix1 + thick), :3] = c
        td[iy1 : iy2 + 1, max(0, ix2 - thick + 1) : ix2 + 1, :3] = c

    # Y-Band Safe Bounds (`y=110` top safe, `y=860` bottom safe, `y=880` subtitle, `y=975` scorebug)
    _hline(110.0, (0.15, 0.92, 0.45), alpha=0.65, thick=2)
    _hline(860.0, (0.15, 0.92, 0.45), alpha=0.65, thick=2)
    _hline(880.0, (0.95, 0.78, 0.15), alpha=0.55, thick=1)
    _hline(975.0, (0.95, 0.25, 0.25), alpha=0.65, thick=2)

    if audit_report and audit_report.get("frames"):
        f0 = audit_report["frames"][0]
        rec_side = f0.get("recommended_hud_side", "right")
        hud_box = (1400.0, 96.0, 1856.0, 296.0) if rec_side == "right" else (64.0, 96.0, 520.0, 296.0)
        _rect_border(*hud_box, (0.20, 0.75, 1.0), thick=2)
        for hero in f0.get("heroes", []):
            bx1, by1, bx2, by2 = hero["bbox_px"]
            _rect_border(bx1, by1, bx2, by2, (0.20, 0.96, 0.42), thick=2)

    # Save back in same format
    out_im = bpy.data.images.new("_TmpSaveAnnot", width=w, height=h, alpha=True)
    out_im.pixels.foreach_set(td[::-1].ravel())
    out_im.filepath_raw = str(image_path)
    out_im.file_format = "JPEG" if image_path.suffix.lower() in (".jpg", ".jpeg") else "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)
    return {"annotated": True}


def _compute_image_turf_and_luma_metrics(image_path: Path) -> Dict[str, Any]:
    """Compute real rendered pixel HSV turf hue & highlight dynamic range (`G17` honest pixel check!)."""
    import bpy
    import numpy as np

    im = bpy.data.images.load(str(image_path))
    w, h = int(im.size[0]), int(im.size[1])
    arr_bu = np.empty((h * w * 4,), dtype=np.float32)
    im.pixels.foreach_get(arr_bu)
    bpy.data.images.remove(im)

    rgb = np.clip(arr_bu.reshape((h, w, 4))[::-1, :, :3], 0.0, 1.0)
    # Sample center-field stage ROI (`y = 30%..80%`) where green grass dominates
    roi = rgb[int(h * 0.30) : int(h * 0.80), int(w * 0.15) : int(w * 0.85)]
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)

    # Green-dominant turf pixels (`g > r` and `g > b` and `sat > 0.18` and `cmax > 0.08`)
    green_mask = (g > r * 1.06) & (g > b * 1.10) & (sat > 0.18) & (cmax > 0.08)
    if np.any(green_mask):
        hue_deg = (60.0 * ((b[green_mask] - r[green_mask]) / np.maximum(delta[green_mask], 1e-6)) + 120.0) % 360.0
        median_turf_hue_deg = float(np.median(hue_deg))
    else:
        median_turf_hue_deg = 0.0

    rgb_255 = rgb * 255.0
    p999_peak_255 = float(np.percentile(rgb_255, 99.9))
    mean_luma_255 = float(np.mean(0.2126 * rgb_255[:, :, 0] + 0.7152 * rgb_255[:, :, 1] + 0.0722 * rgb_255[:, :, 2]))
    return {
        "width": w,
        "height": h,
        "median_turf_hsv_hue_deg": round(median_turf_hue_deg, 2),
        "turf_hue_in_g17_emerald_band": bool(85.0 <= median_turf_hue_deg <= 135.0),
        "p99_9_highlight_rgb_255": round(p999_peak_255, 2),
        "mean_luma_255": round(mean_luma_255, 2),
    }


def handle_get_viewport_screenshot(
    max_size: int = 1920,
    shading_mode: str = "RENDERED",
    frame: Optional[int] = None,
    output_path: Optional[str] = None,
    samples: int = 16,
    overlay_ybands: bool = False,
    caller_pid: Optional[int] = None,
) -> Dict[str, Any]:
    import bpy

    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    scn = bpy.context.scene
    if frame is not None:
        scn.frame_set(int(frame))

    if output_path:
        out_p = Path(output_path)
    else:
        out_p = SCREENSHOTS_DIR / f"viewport_f{scn.frame_current:04d}_{int(time.time()*1000)}.jpg"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    is_jpg = out_p.suffix.lower() in (".jpg", ".jpeg")

    # Preserve scene render settings
    old_path = scn.render.filepath
    old_fmt = scn.render.image_settings.file_format
    old_qual = scn.render.image_settings.quality
    old_rx, old_ry = scn.render.resolution_x, scn.render.resolution_y
    old_pct = scn.render.resolution_percentage
    old_engine = scn.render.engine
    old_samples = getattr(scn.cycles, "samples", 16) if hasattr(scn, "cycles") else 16

    t0 = time.time()
    try:
        scale = min(1.0, float(max_size) / float(max(old_rx, old_ry, 1)))
        scn.render.resolution_x = max(320, int(round(old_rx * scale / 2.0) * 2))
        scn.render.resolution_y = max(180, int(round(old_ry * scale / 2.0) * 2))
        scn.render.resolution_percentage = 100
        scn.render.filepath = str(out_p)
        scn.render.image_settings.file_format = "JPEG" if is_jpg else "PNG"
        if is_jpg:
            scn.render.image_settings.quality = 94

        if shading_mode == "SOLID":
            scn.render.engine = "BLENDER_WORKBENCH"
            bpy.ops.render.render(write_still=True)
        else:
            nfl3d.configure_cycles_optix_gpu(
                scn,
                samples=int(samples),
                res_w=scn.render.resolution_x,
                res_h=scn.render.resolution_y,
            )
            with nfl3d.gpu_heavy_lock("mcp_viewport_screenshot", owner_pid=caller_pid):
                bpy.ops.render.render(write_still=True)

        audit_rep = None
        if overlay_ybands:
            audit_rep = nfl3d.audit_camera_framing_and_yband(scn)
            _annotate_yband_guides_inplace(out_p, audit_rep)

        metrics = _compute_image_turf_and_luma_metrics(out_p)
    finally:
        scn.render.filepath = old_path
        scn.render.image_settings.file_format = old_fmt
        scn.render.image_settings.quality = old_qual
        scn.render.resolution_x = old_rx
        scn.render.resolution_y = old_ry
        scn.render.resolution_percentage = old_pct
        scn.render.engine = old_engine
        if hasattr(scn, "cycles"):
            scn.cycles.samples = old_samples

    return {
        "ok": True,
        "image_path": str(out_p),
        "render_ms": round((time.time() - t0) * 1000.0, 1),
        "frame": scn.frame_current,
        "metrics": metrics,
        "yband_overlay": overlay_ybands,
    }


def handle_execute_blender_code(code: str) -> Dict[str, Any]:
    import bpy

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    exec_ns: Dict[str, Any] = {
        "__builtins__": __builtins__,
        "bpy": bpy,
        "nfl3d": nfl3d,
        "result": None,
    }
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        exec(code, exec_ns, exec_ns)
    return {
        "ok": True,
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
        "result": exec_ns.get("result"),
    }


# ==============================================================================
# THREAD-SAFE TCP SOCKET BRIDGE (`127.0.0.1:9876`) + MAIN-THREAD TIMER PUMP
# ==============================================================================
class NFLBlenderMCPBridge:
    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self.host = host
        self.port = int(port)
        self.running = False
        self.shutdown_requested = False
        self._server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._cmd_queue: "queue.Queue[Tuple[Dict[str, Any], queue.Queue[Dict[str, Any]]]]" = queue.Queue()

    def start(self) -> None:
        import bpy

        if self.running:
            return
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((self.host, self.port))
        self._server_sock.listen(8)
        self._server_sock.settimeout(0.25)
        self.running = True
        self.shutdown_requested = False

        self._accept_thread = threading.Thread(target=self._accept_loop, name="NFLBlenderMCPAccept", daemon=True)
        self._accept_thread.start()

        if not bpy.app.background:
            if not bpy.app.timers.is_registered(self._timer_pump):
                bpy.app.timers.register(self._timer_pump, first_interval=0.02, persistent=True)

        print(f"[NFL-Blender-MCP] Listening on tcp://{self.host}:{self.port} (background={bpy.app.background})", flush=True)

    def stop(self) -> None:
        import bpy

        self.running = False
        if not bpy.app.background:
            try:
                if bpy.app.timers.is_registered(self._timer_pump):
                    bpy.app.timers.unregister(self._timer_pump)
            except Exception:
                pass
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except Exception:
                pass
            self._server_sock = None
        print("[NFL-Blender-MCP] Server stopped cleanly.", flush=True)

    def _accept_loop(self) -> None:
        while self.running:
            try:
                if self._server_sock is None:
                    break
                conn, _addr = self._server_sock.accept()
                t = threading.Thread(target=self._client_worker, args=(conn,), daemon=True)
                t.start()
            except socket.timeout:
                continue
            except OSError:
                break

    def _client_worker(self, conn: socket.socket) -> None:
        conn.settimeout(300.0)
        buf = b""
        try:
            while self.running:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line_s = line.decode("utf-8").strip()
                    if not line_s:
                        continue
                    resp = self._enqueue_and_wait(line_s)
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                # Also support single un-newlined JSON requests for upstream compatibility
                if buf:
                    try:
                        text_try = buf.decode("utf-8").strip()
                        json.loads(text_try)
                        buf = b""
                        resp = self._enqueue_and_wait(text_try)
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _enqueue_and_wait(self, raw_json: str) -> Dict[str, Any]:
        try:
            req = json.loads(raw_json)
        except Exception as exc:
            return {"status": "error", "message": f"Invalid JSON request: {exc}"}
        reply_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=1)
        self._cmd_queue.put((req, reply_q))
        return reply_q.get(timeout=600.0)

    def _timer_pump(self) -> Optional[float]:
        if not self.running:
            return None
        self.drain_pending_commands()
        if self.shutdown_requested:
            self.stop()
            return None
        return 0.02

    def drain_pending_commands(self) -> None:
        while True:
            try:
                req, reply_q = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            resp = self._dispatch_on_main_thread(req)
            reply_q.put(resp)

    def _dispatch_on_main_thread(self, req: Dict[str, Any]) -> Dict[str, Any]:
        import bpy

        cmd_type = str(req.get("type", "")).strip()
        params = req.get("params") or {}
        try:
            if cmd_type in ("ping", "status"):
                res = {
                    "alive": True,
                    "pid": os.getpid(),
                    "port": self.port,
                    "blender_version": bpy.app.version_string,
                    "background": bool(bpy.app.background),
                }
            elif cmd_type == "shutdown_daemon":
                self.shutdown_requested = True
                res = {"shutting_down": True, "pid": os.getpid()}
            elif cmd_type == "get_scene_info":
                res = handle_get_scene_info()
            elif cmd_type == "get_object_info":
                res = handle_get_object_info(str(params["object_name"]))
            elif cmd_type == "get_viewport_screenshot":
                res = handle_get_viewport_screenshot(
                    max_size=int(params.get("max_size", 1920)),
                    shading_mode=str(params.get("shading_mode", "RENDERED")),
                    frame=params.get("frame"),
                    output_path=params.get("output_path"),
                    samples=int(params.get("samples", 16)),
                    overlay_ybands=bool(params.get("overlay_ybands", False)),
                    caller_pid=params.get("caller_pid"),
                )
            elif cmd_type == "execute_blender_code":
                res = handle_execute_blender_code(str(params["code"]))
            elif cmd_type == "get_polyhaven_status":
                res = {"enabled": True, "cache_dir": str(POLYHAVEN_DIR)}
            elif cmd_type == "get_polyhaven_categories":
                res = handle_polyhaven_categories(str(params.get("asset_type", "hdris")))
            elif cmd_type == "search_polyhaven_assets":
                res = handle_search_polyhaven_assets(
                    asset_type=str(params.get("asset_type", "all")),
                    categories=params.get("categories"),
                    query=params.get("query"),
                    limit=int(params.get("limit", 20)),
                )
            elif cmd_type == "download_polyhaven_asset":
                res = handle_download_polyhaven_asset(
                    asset_id=str(params["asset_id"]),
                    asset_type=str(params.get("asset_type", "hdris")),
                    resolution=str(params.get("resolution", "2k")),
                    file_format=params.get("file_format"),
                    apply_to_scene=bool(params.get("apply_to_scene", True)),
                )
            elif cmd_type == "set_texture":
                res = handle_set_texture(str(params["object_name"]), str(params["material_or_asset_id"]))
            elif cmd_type == "nfl_build_nrg_stadium_master_stage":
                res = nfl3d.build_nrg_stadium_master_stage(
                    scn=bpy.context.scene,
                    cue_id=str(params.get("cue_id", "mcp_stage")),
                    mood=str(params.get("mood", "comeback")),
                    focus_yardline_x=float(params.get("focus_yardline_x", 0.0)),
                    grass_blade_lod=str(params.get("grass_blade_lod", "broadcast_wide")),
                    enable_volumetric_cones=bool(params.get("enable_volumetric_cones", True)),
                    use_master_blend=bool(params.get("use_master_blend", True)),
                    clear_existing=bool(params.get("clear_existing", True)),
                )
            elif cmd_type == "nfl_spawn_rigged_formation_22":
                res = nfl3d.spawn_rigged_formation_22(
                    scn=bpy.context.scene,
                    cue_id=str(params.get("cue_id", "mcp_formation_22")),
                    players=params.get("players"),
                    play_preset=str(params.get("play_preset", "sb51_ot_toss_right")),
                    camera_shot_plan=str(params.get("camera_shot_plan", "skycam_to_tight_hero")),
                    los_yardline_x=params.get("los_yardline_x"),
                    first_down_yardline_x=params.get("first_down_yardline_x"),
                    frame_start=int(params.get("frame_start", 1)),
                    frame_end=int(params.get("frame_end", 90)),
                )
            elif cmd_type == "nfl_configure_agx_compositor_finishing":
                res = nfl3d.configure_agx_cinema_compositor(
                    scn=bpy.context.scene,
                    look=str(params.get("look", "AgX - Medium High Contrast")),
                    fog_glow_mix=float(params.get("bloom_intensity", params.get("fog_glow_mix", 0.08))),
                    streaks_mix=float(params.get("anamorphic_streak_mix", params.get("streaks_mix", 0.04))),
                    exposure=float(params.get("exposure", 0.0)),
                )
            elif cmd_type == "nfl_audit_camera_framing_and_yband":
                res = nfl3d.audit_camera_framing_and_yband(
                    scn=bpy.context.scene,
                    hero_objs=params.get("hero_objs"),
                    hud_boxes=params.get("hud_boxes"),
                    y_min_px=float(params.get("y_min_px", 110.0)),
                    y_max_px=float(params.get("y_max_px", 860.0)),
                    x_min_px=float(params.get("x_min_px", 110.0)),
                    x_max_px=float(params.get("x_max_px", 1810.0)),
                    sample_frames=params.get("sample_frames"),
                    auto_remediate=bool(params.get("auto_remediate", False)),
                )
                if params.get("output_preview_path"):
                    shot = handle_get_viewport_screenshot(
                        max_size=1920,
                        shading_mode="RENDERED",
                        output_path=str(params["output_preview_path"]),
                        samples=int(params.get("samples", 12)),
                        overlay_ybands=True,
                        caller_pid=params.get("caller_pid"),
                    )
                    res["annotated_preview"] = shot
            else:
                return {"status": "error", "message": f"Unknown MCP command type: {cmd_type!r}"}
            return {"status": "success", "result": res}
        except Exception as exc:
            return {
                "status": "error",
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }


_BRIDGE_INSTANCE: Optional[NFLBlenderMCPBridge] = None


def get_bridge(port: int = DEFAULT_PORT) -> NFLBlenderMCPBridge:
    global _BRIDGE_INSTANCE
    if _BRIDGE_INSTANCE is None:
        _BRIDGE_INSTANCE = NFLBlenderMCPBridge(host=DEFAULT_HOST, port=port)
    return _BRIDGE_INSTANCE


# ==============================================================================
# BLENDER UI PANEL & OPERATORS (FOR INTERACTIVE GUI SESSIONS)
# ==============================================================================
def _register_blender_ui_classes() -> List[Any]:
    import bpy

    class NFLMCP_OT_StartServer(bpy.types.Operator):
        bl_idname = "nfl_mcp.start_server"
        bl_label = "Start NFL Blender MCP (9876)"

        def execute(self, context: Any) -> set:
            get_bridge().start()
            self.report({"INFO"}, f"NFL Blender MCP listening on 127.0.0.1:{DEFAULT_PORT}")
            return {"FINISHED"}

    class NFLMCP_OT_StopServer(bpy.types.Operator):
        bl_idname = "nfl_mcp.stop_server"
        bl_label = "Stop NFL Blender MCP"

        def execute(self, context: Any) -> set:
            get_bridge().stop()
            self.report({"INFO"}, "NFL Blender MCP stopped.")
            return {"FINISHED"}

    class VIEW3D_PT_NFLBlenderMCP(bpy.types.Panel):
        bl_label = "NFL AI V9.0 MCP"
        bl_idname = "VIEW3D_PT_NFLBlenderMCP"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "NFL MCP"

        def draw(self, context: Any) -> None:
            layout = self.layout
            br = get_bridge()
            layout.label(text=f"Status: {'ONLINE' if br.running else 'OFFLINE'} ({br.host}:{br.port})")
            if not br.running:
                layout.operator("nfl_mcp.start_server", icon="PLAY")
            else:
                layout.operator("nfl_mcp.stop_server", icon="PAUSE")

    return [NFLMCP_OT_StartServer, NFLMCP_OT_StopServer, VIEW3D_PT_NFLBlenderMCP]


_UI_CLASSES: List[Any] = []


def register() -> None:
    global _UI_CLASSES
    import bpy

    if not _UI_CLASSES:
        _UI_CLASSES = _register_blender_ui_classes()
    for cls in _UI_CLASSES:
        try:
            bpy.utils.register_class(cls)
        except Exception:
            pass
    get_bridge().start()


def unregister() -> None:
    import bpy

    get_bridge().stop()
    for cls in reversed(_UI_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


def _run_cli_daemon() -> None:
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="NFL Blender MCP Daemon")
    parser.add_argument("--daemon", action="store_true", help="Run persistent TCP server loop")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--idle-timeout-sec", type=float, default=3600.0)
    args = parser.parse_args(argv)

    br = get_bridge(port=args.port)
    br.start()

    if bpy.app.background and args.daemon:
        t_start = time.time()
        try:
            while br.running and not br.shutdown_requested:
                br.drain_pending_commands()
                if time.time() - t_start > args.idle_timeout_sec:
                    print("[NFL-Blender-MCP] Idle timeout reached; shutting down cleanly.", flush=True)
                    break
                time.sleep(0.015)
        finally:
            br.stop()


if __name__ == "__main__":
    _run_cli_daemon()
