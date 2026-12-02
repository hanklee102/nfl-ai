"""NFL AI V9.0 — D:-Contained Blender 4.2.8 LTS MCP Daemon, Stdio Server & 3D Asset Builder.

Exposes:
- `nfl_3d_assets_builder`: Pure `bpy` 3D stadium, articulated uniformed athlete, Subdivision
  Vince Lombardi Trophy, AgX GPU compositor, and Y-band camera framing audit toolkit.
- `NFLBlenderMCPClient`: Python TCP client for persistent `127.0.0.1:9876` Blender daemon.
"""

from __future__ import annotations

__all__ = ["NFLBlenderMCPClient"]


def __getattr__(name: str):
    if name == "NFLBlenderMCPClient":
        from .nfl_blender_mcp_server import NFLBlenderMCPClient

        return NFLBlenderMCPClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
