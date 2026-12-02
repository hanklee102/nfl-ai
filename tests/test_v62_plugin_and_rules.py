"""V6.2 Workspace Rules (AGENTS.md) & nfl-broadcast-engine Plugin v6.2.0 Verification Suite.

Validates:
1. D:\\NFL AI\\.agents\\rules\\AGENTS.md stays crisp (< 12,000 / < 12,288 bytes, zero frontmatter)
   while preserving 100% of M1-M5 contracts, Y-band geometry, 3-tier anti-spoiler telemetry,
   V6.2 16-Tool SOTA modules, CapCut Pro 4-Pane Draft Gate + PreToolUse/Stop continuationActive
   hooks, Dual Orchestration (/swarm + produce_episode_v62.py + colab-mcp), and Pure-Gemini models.
2. ~/.gemini/config/plugins/nfl-broadcast-engine/plugin.json conforms strictly to Antigravity
   plugin schema (version == "6.2.0", valid relative logo assets/logo.svg, 3 crisp suggestedPrompts,
   zero unknown top-level keys).
3. All 5 bundled skills in nfl-broadcast-engine/skills/*/SKILL.md carry valid YAML frontmatter
   matching directory names and V6.2 synchronization invariants.
"""

from __future__ import annotations

import json
import os
import re
import unittest
from pathlib import Path

import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TEST_TMP_DIR = WORKSPACE_ROOT / "test_tmp"
TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TEMP", str(TEST_TMP_DIR))
os.environ.setdefault("TMP", str(TEST_TMP_DIR))
os.environ.setdefault("TMPDIR", str(TEST_TMP_DIR))

AGENTS_MD_PATH = WORKSPACE_ROOT / ".agents" / "rules" / "AGENTS.md"
PLUGIN_DIR = Path.home() / ".gemini" / "config" / "plugins" / "nfl-broadcast-engine"
PLUGIN_JSON_PATH = PLUGIN_DIR / "plugin.json"

ALLOWED_PLUGIN_TOP_LEVEL_KEYS = {
    "name",
    "description",
    "logo",
    "suggestedPrompts",
    "displayName",
    "version",
    "author",
    "homepage",
    "repository",
    "disabled",
}

EXPECTED_PLUGIN_SKILLS = (
    "nfl-episode-factory",
    "sports-video-editing-mastery",
    "remotion-sports-motion-graphics",
    "davinci-resolve-broadcast-finishing",
    "youtube-sports-monetization",
)


def _parse_skill_frontmatter(skill_md_path: Path) -> tuple[dict, str]:
    text = skill_md_path.read_text(encoding="utf-8")
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)$", text, flags=re.DOTALL)
    if not match:
        raise AssertionError(f"Missing or malformed YAML frontmatter in {skill_md_path}")
    frontmatter = yaml.safe_load(match.group(1))
    if not isinstance(frontmatter, dict):
        raise AssertionError(f"Frontmatter did not parse as mapping in {skill_md_path}")
    return frontmatter, match.group(2)


class TestV62WorkspaceRules(unittest.TestCase):
    """Verify D:\\NFL AI\\.agents\\rules\\AGENTS.md V6.2 contracts & context budget."""

    def setUp(self) -> None:
        self.assertTrue(AGENTS_MD_PATH.is_file(), f"Missing {AGENTS_MD_PATH}")
        self.raw_bytes = AGENTS_MD_PATH.read_bytes()
        self.text = self.raw_bytes.decode("utf-8")

    def test_agents_md_size_and_plain_markdown_rule_format(self) -> None:
        byte_len = len(self.raw_bytes)
        self.assertLess(
            byte_len,
            12288,
            f"AGENTS.md exceeds 12,288-byte crisp rule budget: {byte_len} bytes",
        )
        self.assertLess(
            byte_len,
            12000,
            f"AGENTS.md exceeds 12,000-byte target: {byte_len} bytes",
        )
        self.assertGreater(byte_len, 4000, "AGENTS.md unexpectedly truncated")
        self.assertFalse(
            self.text.lstrip().startswith("---"),
            "Standalone AGENTS.md workspace rules must not have YAML frontmatter",
        )

    def test_agents_md_preserves_m1_to_m5_and_yband_anti_spoiler_contracts(self) -> None:
        required_m1_m5_tokens = (
            "class SceneCue:",
            "NFLDocumentaryNarrativeEngine.build_super_bowl_li_script()",
            "GeminiTTSGenerator",
            "pyloudnorm",
            "verify_itu_bs1770_loudness",
            "MediaAssetFetcher",
            "VisualAssetComposer.compose_frame",
            "VideoComposer.render_chapter_chunk",
            "BroadcastQCInspector",
            "YouTubeMonetizationAuditor",
            "-16.0 ± 1.0 LUFS",
            "TP <= -1.5 dBFS",
            "0 bytes",
            "y = 30..75",
            "x=120..1800, y=100..855",
            "y = 250..700",
            "y = 895",
            "y = 880..960",
            "y = 960..975",
            "y=975..1051",
            "pre_game",
            "in_game",
            "post_game",
        )
        for token in required_m1_m5_tokens:
            self.assertIn(token, self.text, f"Missing M1-M5 / Y-band / anti-spoiler invariant: {token}")

    def test_agents_md_documents_v62_sota_draft_gate_and_pure_gemini_policy(self) -> None:
        required_v62_tokens = (
            "V6.2",
            "src/nfl_pbp_intelligence.py",
            "nflreadpy",
            "src/player_foot_tracker.py",
            "PnLCalib",
            "SAM2",
            "MaskRCNN",
            "KeypointRCNN",
            "src/cinematic_sound_engine.py",
            "beat_this",
            "WhisperX",
            "audio-separator",
            "Blumlein",
            "src/optical_flow_slowmo.py",
            "Practical-RIFE",
            "UniVTG",
            "src/otio_timeline_exporter.py",
            "output/remotion_draft_preview.html",
            "draft_review_manifest.json",
            '"awaiting_user_approval": true',
            "PreToolUse",
            "pre_tool_render_guard.py",
            "stop_cache_guard.py",
            "continuationActive",
            "tools/workflows/produce_episode_v62.py",
            "run_workflow",
            "colab_offload_pack.py --v6-pack",
            "colab-mcp",
            "gemini-4-carbon-high",
            "gemini-4-argon-high",
            "gemini-4-hydrogen-xhigh",
            "gemini-3.8-flash-high",
            "Orchestrator",
        )
        for token in required_v62_tokens:
            self.assertIn(token, self.text, f"Missing V6.2 contract token in AGENTS.md: {token}")

        # Enforce Zero Claude / Zero GPT model assignment rule
        self.assertIsNone(re.search(r"claude-[a-z0-9-]+", self.text, flags=re.IGNORECASE))
        self.assertIsNone(re.search(r"gpt-[0-9][a-z0-9.-]*", self.text, flags=re.IGNORECASE))


class TestV62BroadcastEnginePlugin(unittest.TestCase):
    """Verify nfl-broadcast-engine v6.2.0 manifest, SVG logo & all 5 SKILL.md files."""

    def test_plugin_json_schema_version_logo_and_prompts(self) -> None:
        self.assertTrue(PLUGIN_JSON_PATH.is_file(), f"Missing {PLUGIN_JSON_PATH}")
        manifest = json.loads(PLUGIN_JSON_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(manifest, dict)

        unknown_keys = set(manifest.keys()) - ALLOWED_PLUGIN_TOP_LEVEL_KEYS
        self.assertEqual(unknown_keys, set(), f"Unsupported top-level keys in plugin.json: {unknown_keys}")

        self.assertEqual(manifest.get("name"), "nfl-broadcast-engine")
        self.assertEqual(manifest.get("version"), "6.2.0")
        self.assertIn("V6.2", manifest.get("description", ""))
        self.assertEqual(manifest.get("logo"), "assets/logo.svg")

        logo_path = PLUGIN_DIR / manifest["logo"]
        self.assertTrue(logo_path.is_file(), f"Missing plugin logo file: {logo_path}")
        logo_svg = logo_path.read_text(encoding="utf-8")
        self.assertIn("<svg", logo_svg)

        prompts = manifest.get("suggestedPrompts")
        self.assertIsInstance(prompts, list)
        self.assertEqual(len(prompts), 3, "plugin.json must define exactly 3 suggestedPrompts")
        for idx, p in enumerate(prompts):
            self.assertIsInstance(p, str)
            self.assertGreater(len(p.strip()), 30, f"Prompt #{idx + 1} is too short/empty")

        joined_prompts = " ".join(prompts)
        for expected in (
            "produce_episode_v62.py",
            "colab-mcp",
            "remotion_draft_preview.html",
            "SAM2",
            "PnLCalib",
            "Practical-RIFE",
            "DocumentaryDraftTimeline.tsx",
            "74",
            "NVENC",
            ".otio",
            "12/12",
        ):
            self.assertIn(expected, joined_prompts, f"Missing expected V6.2 prompt topic: {expected}")

    def test_all_5_plugin_skills_valid_frontmatter_and_v62_sync(self) -> None:
        skills_root = PLUGIN_DIR / "skills"
        self.assertTrue(skills_root.is_dir(), f"Missing skills dir: {skills_root}")

        bodies: dict[str, str] = {}
        for skill_name in EXPECTED_PLUGIN_SKILLS:
            skill_md = skills_root / skill_name / "SKILL.md"
            self.assertTrue(skill_md.is_file(), f"Missing skill file: {skill_md}")
            fm, body = _parse_skill_frontmatter(skill_md)
            self.assertEqual(
                fm.get("name"),
                skill_name,
                f"Skill frontmatter name {fm.get('name')!r} != folder {skill_name!r}",
            )
            desc = fm.get("description", "")
            self.assertIsInstance(desc, str)
            self.assertGreater(len(desc.strip()), 60, f"Description too short in {skill_md}")
            self.assertGreater(len(body.strip()), 400, f"Skill body unexpectedly empty in {skill_md}")
            bodies[skill_name] = desc + "\n" + body

        # Synchronized V6.2 assertions on the 3 upgraded skills
        for tok in ("V6.2", "produce_episode_v62.py", "run_workflow", "pre_tool_render_guard.py", "remotion_draft_preview.html", "16"):
            self.assertIn(tok, bodies["nfl-episode-factory"], f"nfl-episode-factory missing {tok}")

        for tok in ("16", "nflreadpy", "PnLCalib", "SAM2", "Practical-RIFE", "UniVTG", "beat_this", "WhisperX", "OpenTimelineIO"):
            self.assertIn(tok, bodies["sports-video-editing-mastery"], f"sports-video-editing-mastery missing {tok}")

        for tok in ("74", "DocumentaryDraftTimeline.tsx", "remotion_draft_preview.html", "pre_tool_render_guard.py", "x = 120..1800, y = 100..855"):
            self.assertIn(tok, bodies["remotion-sports-motion-graphics"], f"remotion-sports-motion-graphics missing {tok}")


if __name__ == "__main__":
    unittest.main()
