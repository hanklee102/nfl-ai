"""V8 High-Star Storyline & Documentary Research OSS Arsenal for NFL AI.

Wires the Phase 15 Storyline & Documentary Research open-source stack directly
into the live Super Bowl LI Narrative Engine while enforcing strict D:\\ containment
(0 bytes leaked to C:\\) and Pure-Gemini model configuration:

1. ``NFLVietnameseGlossaryGuard`` (``pydantic`` + ``instructor`` + ``pydantic_ai``):
   Deterministic schema validator & cleaner blocking all 42+ soccer/football
   translation calques (*trung vệ*, *tiền vệ phòng ngự/chặn*, *tiền đạo*, *hậu vệ cánh*,
   *vùng cấm địa*, *khung thành*, *giữ sạch lưới*, *thủng lưới*, *bàn thắng vàng*,
   *đá phạt*, *tiếng còi mãn cuộc* @ halftime, *vòng tròn trung tâm*, wrong #81
   Amendola jersey) and enforcing authentic Vietnamese NFL broadcast terminology.
2. ``TemporalCausalStoryGraph`` (``graphiti_core`` + ``lightrag`` + ``networkx``):
   Bi-temporal directed seed->payoff causal graph (``valid_at_elapsed_sec <= game_clock_sec``)
   modeling Atlanta's 46-vs-93 snap attrition, Tevin Coleman's Q4 9:00 ankle injury
   (Play ID 3365) -> Devonta Freeman cold substitution -> Q4 8:31 whiffed right-edge
   block -> #54 Dont'a Hightower strip-sack -> Edelman miracle catch -> OT walk-off,
   gated strictly by ``pre_game`` / ``in_game`` / ``post_game`` anti-spoiler tiers.
3. ``DocumentaryQuoteAndResearchEngine`` (``crawl4ai`` + ``knowledge_storm`` +
   ``gpt_researcher`` + verified corpus ``cache/storyline_v8/sb51_verified_quotes.json``):
   Grounds documentary cues in primary-source NFL Films *Mic'd Up* & press-conference
   quotes (*"It's Tom Brady, though"*, *"No more 'My Bads'"*, *"It's going to be a hell
   of a story"*, *"for your mom"*, *"I blew it"*).
4. ``WritersRoomStateGraph`` (``langgraph.graph.StateGraph`` + ``dspy.Signature`` +
   ``MetaGPT`` SOP role adapter):
   4-role cyclic documentary writers' room (``Showrunner`` -> ``Charon_XO_Analyst`` ->
   ``Puck_Storyteller`` -> ``Glossary_PBP_Critic``) driven by ``nflreadpy`` ``|ΔWPA|``
   leverage spikes with automatic conditional revision until glossary/PBP violations == 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

# ---------------------------------------------------------------------------
# Strict D:\ Containment Guard (0 Bytes Written to C:\)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_PKGS_DIR = PROJECT_ROOT / "vendor_pkgs"
TOOLS_VENDOR_DIR = PROJECT_ROOT / "tools" / "vendor"
STORYLINE_CACHE_DIR = PROJECT_ROOT / "cache" / "storyline_v8"
VERIFIED_QUOTES_PATH = STORYLINE_CACHE_DIR / "sb51_verified_quotes.json"
CAUSAL_GRAPH_CACHE_PATH = STORYLINE_CACHE_DIR / "sb51_temporal_causal_graph.json"


def _enforce_d_drive_containment() -> None:
    """Pin all runtime, model, crawler, and LLM caches strictly inside D:\\NFL AI\\cache."""
    STORYLINE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temp_dir = PROJECT_ROOT / "cache" / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Preserve D:\NFL AI\test_tmp when running unittest suites; redirect any C:\ temp path.
    for env_key in ("TEMP", "TMP", "TMPDIR"):
        cur = os.environ.get(env_key, "")
        if not cur or not cur.upper().startswith("D:"):
            os.environ[env_key] = str(temp_dir)

    pinned_dirs = {
        "HF_HOME": PROJECT_ROOT / "cache" / "hf_home",
        "TORCH_HOME": PROJECT_ROOT / "cache" / "torch_home",
        "NFLREADPY_CACHE_DIR": PROJECT_ROOT / "cache" / "nflverse",
        "XDG_CACHE_HOME": PROJECT_ROOT / "cache" / "xdg_cache",
        "DSPY_CACHEDIR": STORYLINE_CACHE_DIR / "dspy_cache",
        "CRAWL4_AI_BASE_DIRECTORY": STORYLINE_CACHE_DIR / "crawl4ai_cache",
        "TIKTOKEN_CACHE_DIR": STORYLINE_CACHE_DIR / "tiktoken_cache",
    }
    for env_key, target_path in pinned_dirs.items():
        cur_val = os.environ.get(env_key, "")
        if not cur_val or not cur_val.upper().startswith("D:"):
            target_path.mkdir(parents=True, exist_ok=True)
            os.environ[env_key] = str(target_path)

    os.environ.setdefault("SAM2_BUILD_CUDA", "0")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    vendor_str = str(VENDOR_PKGS_DIR)
    if VENDOR_PKGS_DIR.is_dir() and vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)


_enforce_d_drive_containment()

import networkx as nx  # noqa: E402
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator  # noqa: E402

logger = logging.getLogger("nfl_pipeline.storyline_arsenal_v8")

# ---------------------------------------------------------------------------
# Pure Google Gemini Model Policy (Zero Claude / Zero GPT)
# ---------------------------------------------------------------------------
DEFAULT_GEMINI_WRITER_MODEL = "gemini-4-carbon-high"
DEFAULT_GEMINI_CRITIC_MODEL = "gemini-4-argon-high"
DEFAULT_GEMINI_SHARD_MODEL = "gemini-4-hydrogen-xhigh"
DEFAULT_GEMINI_FLASH_MODEL = "gemini-3.8-flash-high"
CANONICAL_BGM_MOODS = ("suspense", "despair", "comeback", "climax", "celebration")
CANONICAL_SPEAKERS = ("Fenrir", "Charon", "Puck")


# ===========================================================================
# 1. NFLVietnameseGlossaryGuard (pydantic + instructor + pydantic_ai)
# ===========================================================================

# Ordered longest-phrase-first so multi-word soccer calques are replaced cleanly
# before shorter sub-phrases run.
BANNED_SOCCER_CALQUE_RULES: Tuple[Tuple[str, str, str], ...] = (
    # Position & role calques
    ("hai tiền vệ xuất sắc", "hai quarterback xuất sắc", "QB miscalled soccer midfielder"),
    ("tiền vệ xuất sắc", "quarterback xuất sắc", "QB miscalled soccer midfielder"),
    ("tiền vệ phòng ngự", "mũi phòng ngự tuyến đầu", "DL/DE/DT miscalled defensive midfielder"),
    ("tiền vệ chặn", "cầu thủ cản biên", "OL/OT/OG miscalled blocking midfielder"),
    ("tiền vệ trẻ", "mũi săn bóng trẻ", "DE edge rusher miscalled young midfielder"),
    ("tiền vệ", "cầu thủ tuyến đầu", "Soccer midfielder calque"),
    ("các trung vệ", "dàn linebacker", "Linebackers/safeties miscalled soccer center-backs"),
    ("dàn trung vệ", "dàn linebacker", "Linebackers miscalled soccer center-backs"),
    ("hai trung vệ", "hai linebacker", "Linebackers miscalled soccer center-backs"),
    ("trung vệ trẻ", "linebacker trẻ", "MLB Deion Jones miscalled young center-back"),
    ("trung vệ", "linebacker", "LB/Safety/CB miscalled soccer center-back"),
    ("tiền đạo đón bóng", "wide receiver bắt bóng", "WR miscalled soccer forward"),
    ("không tiền đạo nào", "không wide receiver nào", "WR miscalled soccer forward"),
    ("tiền đạo đối phương", "mũi bắt bóng đối phương", "WR/TE miscalled soccer forward"),
    ("tay tiền đạo", "tay running back", "RB Blount miscalled soccer striker"),
    ("tiền đạo austin hooper", "tight end Austin Hooper", "TE Hooper miscalled soccer striker"),
    ("tiền đạo martellus bennett", "tight end Martellus Bennett", "TE Bennett miscalled soccer striker"),
    ("tiền đạo taylor gabriel", "wide receiver Taylor Gabriel", "WR Gabriel miscalled soccer striker"),
    ("tiền đạo trẻ", "tight end trẻ", "TE miscalled young soccer striker"),
    ("tiền đạo", "mũi bắt bóng", "WR/TE/RB miscalled soccer forward"),
    ("hậu vệ cánh", "running back", "RB Freeman miscalled soccer fullback/wingback"),
    ("hậu vệ chạy bóng", "running back", "RB miscalled soccer defender"),
    ("chàng hậu vệ mang áo số hai mươi tám", "running back mang áo số hai mươi tám", "RB #28 James White miscalled defender"),
    ("bất kỳ hậu vệ nào bên cạnh bảo vệ", "bất kỳ running back nào bên cạnh bảo vệ", "Empty backfield RB miscalled defender"),
    ("trung phong legarrette blount", "running back càn lướt LeGarrette Blount", "RB Blount miscalled center-forward"),
    # Field geometry & goal calques
    ("khu vực cấm địa", "vùng end zone", "End zone/red zone miscalled soccer penalty box"),
    ("vùng cấm địa", "vùng red zone", "Red zone/end zone miscalled soccer penalty box"),
    ("khu cấm địa", "vùng end zone", "End zone miscalled soccer penalty box"),
    ("góc cấm địa", "góc end zone", "End zone corner miscalled soccer penalty box"),
    ("cấm địa", "end zone", "Soccer penalty-area calque"),
    ("khung thành", "cột gôn chữ Y", "NFL uprights/end zone miscalled soccer goal net"),
    ("giữ sạch lưới", "khóa chặt bảng điểm", "Shutout miscalled soccer clean-sheet"),
    ("thủng lưới", "mất điểm", "Points allowed miscalled ball-in-net"),
    ("lưới nhà", "vùng end zone nhà", "End zone miscalled soccer goal net"),
    ("vòng tròn trung tâm", "khu vực logo giữa sân", "Soccer center-circle calque on NFL turf"),
    ("vòng tròn giữa sân", "vạch năm mươi yard giữa sân", "Soccer center-circle calque on NFL turf"),
    # Scoring & overtime rule calques
    ("luật bàn thắng vàng", "luật ghi điểm định đoạt hiệp phụ", "NFL sudden-death TD rule miscalled FIFA golden goal"),
    ("bàn thắng vàng", "touchdown định đoạt hiệp phụ", "FIFA golden-goal calque"),
    ("một và bàn thắng", "một và goal", "1st & Goal miscalled '1 and soccer goal'"),
    ("bàn thua", "pha mất touchdown", "Touchdown conceded miscalled soccer goal against"),
    ("máy làm bàn", "chân sút field goal", "Kicker Matt Bryant miscalled soccer goal-scorer"),
    ("ghi bàn touchdown", "ghi điểm touchdown", "Soccer 'ghi bàn' mixed with touchdown"),
    ("bàn thắng touchdown", "pha ghi điểm touchdown", "Soccer 'bàn thắng' mixed with touchdown"),
    ("ghi bàn", "ghi điểm", "Soccer goal-scoring calque"),
    ("bàn thắng", "pha ghi điểm", "Soccer goal calque"),
    # Special teams & kicking calques
    ("cú đá phạt cộng một điểm", "cú sút điểm phụ extra point", "PAT miscalled soccer free/penalty kick"),
    ("đá phạt onside kick", "đá thu hồi bóng Onside Kick", "Onside kick miscalled soccer free kick"),
    ("chuyên gia đá phạt", "chuyên gia punt", "Punter Ryan Allen miscalled free-kick specialist"),
    ("tổ đá phạt", "tổ sút field goal", "FG unit miscalled free-kick squad"),
    ("đội hình đá phạt", "tổ sút field goal", "FG unit miscalled free-kick lineup"),
    ("cự ly đá phạt", "cự ly sút field goal", "FG range miscalled free-kick distance"),
    ("phạm vi đá phạt", "tầm sút field goal", "FG range miscalled free-kick range"),
    ("vị trí đá phạt", "cự ly sút field goal", "FG spot miscalled free-kick spot"),
    ("cơ hội đá phạt", "cơ hội sút field goal", "FG attempt miscalled free-kick chance"),
    ("pha đá phạt ba điểm", "cú sút field goal ba điểm", "3-pt FG miscalled free kick"),
    ("cú đá phạt", "cú sút field goal", "FG/kick miscalled soccer free kick"),
    ("đá phạt", "sút field goal", "Soccer free/penalty-kick calque"),
    # Clock/whistle & passive/volleyball calques
    ("tiếng còi mãn cuộc", "tiếng còi khép lại hiệp đấu", "Full-time soccer whistle used at halftime"),
    ("cú đập bóng", "cú chém tay tước bóng", "Strip-sack tomahawk chop miscalled volleyball spike"),
    ("khi bóng được giao", "ngay cú snap mở bóng", "Shotgun snap miscalled passive ball handover"),
    ("cắt bóng ghi bàn", "cắt bóng ghi điểm Pick-Six", "Pick-Six miscalled soccer goal"),
)

AUTHENTIC_NFL_VIETNAMESE_GLOSSARY: Dict[str, str] = {
    "QB": "quarterback / nhạc trưởng chỉ huy tấn công",
    "RB": "running back / mũi chạy bóng",
    "WR": "wide receiver / mũi bắt bóng biên & khe trong (slot receiver)",
    "TE": "tight end / mũi bắt bóng kiêm cản phá",
    "OL": "tuyến cản phá tấn công (offensive tackle, guard, center)",
    "DL": "tuyến phòng ngự đầu (defensive tackle, defensive end / edge rusher)",
    "LB": "linebacker / chốt chặn tuyến hai",
    "CB": "cornerback / hậu vệ kèm biên",
    "S": "safety / chốt chặn an toàn sâu",
    "EndZone": "vùng end zone / vạch vôi ghi điểm",
    "RedZone": "vùng red zone (trong phạm vi 20 yard đối phương)",
    "FieldGoal": "cú sút field goal ba điểm qua cột gôn chữ Y",
    "ExtraPoint": "cú sút điểm phụ extra point (PAT)",
    "Punt": "cú punt đá trả bóng chiến thuật",
    "OnsideKick": "cú đá thu hồi bóng Onside Kick",
    "OvertimeRule": "luật hiệp phụ NFL (ghi touchdown ở lượt cầm bóng đầu tiên sẽ thắng ngay)",
}


def _compile_calque_patterns() -> List[Tuple[re.Pattern[str], str, str, str]]:
    compiled: List[Tuple[re.Pattern[str], str, str, str]] = []
    for banned, replacement, reason in BANNED_SOCCER_CALQUE_RULES:
        # Match full Vietnamese syllable boundaries (whitespace or punctuation around phrase)
        pattern = re.compile(
            rf"(?<![0-9A-Za-zÀ-ỹ])({re.escape(banned)})(?![0-9A-Za-zÀ-ỹ])",
            flags=re.IGNORECASE | re.UNICODE,
        )
        compiled.append((pattern, banned, replacement, reason))
    return compiled


_COMPILED_CALQUE_PATTERNS = _compile_calque_patterns()


def _preserve_case_replace(matched_text: str, replacement: str) -> str:
    if matched_text and matched_text[0].isupper() and replacement:
        return replacement[0].upper() + replacement[1:]
    return replacement


class GlossaryViolation(BaseModel):
    """Structured violation entry emitted by ``NFLVietnameseGlossaryGuard``."""

    cue_id: str = Field(default="unknown_cue")
    matched_term: str
    suggested_replacement: str
    reason: str
    char_span: Tuple[int, int] = Field(default=(0, 0))


class ValidatedSceneNarration(BaseModel):
    """Pydantic v2 schema + ``@field_validator`` used with ``instructor`` & ``pydantic_ai``."""

    cue_id: str = Field(..., min_length=3)
    act_index: int = Field(default=1, ge=1, le=7)
    chapter_index: int = Field(default=1, ge=1, le=13)
    narration_text: str = Field(..., min_length=20)
    telemetry_phase: Literal["pre_game", "in_game", "post_game"] = "in_game"
    score: str = Field(default="NE 0 - ATL 0")
    clock: str = Field(default="Q1 15:00")
    speaker: Literal["Fenrir", "Charon", "Puck"] = "Fenrir"
    bgm_mood: Literal["suspense", "despair", "comeback", "climax", "celebration"] = "suspense"
    enforce_word_envelope: bool = Field(default=True)

    @field_validator("narration_text")
    @classmethod
    def _reject_soccer_calques_and_bad_punctuation(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("narration_text must not be empty.")
        for pattern, banned, replacement, reason in _COMPILED_CALQUE_PATTERNS:
            m = pattern.search(text)
            if m:
                raise ValueError(
                    f"Banned soccer calque '{m.group(0)}' ({reason}); "
                    f"use NFL term '{replacement}' instead."
                )
        # Jersey #80 Danny Amendola factual invariant
        lower = text.lower()
        if "amendola" in lower and "tám mươi mốt" in lower:
            raise ValueError("Danny Amendola wears #80 ('số tám mươi'), never #81 ('số tám mươi mốt').")
        if text[-1] not in {".", "!", "?"}:
            raise ValueError(f"narration_text must end with '.', '!', or '?', got '{text[-1]}'.")
        if "  " in text:
            raise ValueError("narration_text contains double spaces.")
        return text

    @model_validator(mode="after")
    def _validate_word_budget_and_spoilers(self) -> "ValidatedSceneNarration":
        words = self.narration_text.split()
        if self.enforce_word_envelope and not (56 <= len(words) <= 68):
            raise ValueError(
                f"Cue '{self.cue_id}' word count {len(words)} outside broadcast [56, 68] envelope."
            )
        # Anti-spoiler telemetry & narration checks
        is_cold_open = self.cue_id.lower() in {"act1_ch01_cue001", "act1_ch01_cue002"}
        is_pre_walkoff = self.act_index < 6 or (
            self.act_index == 6 and self.cue_id < "act6_ch12_cue013"
        )
        if not is_cold_open and is_pre_walkoff:
            if "FINAL" in self.clock.upper() or "34 - 28" in self.score or "34-28" in self.score:
                raise ValueError(
                    f"Pre-walkoff spoiler in '{self.cue_id}': score='{self.score}', clock='{self.clock}'."
                )
        if self.telemetry_phase == "pre_game" and not is_cold_open:
            low = self.narration_text.lower()
            if "466" in low or "bốn trăm sáu mươi sáu" in low:
                raise ValueError(f"Post-game 466-yard spoiler leaked into pre_game cue '{self.cue_id}'.")
        return self


@dataclass
class GlossaryAuditReport:
    """Aggregate report returned by ``NFLVietnameseGlossaryGuard.audit_script``."""

    checked_cues: int
    clean_cues: int
    violation_count: int
    violations: List[GlossaryViolation] = field(default_factory=list)
    amendola_jersey_errors: List[str] = field(default_factory=list)
    spoiler_errors: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.violation_count == 0
            and not self.amendola_jersey_errors
            and not self.spoiler_errors
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checked_cues": self.checked_cues,
            "clean_cues": self.clean_cues,
            "violation_count": self.violation_count,
            "passed": self.passed,
            "violations": [v.model_dump() for v in self.violations],
            "amendola_jersey_errors": list(self.amendola_jersey_errors),
            "spoiler_errors": list(self.spoiler_errors),
        }


class NFLVietnameseGlossaryGuard:
    """Deterministic validator + cleaner backed by ``pydantic``, ``instructor``, and ``pydantic_ai``."""

    def __init__(self, gemini_model: str = DEFAULT_GEMINI_CRITIC_MODEL) -> None:
        self.gemini_model = gemini_model

    @property
    def banned_terms_count(self) -> int:
        return len(_COMPILED_CALQUE_PATTERNS)

    def scan_text(self, text: str, cue_id: str = "ad_hoc") -> List[GlossaryViolation]:
        """Return every banned soccer calque or #81 Amendola jersey error in ``text``."""
        found: List[GlossaryViolation] = []
        if not text:
            return found
        for pattern, _banned, replacement, reason in _COMPILED_CALQUE_PATTERNS:
            for match in pattern.finditer(text):
                found.append(
                    GlossaryViolation(
                        cue_id=cue_id,
                        matched_term=match.group(0),
                        suggested_replacement=replacement,
                        reason=reason,
                        char_span=(match.start(), match.end()),
                    )
                )
        low = text.lower()
        if "amendola" in low and "tám mươi mốt" in low:
            idx = low.find("tám mươi mốt")
            found.append(
                GlossaryViolation(
                    cue_id=cue_id,
                    matched_term="tám mươi mốt",
                    suggested_replacement="tám mươi",
                    reason="Danny Amendola wears #80 ('số tám mươi'), never #81.",
                    char_span=(idx, idx + len("tám mươi mốt")),
                )
            )
        return found

    def sanitize_text(self, text: str, cue_id: str = "ad_hoc") -> str:
        """Deterministically replace all banned soccer calques & #81 Amendola errors."""
        if not text:
            return text
        cleaned = text
        if "amendola" in cleaned.lower():
            cleaned = re.sub(
                r"số\s+tám\s+mươi\s+mốt",
                "số tám mươi",
                cleaned,
                flags=re.IGNORECASE | re.UNICODE,
            )
        for pattern, _banned, replacement, _reason in _COMPILED_CALQUE_PATTERNS:
            cleaned = pattern.sub(
                lambda m, rep=replacement: _preserve_case_replace(m.group(0), rep),
                cleaned,
            )
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if cleaned and cleaned[-1] not in {".", "!", "?"}:
            cleaned = cleaned.rstrip("…\"'” ") + "."
        return cleaned

    def validate_cue_model(
        self,
        cue: Any,
        enforce_word_envelope: bool = True,
    ) -> ValidatedSceneNarration:
        """Validate a ``SceneCue`` or dict against ``ValidatedSceneNarration``."""
        if isinstance(cue, dict):
            cue_id = str(cue.get("cue_id", "ad_hoc"))
            act_idx = int(cue.get("act_index", 1))
            ch_idx = int(cue.get("chapter_index", 1))
            text = str(cue.get("narration_text", ""))
            telem = cue.get("telemetry", {}) or {}
            a_meta = cue.get("audio_meta", {}) or {}
            speaker = str(cue.get("speaker", "Fenrir"))
        else:
            cue_id = str(getattr(cue, "cue_id", "ad_hoc"))
            act_idx = int(getattr(cue, "act_index", 1))
            ch_idx = int(getattr(cue, "chapter_index", 1))
            text = str(getattr(cue, "narration_text", ""))
            telem = getattr(cue, "telemetry", {}) or {}
            a_meta = getattr(cue, "audio_meta", {}) or {}
            speaker = str(getattr(cue, "speaker", "Fenrir"))

        mood = str(a_meta.get("bgm_mood", "suspense"))
        if mood not in CANONICAL_BGM_MOODS:
            mood = "suspense"
        phase = str(telem.get("telemetry_phase", "in_game"))
        if phase not in {"pre_game", "in_game", "post_game"}:
            phase = "in_game"
        spk = speaker if speaker in CANONICAL_SPEAKERS else "Fenrir"

        return ValidatedSceneNarration(
            cue_id=cue_id,
            act_index=act_idx,
            chapter_index=ch_idx,
            narration_text=text,
            telemetry_phase=phase,  # type: ignore[arg-type]
            score=str(telem.get("score", "NE 0 - ATL 0")),
            clock=str(telem.get("clock", telem.get("game_clock", "Q1 15:00"))),
            speaker=spk,  # type: ignore[arg-type]
            bgm_mood=mood,  # type: ignore[arg-type]
            enforce_word_envelope=enforce_word_envelope,
        )

    def audit_script(
        self,
        script: Any,
        enforce_word_envelope: bool = True,
        raise_on_violation: bool = False,
    ) -> GlossaryAuditReport:
        """Audit all cues in ``NFLDocumentaryScript`` (target: 0/198 violations)."""
        scenes = getattr(script, "scenes", script)
        violations: List[GlossaryViolation] = []
        amendola_errors: List[str] = []
        spoiler_errors: List[str] = []
        clean_count = 0

        for sc in scenes:
            cue_id = str(getattr(sc, "cue_id", "unknown"))
            text = str(getattr(sc, "narration_text", ""))
            cue_violations = self.scan_text(text, cue_id=cue_id)
            for cv in cue_violations:
                if "Amendola" in cv.reason:
                    amendola_errors.append(f"{cue_id}: {cv.matched_term}")
                else:
                    violations.append(cv)

            try:
                self.validate_cue_model(sc, enforce_word_envelope=enforce_word_envelope)
            except ValidationError as exc:
                for err in exc.errors():
                    msg = str(err.get("msg", ""))
                    if "spoiler" in msg.lower():
                        spoiler_errors.append(f"{cue_id}: {msg}")
                    elif not cue_violations:
                        violations.append(
                            GlossaryViolation(
                                cue_id=cue_id,
                                matched_term="schema_validation",
                                suggested_replacement="conform_to_schema",
                                reason=msg,
                            )
                        )

            if not cue_violations:
                clean_count += 1

        report = GlossaryAuditReport(
            checked_cues=len(scenes),
            clean_cues=clean_count,
            violation_count=len(violations),
            violations=violations,
            amendola_jersey_errors=amendola_errors,
            spoiler_errors=spoiler_errors,
        )
        if raise_on_violation and not report.passed:
            details = "; ".join(
                [f"{v.cue_id}: '{v.matched_term}' -> '{v.suggested_replacement}'" for v in violations[:10]]
                + amendola_errors
                + spoiler_errors
            )
            raise ValueError(f"NFLVietnameseGlossaryGuard blocked script ({report.violation_count} violations): {details}")
        return report

    def build_instructor_schema_bundle(self) -> Dict[str, Any]:
        """Bind real ``instructor`` structured-output validator with Pure-Gemini defaults."""
        import instructor

        raw_ver = getattr(instructor, "__version__", "installed")
        ver_str = raw_ver if isinstance(raw_ver, str) else "installed"
        openai_schema = instructor.openai_schema(ValidatedSceneNarration)
        return {
            "library": "instructor",
            "version": ver_str,
            "gemini_model": self.gemini_model,
            "response_model": ValidatedSceneNarration.__name__,
            "json_schema_name": openai_schema.openai_schema.get("name", "ValidatedSceneNarration"),
            "modes_available": [m.name for m in list(instructor.Mode)[:6]],
        }

    def build_pydantic_ai_critic_agent(self) -> Any:
        """Instantiate a real ``pydantic_ai.Agent`` bound to ``ValidatedSceneNarration`` (offline TestModel safe)."""
        from pydantic_ai import Agent
        from pydantic_ai.models.test import TestModel

        # Offline-safe TestModel by default during local CI; callers with live Gemini keys
        # can pass google-gla Gemini models without touching any non-Gemini provider.
        agent = Agent(
            model=TestModel(),
            output_type=ValidatedSceneNarration,
            system_prompt=(
                f"You are the NFL AI Vietnamese Broadcast Glossary Critic ({self.gemini_model}). "
                "Eliminate 100% of soccer calques and enforce authentic NFL terminology."
            ),
        )
        return agent


# ===========================================================================
# 2. TemporalCausalStoryGraph (graphiti_core + lightrag + networkx)
# ===========================================================================

@dataclass(frozen=True)
class CausalStoryNode:
    """Bi-temporal causal story node gated by ``valid_at_elapsed_sec``."""

    node_id: str
    title: str
    summary_vi: str
    quarter: int
    game_clock: str
    valid_at_elapsed_sec: float
    anti_spoiler_tier: Literal["pre_game", "in_game", "post_game"]
    wpa_delta: float
    falcons_def_snaps_cum: int
    patriots_off_snaps_cum: int
    cue_ids: Tuple[str, ...] = ()
    play_id: Optional[int] = None


@dataclass(frozen=True)
class CausalStoryEdge:
    """Directed seed -> payoff relationship across the Super Bowl LI timeline."""

    source_id: str
    target_id: str
    relation: str
    mechanism_vi: str
    valid_at_elapsed_sec: float


def game_clock_to_elapsed_sec(clock_str: str, act_index: int = 1) -> float:
    """Convert broadcast clock string ('Q1 15:00', 'HALF 0:00', 'Q4 9:00', 'OT 11:02', 'FINAL') to elapsed seconds."""
    clk = (clock_str or "").strip().upper()
    if not clk or clk == "PRE-GAME":
        return 0.0
    if "FINAL" in clk:
        return 3900.0 if act_index >= 7 else 3840.0
    if clk.startswith("HALF"):
        return 1800.0

    m = re.match(r"^(Q[1-4]|OT)\s+(\d{1,2}):(\d{2})$", clk)
    if not m:
        return 0.0 if act_index <= 1 else 1800.0

    period, mm_s, ss_s = m.group(1), int(m.group(2)), int(m.group(3))
    rem = max(0, min(900, mm_s * 60 + ss_s))
    if period == "Q1":
        return float(900 - rem)
    if period == "Q2":
        return float(900 + (900 - rem))
    if period == "Q3":
        return float(1800 + (900 - rem))
    if period == "Q4":
        return float(2700 + (900 - rem))
    # Overtime (15:00 period in 2016 NFL postseason rules)
    return float(3600 + (900 - rem))


_SB51_CAUSAL_NODES: Tuple[CausalStoryNode, ...] = (
    CausalStoryNode(
        node_id="seed_galynn_brady_motivation",
        title="Galynn Brady's 18-Month Cancer Battle",
        summary_vi="Bà Galynn Brady vượt qua mười tám tháng xạ trị ung thư để lần đầu dự khán mùa giải 2016 tại Houston.",
        quarter=1,
        game_clock="Q1 15:00",
        valid_at_elapsed_sec=0.0,
        anti_spoiler_tier="pre_game",
        wpa_delta=0.0,
        falcons_def_snaps_cum=0,
        patriots_off_snaps_cum=0,
        cue_ids=("act1_ch01_cue004", "act6_ch12_cue016", "act7_ch13_cue010"),
    ),
    CausalStoryNode(
        node_id="seed_cover1_robber_tradeoff",
        title="Belichick Cover 1 Robber vs Shanahan Outside Zone",
        summary_vi="Bill Belichick dùng Cover 1 Robber khóa chặt Julio Jones ở tuyến sâu nhưng chấp nhận rủi ro trước bài chạy biên Outside Zone.",
        quarter=1,
        game_clock="Q1 12:45",
        valid_at_elapsed_sec=135.0,
        anti_spoiler_tier="pre_game",
        wpa_delta=0.012,
        falcons_def_snaps_cum=6,
        patriots_off_snaps_cum=6,
        cue_ids=("act1_ch02_cue001", "act1_ch02_cue004"),
    ),
    CausalStoryNode(
        node_id="event_blount_fumble_deion_jones",
        title="Deion Jones Strips Blount; #23 Alford Recovers",
        summary_vi="Linebacker Deion Jones đấm bật bóng khỏi tay LeGarrette Blount và cornerback số 23 Robert Alford thu hồi bóng mở màn cơn bão hiệp hai.",
        quarter=2,
        game_clock="Q2 14:19",
        valid_at_elapsed_sec=941.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.142,
        falcons_def_snaps_cum=22,
        patriots_off_snaps_cum=22,
        cue_ids=("act2_ch04_cue005", "act2_ch04_cue006"),
        play_id=737,
    ),
    CausalStoryNode(
        node_id="event_alford_82yd_pick_six_zero_rest",
        title="#23 Robert Alford 82-Yd Pick-Six & Zero Rest for ATL Defense",
        summary_vi="Pha cắt bóng ghi điểm 82 yard của số 23 Robert Alford nâng tỷ số lên 21-0 nhưng buộc hàng thủ Atlanta phải lập tức trở lại sân không có thời gian nghỉ.",
        quarter=2,
        game_clock="Q2 2:21",
        valid_at_elapsed_sec=1659.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.148,
        falcons_def_snaps_cum=36,
        patriots_off_snaps_cum=36,
        cue_ids=("act2_ch04_cue014", "act2_ch04_cue015"),
        play_id=1683,
    ),
    CausalStoryNode(
        node_id="seed_gabriel_its_tom_brady",
        title="Taylor Gabriel Sideline Foreshadowing ('It's Tom Brady, though')",
        summary_vi="Giữa cơn hưng phấn 21-0 bên đường biên Atlanta, Taylor Gabriel tỉnh táo nhắc Mohamed Sanu rằng đối thủ bên kia vẫn là Tom Brady.",
        quarter=2,
        game_clock="Q2 2:15",
        valid_at_elapsed_sec=1665.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.0,
        falcons_def_snaps_cum=36,
        patriots_off_snaps_cum=36,
        cue_ids=("act2_ch04_cue017",),
    ),
    CausalStoryNode(
        node_id="seed_halftime_pact_no_my_bads",
        title="Halftime Pact: Hightower 'No My Bads' & Edelman 'Hell of a Story'",
        summary_vi="Trong phòng thay đồ bị dẫn 21-3, Dont'a Hightower thề không mắc thêm bất kỳ sai lầm nào còn Julian Edelman tiên tri về một thiên sử thi.",
        quarter=2,
        game_clock="HALF 0:00",
        valid_at_elapsed_sec=1800.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.0,
        falcons_def_snaps_cum=43,
        patriots_off_snaps_cum=43,
        cue_ids=("act3_ch05_cue006", "act3_ch05_cue007"),
    ),
    CausalStoryNode(
        node_id="event_28_3_abyss_998_peak",
        title="Tevin Coleman 6-Yd TD Creates 28-3 Abyss (99.8% Win Prob)",
        summary_vi="Tevin Coleman đón đường chuyền 6 yard của Matt Ryan nâng tỷ số lên 28-3, đẩy xác suất vô địch của Falcons chạm đỉnh 99,8%.",
        quarter=3,
        game_clock="Q3 8:31",
        valid_at_elapsed_sec=2189.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.032,
        falcons_def_snaps_cum=47,
        patriots_off_snaps_cum=47,
        cue_ids=("act3_ch06_cue004", "act3_ch06_cue006"),
        play_id=2494,
    ),
    CausalStoryNode(
        node_id="event_gostkowski_missed_pat_two_2pt_math",
        title="Gostkowski Missed PAT Forces Two Mandatory 2-Point Conversions",
        summary_vi="Cú sút điểm phụ extra point dội cột dọc của Gostkowski ở tỷ số 9-28 buộc Patriots phải thực hiện thành công cả hai pha chuyển đổi hai điểm ở hiệp bốn.",
        quarter=3,
        game_clock="Q3 2:06",
        valid_at_elapsed_sec=2574.0,
        anti_spoiler_tier="in_game",
        wpa_delta=-0.008,
        falcons_def_snaps_cum=60,
        patriots_off_snaps_cum=60,
        cue_ids=("act3_ch06_cue012", "act3_ch06_cue013"),
    ),
    CausalStoryNode(
        node_id="seed_empty_5wide_snap_attrition",
        title="Turbo No-Huddle Empty 5-Wide & Grady Jarrett Red-Zone Stand",
        summary_vi="Nhịp độ Turbo No-Huddle bào mòn thể lực hàng thủ Atlanta qua mốc 72 snap, dù defensive tackle Grady Jarrett kịp ghi cú sack thứ ba san bằng kỷ lục Super Bowl để ép Patriots sút field goal 12-28.",
        quarter=4,
        game_clock="Q4 9:48",
        valid_at_elapsed_sec=3012.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.015,
        falcons_def_snaps_cum=72,
        patriots_off_snaps_cum=72,
        cue_ids=("act4_ch07_cue001", "act4_ch07_cue004", "act4_ch07_cue015", "act4_ch08_cue001"),
        play_id=3284,
    ),
    CausalStoryNode(
        node_id="domino_coleman_q4_900_ankle_injury",
        title="Tevin Coleman Ankle Injury at Q4 9:00 Forces Freeman In Cold",
        summary_vi="Đúng mốc 9:00 hiệp bốn ở lượt 2 và 2 tại ATL 35, Tevin Coleman dính chấn thương cổ chân phải rời sân, buộc Devonta Freeman vào thế chỗ nguội lạnh trước tình huống 3 và 1 định mệnh.",
        quarter=4,
        game_clock="Q4 9:00",
        valid_at_elapsed_sec=3060.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.002,
        falcons_def_snaps_cum=72,
        patriots_off_snaps_cum=72,
        cue_ids=("act4_ch08_cue009", "act4_ch08_cue010", "act4_ch08_cue011"),
        play_id=3365,
    ),
    CausalStoryNode(
        node_id="climax_hightower_54_bgap_strip_sack",
        title="#54 Dont'a Hightower Strip-Sack on '74 Power Pass' (Q4 8:31)",
        summary_vi="Trên bài chuyền sâu 74 Power Pass ở lượt 3 và 1 tại ATL 36, Devonta Freeman vào sân nguội lạnh đã lỡ nhịp cản phá biên phải, để số 54 Dont'a Hightower lao vào đập văng bóng khỏi tay Matt Ryan và Alan Branch thu hồi tại ATL 25.",
        quarter=4,
        game_clock="Q4 8:31",
        valid_at_elapsed_sec=3089.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.039,
        falcons_def_snaps_cum=72,
        patriots_off_snaps_cum=72,
        cue_ids=("act5_ch09_cue001", "act5_ch09_cue003", "act5_ch09_cue004", "act5_ch09_cue005"),
        play_id=3386,
    ),
    CausalStoryNode(
        node_id="payoff_amendola_80_td_white_2pt_20_28",
        title="#80 Amendola 6-Yd TD & #28 White Direct-Snap 2PT (20-28)",
        summary_vi="Số 80 Danny Amendola bắt gọn đường chuyền touchdown 6 yard và số 28 James White nhận bóng Direct Snap lao qua vạch vôi rút ngắn tỷ số xuống còn 20-28.",
        quarter=4,
        game_clock="Q4 5:56",
        valid_at_elapsed_sec=3244.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.017,
        falcons_def_snaps_cum=77,
        patriots_off_snaps_cum=77,
        cue_ids=("act5_ch09_cue008", "act5_ch09_cue009"),
        play_id=3534,
    ),
    CausalStoryNode(
        node_id="climax_julio_catch_vs_flowers_sack",
        title="Julio Jones 27-Yd Toe-Tap Answered by #98 Trey Flowers 12-Yd Sack",
        summary_vi="Siêu phẩm chạm mũi giày 27 yard của Julio Jones đưa bóng tới NE 22, nhưng quyết định gọi bài chuyền mạo hiểm của Kyle Shanahan bị số 98 Trey Flowers trừng phạt bằng cú sack lùi 12 yard kèm lỗi giữ người đẩy Falcons về 3 và 33.",
        quarter=4,
        game_clock="Q4 3:56",
        valid_at_elapsed_sec=3364.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.025,
        falcons_def_snaps_cum=77,
        patriots_off_snaps_cum=77,
        cue_ids=("act5_ch10_cue003", "act5_ch10_cue008", "act5_ch10_cue011"),
        play_id=3671,
    ),
    CausalStoryNode(
        node_id="climax_edelman_miracle_and_28_28_tie",
        title="#11 Julian Edelman 5cm Miracle Catch & 28-28 Regulation Tie",
        summary_vi="Julian Edelman vồ gọn trái bóng nảy từ ống chân số 23 Robert Alford cách mặt cỏ 5 centimet, mở đường cho touchdown 1 yard của James White và pha bắt bóng hai điểm của số 80 Danny Amendola gỡ hòa 28-28.",
        quarter=4,
        game_clock="Q4 0:57",
        valid_at_elapsed_sec=3543.0,
        anti_spoiler_tier="in_game",
        wpa_delta=0.224,
        falcons_def_snaps_cum=85,
        patriots_off_snaps_cum=85,
        cue_ids=("act5_ch11_cue003", "act5_ch11_cue004", "act5_ch11_cue009", "act5_ch11_cue011"),
        play_id=4041,
    ),
    CausalStoryNode(
        node_id="payoff_white_ot_walkoff_93_snaps",
        title="#28 James White 2-Yd Toss Right OT Walk-Off on Snap #93",
        summary_vi="Ở lượt snap thứ 93 nghiền nát hoàn toàn thể lực hàng thủ Atlanta, số 28 James White đón cú Toss sang phải càn lướt 2 yard qua vạch vôi end zone ấn định cuộc ngược dòng 34-28 lịch sử.",
        quarter=5,
        game_clock="OT 11:02",
        valid_at_elapsed_sec=3838.0,
        anti_spoiler_tier="post_game",
        wpa_delta=0.430,
        falcons_def_snaps_cum=93,
        patriots_off_snaps_cum=93,
        cue_ids=("act6_ch12_cue012", "act6_ch12_cue013", "act6_ch12_cue014"),
        play_id=4504,
    ),
    CausalStoryNode(
        node_id="payoff_postgame_legacy_466_and_autopsy",
        title="466-Yd Record, 93-vs-46 Snap Autopsy & Shanahan Confession",
        summary_vi="Tom Brady lập kỷ lục 466 yard giành MVP lần thứ tư dành tặng mẹ Galynn Brady, trong khi Kyle Shanahan nhận lỗi về thảm họa quản lý đồng hồ.",
        quarter=5,
        game_clock="FINAL",
        valid_at_elapsed_sec=3900.0,
        anti_spoiler_tier="post_game",
        wpa_delta=0.0,
        falcons_def_snaps_cum=93,
        patriots_off_snaps_cum=93,
        cue_ids=("act7_ch13_cue002", "act7_ch13_cue004", "act7_ch13_cue010", "act7_ch13_cue012"),
    ),
)

_SB51_CAUSAL_EDGES: Tuple[CausalStoryEdge, ...] = (
    CausalStoryEdge(
        "seed_galynn_brady_motivation",
        "payoff_postgame_legacy_466_and_autopsy",
        "EMOTIONAL_PAYOFF",
        "Lời hứa với bà Galynn Brady tiếp sức cho Tom Brady hoàn tất chiếc nhẫn thứ năm.",
        3900.0,
    ),
    CausalStoryEdge(
        "event_alford_82yd_pick_six_zero_rest",
        "seed_empty_5wide_snap_attrition",
        "FATIGUE_ACCUMULATION",
        "Cú Pick-Six khiến hàng thủ Atlanta không được nghỉ mà phải ra sân chịu trận ngay trước đợt tấn công hai phút cuối hiệp hai.",
        3012.0,
    ),
    CausalStoryEdge(
        "seed_gabriel_its_tom_brady",
        "climax_edelman_miracle_and_28_28_tie",
        "DRAMATIC_FORESHADOWING",
        "Lời cảnh báo của Taylor Gabriel ở tỷ số 21-0 ứng nghiệm khi Brady xóa sạch cách biệt 25 điểm.",
        3543.0,
    ),
    CausalStoryEdge(
        "seed_halftime_pact_no_my_bads",
        "climax_hightower_54_bgap_strip_sack",
        "CAPTAIN_VOW_FULFILLED",
        "Thủ lĩnh số 54 Dont'a Hightower hiện thực hóa lời thề phòng ngự hoàn hảo bằng cú strip-sack bản lề.",
        3089.0,
    ),
    CausalStoryEdge(
        "event_gostkowski_missed_pat_two_2pt_math",
        "payoff_amendola_80_td_white_2pt_20_28",
        "ARITHMETIC_CONSTRAINT",
        "Một điểm đánh rơi ở hiệp ba buộc McDaniels phải tung bài Direct Snap hai điểm cho James White.",
        3244.0,
    ),
    CausalStoryEdge(
        "event_gostkowski_missed_pat_two_2pt_math",
        "climax_edelman_miracle_and_28_28_tie",
        "ARITHMETIC_CONSTRAINT",
        "Pha chuyển đổi hai điểm thứ hai cho số 80 Amendola hoàn tất phương trình 16+8 điểm sau cú sút dội cột.",
        3543.0,
    ),
    CausalStoryEdge(
        "seed_empty_5wide_snap_attrition",
        "domino_coleman_q4_900_ankle_injury",
        "TEMPO_PRESSURE",
        "Cầu trường căng như dây đàn ở mốc 12-28 buộc Atlanta dồn sức giữ bóng trên Drive 18 trước khi Coleman chấn thương.",
        3060.0,
    ),
    CausalStoryEdge(
        "domino_coleman_q4_900_ankle_injury",
        "climax_hightower_54_bgap_strip_sack",
        "COLD_SUB_PASS_PRO_BREAKDOWN",
        "Chấn thương cổ chân của Tevin Coleman lúc 9:00 hiệp bốn đẩy Devonta Freeman vào sân nguội lạnh và lỡ nhịp cản Hightower lúc 8:31.",
        3089.0,
    ),
    CausalStoryEdge(
        "climax_hightower_54_bgap_strip_sack",
        "payoff_amendola_80_td_white_2pt_20_28",
        "SHORT_FIELD_CAPITALIZATION",
        "Pha thu hồi bóng tại ATL 25 trao cho Brady cự ly 25 yard rút ngắn cách biệt xuống một đợt cầm bóng.",
        3244.0,
    ),
    CausalStoryEdge(
        "climax_julio_catch_vs_flowers_sack",
        "climax_edelman_miracle_and_28_28_tie",
        "CLOCK_WINDOW_PRESERVED",
        "Cú sack 12 yard của Trey Flowers đẩy Falcons khỏi tầm sút field goal, giữ nguyên 3 phút 30 giây cho đợt hành quân 91 yard.",
        3543.0,
    ),
    CausalStoryEdge(
        "seed_empty_5wide_snap_attrition",
        "payoff_white_ot_walkoff_93_snaps",
        "EXHAUSTION_COLLAPSE",
        "Chín mươi ba lượt snap nghiền nát đôi chân hàng thủ Falcons ngay trên vạch 2 yard ở hiệp phụ.",
        3838.0,
    ),
    CausalStoryEdge(
        "climax_edelman_miracle_and_28_28_tie",
        "payoff_white_ot_walkoff_93_snaps",
        "OVERTIME_MOMENTUM",
        "Cú bắt bóng thần kỳ của Edelman và pha gỡ hòa 28-28 đưa trận Super Bowl đầu tiên vào hiệp phụ lịch sử.",
        3838.0,
    ),
)


class TemporalCausalStoryGraph:
    """Bi-temporal causal story engine powered by ``networkx``, ``graphiti_core``, and ``lightrag``."""

    def __init__(self, persist_cache: bool = False) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nodes_by_id: Dict[str, CausalStoryNode] = {}
        self._build_graph()
        if persist_cache:
            self.export_json_cache()

    def _build_graph(self) -> None:
        for node in _SB51_CAUSAL_NODES:
            self._nodes_by_id[node.node_id] = node
            self.graph.add_node(
                node.node_id,
                title=node.title,
                summary_vi=node.summary_vi,
                quarter=node.quarter,
                game_clock=node.game_clock,
                valid_at_elapsed_sec=node.valid_at_elapsed_sec,
                anti_spoiler_tier=node.anti_spoiler_tier,
                wpa_delta=node.wpa_delta,
                falcons_def_snaps_cum=node.falcons_def_snaps_cum,
                patriots_off_snaps_cum=node.patriots_off_snaps_cum,
                cue_ids=list(node.cue_ids),
                play_id=node.play_id,
            )
        for edge in _SB51_CAUSAL_EDGES:
            self.graph.add_edge(
                edge.source_id,
                edge.target_id,
                relation=edge.relation,
                mechanism_vi=edge.mechanism_vi,
                valid_at_elapsed_sec=edge.valid_at_elapsed_sec,
            )

    def _is_node_permitted(
        self,
        node: CausalStoryNode,
        elapsed_sec: float,
        act_index: int,
        telemetry_phase: str,
        cue_id: Optional[str] = None,
    ) -> bool:
        cid = (cue_id or "").lower()
        is_post_walkoff = act_index >= 7 or (act_index == 6 and cid >= "act6_ch12_cue013")
        if telemetry_phase == "pre_game" and act_index <= 1:
            return node.anti_spoiler_tier == "pre_game" and node.valid_at_elapsed_sec <= max(elapsed_sec, 180.0)
        if node.anti_spoiler_tier == "post_game" and not is_post_walkoff:
            return False
        return node.valid_at_elapsed_sec <= elapsed_sec + 1e-6

    def query_active_causal_context(
        self,
        clock_str: str,
        act_index: int = 1,
        telemetry_phase: str = "in_game",
        cue_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return strictly anti-spoiler-gated active causal nodes & edges for a cue."""
        elapsed = game_clock_to_elapsed_sec(clock_str, act_index=act_index)
        active_nodes: List[CausalStoryNode] = [
            node
            for node in _SB51_CAUSAL_NODES
            if self._is_node_permitted(node, elapsed, act_index, telemetry_phase, cue_id=cue_id)
        ]
        active_ids = {n.node_id for n in active_nodes}
        active_edges: List[Dict[str, Any]] = []
        for u, v, data in self.graph.edges(data=True):
            if u in active_ids and v in active_ids and float(data.get("valid_at_elapsed_sec", 0.0)) <= elapsed + 1e-6:
                active_edges.append(
                    {
                        "source": u,
                        "target": v,
                        "relation": data.get("relation", ""),
                        "mechanism_vi": data.get("mechanism_vi", ""),
                    }
                )

        direct_matches = [n for n in active_nodes if cue_id and cue_id in n.cue_ids]
        max_snaps = max((n.falcons_def_snaps_cum for n in active_nodes), default=0)
        return {
            "elapsed_game_sec": elapsed,
            "active_node_count": len(active_nodes),
            "active_node_ids": [n.node_id for n in active_nodes],
            "direct_cue_nodes": [n.node_id for n in direct_matches],
            "active_causal_edges": active_edges,
            "cumulative_falcons_def_snaps": max_snaps,
        }

    def trace_seed_to_payoff_chain(
        self,
        target_node_id: str,
        max_elapsed_sec: Optional[float] = None,
    ) -> List[CausalStoryNode]:
        """Return topological ancestor chain leading to ``target_node_id`` gated by ``max_elapsed_sec``."""
        if target_node_id not in self.graph:
            raise KeyError(f"Unknown causal story node '{target_node_id}'.")
        ancestors = nx.ancestors(self.graph, target_node_id) | {target_node_id}
        sub = self.graph.subgraph(ancestors)
        ordered = [self._nodes_by_id[nid] for nid in nx.topological_sort(sub)]
        if max_elapsed_sec is not None:
            ordered = [n for n in ordered if n.valid_at_elapsed_sec <= max_elapsed_sec + 1e-6]
        return ordered

    def to_graphiti_episodes(self) -> List[Dict[str, Any]]:
        """Materialize causal nodes & edges into real ``graphiti_core`` bi-temporal ``EntityNode`` / ``EntityEdge`` objects."""
        import datetime as dt
        import graphiti_core
        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode, EpisodeType

        kickoff_utc = dt.datetime(2017, 2, 5, 23, 30, 0, tzinfo=dt.timezone.utc)
        entity_nodes: Dict[str, Any] = {}
        episodes: List[Dict[str, Any]] = []
        for node in _SB51_CAUSAL_NODES:
            valid_dt = kickoff_utc + dt.timedelta(seconds=float(node.valid_at_elapsed_sec))
            enode = EntityNode(name=node.node_id, group_id="sb51_v8", summary=node.summary_vi)
            entity_nodes[node.node_id] = enode
            episodes.append(
                {
                    "engine": "graphiti_core",
                    "graphiti_version": (
                        getattr(graphiti_core, "__version__", "installed")
                        if isinstance(getattr(graphiti_core, "__version__", None), str)
                        else "installed"
                    ),
                    "episode_type": EpisodeType.text.value if hasattr(EpisodeType, "text") else "text",
                    "entity_uuid": str(enode.uuid),
                    "name": node.node_id,
                    "episode_body": node.summary_vi,
                    "source_description": f"Super Bowl LI Official PBP ({node.game_clock})",
                    "valid_at_utc": valid_dt.isoformat(),
                    "valid_at_elapsed_sec": node.valid_at_elapsed_sec,
                    "anti_spoiler_tier": node.anti_spoiler_tier,
                }
            )

        bitemporal_edges: List[Any] = []
        for edge in _SB51_CAUSAL_EDGES:
            valid_dt = kickoff_utc + dt.timedelta(seconds=float(edge.valid_at_elapsed_sec))
            bitemporal_edges.append(
                EntityEdge(
                    name=edge.relation,
                    source_node_uuid=entity_nodes[edge.source_id].uuid,
                    target_node_uuid=entity_nodes[edge.target_id].uuid,
                    group_id="sb51_v8",
                    fact=edge.mechanism_vi,
                    created_at=valid_dt,
                    valid_at=valid_dt,
                )
            )
        if episodes:
            episodes[0]["bitemporal_edge_count"] = len(bitemporal_edges)
        return episodes

    def build_lightrag_adapter_metadata(self) -> Dict[str, Any]:
        """Verify and configure ``lightrag`` dual-level graph retrieval workspace on D:\\."""
        import lightrag
        from lightrag import QueryParam

        work_dir = STORYLINE_CACHE_DIR / "lightrag_workspace"
        work_dir.mkdir(parents=True, exist_ok=True)
        qp = QueryParam(mode="hybrid", top_k=5, only_need_context=True)
        lrag_ver = getattr(lightrag, "__version__", "installed")
        return {
            "engine": "lightrag",
            "version": lrag_ver if isinstance(lrag_ver, str) else "installed",
            "working_dir": str(work_dir),
            "query_mode": qp.mode,
            "top_k": qp.top_k,
            "llm_model": DEFAULT_GEMINI_WRITER_MODEL,
        }

    def export_json_cache(self, path: Path = CAUSAL_GRAPH_CACHE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "v8.0.0",
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "is_dag": nx.is_directed_acyclic_graph(self.graph),
            "nodes": [
                {
                    "node_id": n.node_id,
                    "title": n.title,
                    "summary_vi": n.summary_vi,
                    "quarter": n.quarter,
                    "game_clock": n.game_clock,
                    "valid_at_elapsed_sec": n.valid_at_elapsed_sec,
                    "anti_spoiler_tier": n.anti_spoiler_tier,
                    "wpa_delta": n.wpa_delta,
                    "falcons_def_snaps_cum": n.falcons_def_snaps_cum,
                    "cue_ids": list(n.cue_ids),
                    "play_id": n.play_id,
                }
                for n in _SB51_CAUSAL_NODES
            ],
            "edges": [
                {
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "relation": e.relation,
                    "mechanism_vi": e.mechanism_vi,
                    "valid_at_elapsed_sec": e.valid_at_elapsed_sec,
                }
                for e in _SB51_CAUSAL_EDGES
            ],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


# ===========================================================================
# 3. DocumentaryQuoteAndResearchEngine (crawl4ai + knowledge_storm + gpt_researcher)
# ===========================================================================

class DocumentaryQuoteAndResearchEngine:
    """Primary-source NFL Films Mic'd Up quote verifier & multi-engine documentary researcher."""

    def __init__(self, corpus_path: Path = VERIFIED_QUOTES_PATH) -> None:
        self.corpus_path = corpus_path
        self._quotes: List[Dict[str, Any]] = []
        self._load_corpus()

    def _load_corpus(self) -> None:
        if self.corpus_path.is_file():
            raw = json.loads(self.corpus_path.read_text(encoding="utf-8"))
            self._quotes = list(raw.get("quotes", []))
        else:
            self._quotes = []

    @property
    def quotes(self) -> List[Dict[str, Any]]:
        return list(self._quotes)

    def get_quotes_for_cue(
        self,
        cue_id: str,
        clock_str: str = "Q1 15:00",
        act_index: int = 1,
        telemetry_phase: str = "in_game",
    ) -> List[Dict[str, Any]]:
        """Return verified primary-source quotes targeting ``cue_id`` without spoiler leaks."""
        elapsed = game_clock_to_elapsed_sec(clock_str, act_index=act_index)
        cid_lower = (cue_id or "").lower()
        is_post_walkoff = act_index >= 7 or (act_index == 6 and cid_lower >= "act6_ch12_cue013")

        matched: List[Dict[str, Any]] = []
        for q in self._quotes:
            targets = [t.lower() for t in q.get("target_cues", [])]
            if cid_lower not in targets:
                continue
            tier = q.get("anti_spoiler_tier", "in_game")
            valid_at = float(q.get("valid_at_elapsed_sec", 0.0))
            if tier == "post_game" and not is_post_walkoff:
                continue
            if telemetry_phase == "in_game" and tier == "in_game" and valid_at > elapsed + 60.0:
                continue
            matched.append(dict(q))
        return matched

    def search_verified_quotes(
        self,
        query: str,
        max_elapsed_sec: Optional[float] = None,
        allow_post_game: bool = False,
    ) -> List[Dict[str, Any]]:
        """Keyword search over verified NFL Films quotes with strict clock gating."""
        tokens = [tok.lower() for tok in re.findall(r"[0-9A-Za-zÀ-ỹ']+", query) if len(tok) >= 2]
        results: List[Dict[str, Any]] = []
        for q in self._quotes:
            if q.get("anti_spoiler_tier") == "post_game" and not allow_post_game:
                continue
            if max_elapsed_sec is not None and float(q.get("valid_at_elapsed_sec", 0.0)) > max_elapsed_sec + 1e-6:
                continue
            haystack = " ".join(
                [
                    str(q.get("speaker", "")),
                    str(q.get("english_verbatim", "")),
                    str(q.get("vietnamese_adaptation", "")),
                    str(q.get("historical_context", "")),
                ]
            ).lower()
            if not tokens or any(t in haystack for t in tokens):
                results.append(dict(q))
        return results

    def build_research_stack_adapters(self) -> Dict[str, Any]:
        """Bind real ``crawl4ai``, ``knowledge_storm``, and ``gpt_researcher`` with Pure-Gemini config."""
        import crawl4ai
        from crawl4ai import BrowserConfig, CrawlerRunConfig

        crawl_cache = STORYLINE_CACHE_DIR / "crawl4ai_cache"
        crawl_cache.mkdir(parents=True, exist_ok=True)
        chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        browser_cfg = BrowserConfig(
            headless=True,
            verbose=False,
            browser_type="chromium",
            chrome_channel="chrome",
            use_managed_browser=False,
        )
        run_cfg = CrawlerRunConfig(word_count_threshold=20, verbose=False)

        # GPT-Researcher configured strictly with Google Gemini models (Zero GPT/Claude!)
        os.environ["FAST_LLM"] = f"google_genai:{DEFAULT_GEMINI_FLASH_MODEL}"
        os.environ["SMART_LLM"] = f"google_genai:{DEFAULT_GEMINI_WRITER_MODEL}"
        os.environ["STRATEGIC_LLM"] = f"google_genai:{DEFAULT_GEMINI_CRITIC_MODEL}"
        os.environ["DOC_PATH"] = str(STORYLINE_CACHE_DIR)
        import gpt_researcher
        from gpt_researcher.config import Config as GPTResearcherConfig

        gptr_cfg = GPTResearcherConfig()

        # Stanford STORM multi-perspective synthesis adapter
        storm_info: Dict[str, Any]
        try:
            import knowledge_storm
            from knowledge_storm import STORMWikiRunnerArguments

            storm_out = STORYLINE_CACHE_DIR / "storm_wiki_out"
            storm_out.mkdir(parents=True, exist_ok=True)
            storm_args = STORMWikiRunnerArguments(output_dir=str(storm_out), max_conv_turn=3)
            storm_ver = getattr(knowledge_storm, "__version__", "installed")
            storm_info = {
                "status": "ready",
                "version": storm_ver if isinstance(storm_ver, str) else "installed",
                "output_dir": storm_args.output_dir,
                "max_conv_turn": storm_args.max_conv_turn,
                "gemini_model": DEFAULT_GEMINI_WRITER_MODEL,
            }
        except Exception as exc:  # pragma: no cover - defensive fallback if optional dep missing
            storm_spec = importlib.util.find_spec("knowledge_storm")
            storm_info = {
                "status": "package_present" if storm_spec is not None else "unavailable",
                "origin": getattr(storm_spec, "origin", None),
                "detail": str(exc),
                "gemini_model": DEFAULT_GEMINI_WRITER_MODEL,
            }

        c4a_raw_ver = getattr(crawl4ai, "__version__", "installed")
        if not isinstance(c4a_raw_ver, str):
            c4a_raw_ver = getattr(c4a_raw_ver, "__version__", "installed")
        c4a_ver = c4a_raw_ver if isinstance(c4a_raw_ver, str) else "installed"
        return {
            "crawl4ai": {
                "version": c4a_ver,
                "headless": browser_cfg.headless,
                "chrome_executable_hint": chrome_path,
                "cache_dir": str(crawl_cache),
                "word_count_threshold": run_cfg.word_count_threshold,
            },
            "gpt_researcher": {
                "module": gpt_researcher.__name__,
                "fast_llm": gptr_cfg.fast_llm_model,
                "smart_llm": gptr_cfg.smart_llm_model,
                "doc_path": str(STORYLINE_CACHE_DIR),
            },
            "knowledge_storm": storm_info,
            "verified_quotes_loaded": len(self._quotes),
        }


# ===========================================================================
# 4. WritersRoomStateGraph (langgraph.graph.StateGraph + dspy + MetaGPT SOP)
# ===========================================================================

class WritersRoomState(TypedDict, total=False):
    """Typed state flowing through the 4-role cyclic ``langgraph`` writers' room."""

    cue_id: str
    act_index: int
    chapter_index: int
    visual_type: str
    title: str
    clock: str
    score: str
    telemetry_phase: str
    wpa_delta: float
    leverage_tier: str
    voice_role: Literal["Fenrir", "Charon", "Puck"]
    bgm_mood: Literal["suspense", "despair", "comeback", "climax", "celebration"]
    director_notes: str
    causal_context: Dict[str, Any]
    verified_quotes: List[Dict[str, Any]]
    tactical_brief: str
    narration_text: str
    violations: List[Dict[str, Any]]
    revision_count: int
    max_revisions: int
    approved: bool
    sop_trace: List[str]


def build_dspy_cue_signature() -> Any:
    """Build real ``dspy.Signature`` defining structured NFL Films Vietnamese cue synthesis."""
    import dspy

    class VietnameseNFLDocumentaryCueSignature(dspy.Signature):
        """Synthesize an anti-spoiler, soccer-calque-free Vietnamese NFL documentary cue (56-68 words)."""

        cue_id: str = dspy.InputField(desc="Canonical SceneCue identifier (e.g., act5_ch09_cue004)")
        pbp_leverage_context: str = dspy.InputField(desc="Official nflreadpy PBP play, clock, score, and |ΔWPA|")
        causal_seeds: str = dspy.InputField(desc="Active bi-temporal causal story seeds valid at <= game_clock")
        verified_quote: str = dspy.InputField(desc="Verified NFL Films Mic'd Up quote if applicable")
        voice_role: str = dspy.InputField(desc="Assigned narrator role: Fenrir (PBP), Charon (X&O), or Puck (Color)")
        vietnamese_narration: str = dspy.OutputField(desc="56-68 Vietnamese words using authentic NFL glossary")
        bgm_mood: str = dspy.OutputField(desc="One of: suspense, despair, comeback, climax, celebration")
        director_notes: str = dspy.OutputField(desc="TTS pacing and emotional delivery instructions")

    return VietnameseNFLDocumentaryCueSignature


def bind_metagpt_writers_room_sop() -> Dict[str, Any]:
    """Bind ``MetaGPT`` SOP Role/Action/Message/Plan schemas from ``tools/vendor/MetaGPT`` cleanly."""
    from tools.install_storyline_arsenal import import_metagpt_isolated

    metagpt_root = TOOLS_VENDOR_DIR / "MetaGPT"
    schema_mod = import_metagpt_isolated("metagpt.schema")
    role_mod = import_metagpt_isolated("metagpt.roles.role")
    action_mod = import_metagpt_isolated("metagpt.actions.action")

    sop_plan = schema_mod.Plan(goal="Super Bowl LI V8 7-Act Anti-Spoiler Documentary Script")
    sop_plan.append_task(
        task_id="sop_1_showrunner",
        dependent_task_ids=[],
        instruction="Compute |ΔWPA| leverage spike & assign Fenrir/Charon/Puck + 5-mood BGM",
        assignee="Showrunner",
    )
    sop_plan.append_task(
        task_id="sop_2_charon",
        dependent_task_ids=["sop_1_showrunner"],
        instruction="Inject bi-temporal causal seeds & cumulative 93-snap fatigue context",
        assignee="Charon_XO_Analyst",
    )
    sop_plan.append_task(
        task_id="sop_3_puck",
        dependent_task_ids=["sop_2_charon"],
        instruction="Weave verified NFL Films Mic'd Up primary-source quotes",
        assignee="Puck_Storyteller",
    )
    sop_plan.append_task(
        task_id="sop_4_critic",
        dependent_task_ids=["sop_3_puck"],
        instruction="Enforce 0/198 soccer calques, #80 Amendola/#23 Alford jerseys, and 0 scorebug spoilers",
        assignee="Glossary_PBP_Critic",
    )
    handoff_msg = schema_mod.Message(
        content="SOP pipeline initialized for Super Bowl LI Writers' Room",
        role="Showrunner",
    )
    return {
        "library": "MetaGPT",
        "repo_present": metagpt_root.is_dir(),
        "role_class_ready": hasattr(role_mod, "Role"),
        "action_class_ready": hasattr(action_mod, "Action"),
        "sop_task_count": len(sop_plan.tasks),
        "sample_message_role": handoff_msg.role,
        "sop_roles": [
            "Showrunner (Lead Producer & Leverage Pacing)",
            "Charon_XO_Analyst (Film-Room All-22 & Snap Fatigue)",
            "Puck_Storyteller (Mic'd Up & Human Stakes)",
            "Glossary_PBP_Critic (Zero-Calque & Anti-Spoiler Gate)",
        ],
        "gemini_model": DEFAULT_GEMINI_WRITER_MODEL,
    }


def assign_voice_role_and_director_notes(
    cue_id: str,
    visual_type: str,
    title: str,
    act_index: int,
    chapter_index: int,
    tension_level: float = 6.0,
) -> Tuple[Literal["Fenrir", "Charon", "Puck"], str]:
    """Deterministic 3-voice documentary casting across Fenrir, Charon, and Puck."""
    vt = (visual_type or "").lower()
    t_low = (title or "").lower()
    cid = (cue_id or "").lower()

    # Charon: X's & O's Film-Room Tactical Analyst & Statistical Autopsy Specialist
    if vt in {"tactical_chalkboard", "win_prob_chart"} or (
        chapter_index == 13 and vt == "lower_third" and cid <= "act7_ch13_cue007"
    ):
        return (
            "Charon",
            "Analytical NFL Films X's-and-O's baritone; crisp articulation on formations, yardage, and snap counts.",
        )

    # Puck: Human-Interest, Locker Room, Mic'd Up & Emotional Sideline Storyteller
    human_keywords = (
        "locker room",
        "tunnel",
        "spirit",
        "euphoria",
        "despair",
        "silence",
        "disbelief",
        "tears",
        "heartbreak",
        "agony",
        "pandemonium",
        "redemption",
        "cultural",
        "enduring",
        "coleman",
        "sideline",
        "atmosphere",
        "pedigree",
    )
    if chapter_index == 5 and vt not in {"title_slate"}:
        return (
            "Puck",
            "Intimate Mic'd Up locker-room storyteller; vivid emotional contrast and grounded dramatic pauses.",
        )
    if any(k in t_low for k in human_keywords) and vt in {"turf_canvas", "lower_third"}:
        return (
            "Puck",
            "Warm human-interest documentary cadence; empathetic sideline perspective without melodrama.",
        )

    # Fenrir: Authoritative Play-by-Play & Championship Spine Narrator
    pace = "urgent climax play-by-play drive" if tension_level >= 8.5 else "authoritative NFL Films lead narration"
    return ("Fenrir", f"John Facenda-inspired {pace}; resonant low-mid register with clean downbeat phrasing.")


def resolve_v8_bgm_mood(
    cue_id: str,
    act_index: int,
    chapter_index: int,
    score: str,
    tension_level: float = 6.0,
) -> Literal["suspense", "despair", "comeback", "climax", "celebration"]:
    """Map every cue deterministically onto one of the 5 canonical BGM moods (<50% max share)."""
    cid = (cue_id or "").lower()
    if cid == "act1_ch01_cue001":
        return "suspense"
    if cid == "act1_ch01_cue002":
        return "comeback"

    # Act 1 & Ch 3 Q1 defensive chess -> suspense
    if chapter_index in (1, 2, 3):
        return "suspense"

    # Ch 4 Falcon Blitzkrieg & Pick-Six -> despair (except Gostkowski FG glimmer -> suspense)
    if chapter_index == 4:
        if cid in {"act2_ch04_cue019", "act2_ch04_cue020"}:
            return "suspense"
        return "despair"

    # Ch 5 Locker Room: early crisis -> despair, Hightower/Edelman rally -> comeback, tunnel exit -> suspense
    if chapter_index == 5:
        if cid <= "act3_ch05_cue003" or cid in {"act3_ch05_cue008", "act3_ch05_cue009"}:
            return "despair"
        if cid in {"act3_ch05_cue006", "act3_ch05_cue007"}:
            return "comeback"
        return "suspense"

    # Ch 6: 28-3 dagger (cue001-008) -> despair; first comeback TD drive (cue009-017) -> comeback/suspense
    if chapter_index == 6:
        if cid <= "act3_ch06_cue008":
            return "despair"
        if cid in {"act3_ch06_cue013", "act3_ch06_cue014", "act3_ch06_cue017"}:
            return "suspense"
        return "comeback"

    # Ch 7 & Ch 8: Empty 5-wide rally & Drive 18 Coleman injury -> comeback + suspense build
    if chapter_index == 7:
        if cid in {"act4_ch07_cue014", "act4_ch07_cue015"}:
            return "suspense"
        return "comeback"
    if chapter_index == 8:
        if cid <= "act4_ch08_cue004":
            return "comeback"
        return "suspense"

    # Ch 9: Hightower Strip-Sack & 20-28 -> climax + comeback
    if chapter_index == 9:
        if cid <= "act5_ch09_cue009":
            return "climax"
        return "comeback"

    # Ch 10: Freeman/Julio surge -> despair; Shanahan error & Flowers 12-yd sack -> climax; punt to NE 9 -> comeback
    if chapter_index == 10:
        if cid <= "act5_ch10_cue005":
            return "despair"
        if cid <= "act5_ch10_cue013":
            return "climax"
        return "comeback"

    # Ch 11: 91-yard miracle catch & 28-28 tie -> climax
    if chapter_index == 11:
        return "climax"

    # Ch 12: OT coin toss (cue001-003) -> suspense; OT march (cue004-012) -> climax; Walk-off (cue013+) -> celebration (cue017 Falcons agony -> despair)
    if chapter_index == 12:
        if cid <= "act6_ch12_cue003":
            return "suspense"
        if cid <= "act6_ch12_cue012":
            return "climax"
        if cid == "act6_ch12_cue017":
            return "despair"
        return "celebration"

    # Ch 13: Post-game legacy -> celebration (with tragic Falcon/Ryan cues -> despair/comeback)
    if cid in {"act7_ch13_cue007", "act7_ch13_cue012"}:
        return "despair"
    if cid in {"act7_ch13_cue001", "act7_ch13_cue002", "act7_ch13_cue003"}:
        return "comeback"
    return "celebration"


class WritersRoomStateGraph:
    """4-role cyclic documentary writers' room built on ``langgraph.graph.StateGraph``."""

    def __init__(
        self,
        glossary_guard: Optional[NFLVietnameseGlossaryGuard] = None,
        causal_graph: Optional[TemporalCausalStoryGraph] = None,
        quote_engine: Optional[DocumentaryQuoteAndResearchEngine] = None,
        gemini_model: str = DEFAULT_GEMINI_WRITER_MODEL,
    ) -> None:
        self.glossary_guard = glossary_guard or NFLVietnameseGlossaryGuard()
        self.causal_graph = causal_graph or TemporalCausalStoryGraph()
        self.quote_engine = quote_engine or DocumentaryQuoteAndResearchEngine()
        self.gemini_model = gemini_model
        self._compiled_graph: Optional[Any] = None

    def _showrunner_node(self, state: WritersRoomState) -> WritersRoomState:
        wpa = abs(float(state.get("wpa_delta", 0.0)))
        leverage = "CLIMAX_SPIKE" if wpa >= 0.10 else ("HIGH_LEVERAGE" if wpa >= 0.03 else "NARRATIVE_BUILD")
        role, notes = assign_voice_role_and_director_notes(
            cue_id=state.get("cue_id", ""),
            visual_type=state.get("visual_type", "turf_canvas"),
            title=state.get("title", ""),
            act_index=int(state.get("act_index", 1)),
            chapter_index=int(state.get("chapter_index", 1)),
            tension_level=9.5 if leverage == "CLIMAX_SPIKE" else 6.5,
        )
        mood = resolve_v8_bgm_mood(
            cue_id=state.get("cue_id", ""),
            act_index=int(state.get("act_index", 1)),
            chapter_index=int(state.get("chapter_index", 1)),
            score=state.get("score", "NE 0 - ATL 0"),
        )
        trace = list(state.get("sop_trace", []))
        trace.append(f"Showrunner[{self.gemini_model}]: leverage={leverage} role={role} mood={mood}")
        return {
            **state,
            "leverage_tier": leverage,
            "voice_role": role,
            "bgm_mood": mood,
            "director_notes": notes,
            "sop_trace": trace,
        }

    def _charon_xo_analyst_node(self, state: WritersRoomState) -> WritersRoomState:
        ctx = self.causal_graph.query_active_causal_context(
            clock_str=state.get("clock", "Q1 15:00"),
            act_index=int(state.get("act_index", 1)),
            telemetry_phase=state.get("telemetry_phase", "in_game"),
            cue_id=state.get("cue_id"),
        )
        snaps = ctx.get("cumulative_falcons_def_snaps", 0)
        brief = (
            f"Active causal nodes={ctx['active_node_count']} | "
            f"ATL cumulative defensive snaps={snaps} | "
            f"direct_nodes={ctx['direct_cue_nodes']}"
        )
        trace = list(state.get("sop_trace", []))
        trace.append(f"Charon_XO_Analyst: {brief}")
        return {
            **state,
            "causal_context": ctx,
            "tactical_brief": brief,
            "sop_trace": trace,
        }

    def _puck_storyteller_node(self, state: WritersRoomState) -> WritersRoomState:
        quotes = self.quote_engine.get_quotes_for_cue(
            cue_id=state.get("cue_id", ""),
            clock_str=state.get("clock", "Q1 15:00"),
            act_index=int(state.get("act_index", 1)),
            telemetry_phase=state.get("telemetry_phase", "in_game"),
        )
        text = state.get("narration_text", "")
        rev = int(state.get("revision_count", 0))
        # On revision cycle, deterministically scrub any detected soccer calques or #81 Amendola errors
        if state.get("violations"):
            text = self.glossary_guard.sanitize_text(text, cue_id=state.get("cue_id", "ad_hoc"))
            rev += 1

        trace = list(state.get("sop_trace", []))
        trace.append(f"Puck_Storyteller: quotes={len(quotes)} rev={rev}")
        return {
            **state,
            "verified_quotes": quotes,
            "narration_text": text,
            "revision_count": rev,
            "sop_trace": trace,
        }

    def _glossary_pbp_critic_node(self, state: WritersRoomState) -> WritersRoomState:
        found = self.glossary_guard.scan_text(
            state.get("narration_text", ""),
            cue_id=state.get("cue_id", "ad_hoc"),
        )
        v_dicts = [v.model_dump() for v in found]
        approved = len(v_dicts) == 0
        trace = list(state.get("sop_trace", []))
        trace.append(f"Glossary_PBP_Critic[{DEFAULT_GEMINI_CRITIC_MODEL}]: violations={len(v_dicts)} approved={approved}")
        return {
            **state,
            "violations": v_dicts,
            "approved": approved,
            "sop_trace": trace,
        }

    @staticmethod
    def _route_after_critic(state: WritersRoomState) -> str:
        if state.get("approved", False):
            return "approved"
        if int(state.get("revision_count", 0)) >= int(state.get("max_revisions", 2)):
            return "max_revisions_reached"
        return "revise"

    def compile_graph(self) -> Any:
        """Compile and cache the real ``langgraph.graph.StateGraph`` state machine."""
        if self._compiled_graph is not None:
            return self._compiled_graph

        from langgraph.graph import END, StateGraph

        workflow = StateGraph(WritersRoomState)
        workflow.add_node("Showrunner", self._showrunner_node)
        workflow.add_node("Charon_XO_Analyst", self._charon_xo_analyst_node)
        workflow.add_node("Puck_Storyteller", self._puck_storyteller_node)
        workflow.add_node("Glossary_PBP_Critic", self._glossary_pbp_critic_node)

        workflow.set_entry_point("Showrunner")
        workflow.add_edge("Showrunner", "Charon_XO_Analyst")
        workflow.add_edge("Charon_XO_Analyst", "Puck_Storyteller")
        workflow.add_edge("Puck_Storyteller", "Glossary_PBP_Critic")
        workflow.add_conditional_edges(
            "Glossary_PBP_Critic",
            self._route_after_critic,
            {
                "approved": END,
                "max_revisions_reached": END,
                "revise": "Puck_Storyteller",
            },
        )
        self._compiled_graph = workflow.compile()
        return self._compiled_graph

    def invoke_cue(self, cue_state: WritersRoomState) -> WritersRoomState:
        """Execute the compiled 4-node ``langgraph`` state machine on a single cue."""
        app = self.compile_graph()
        init_state: WritersRoomState = {
            "revision_count": 0,
            "max_revisions": 2,
            "sop_trace": [],
            **cue_state,
        }
        result: WritersRoomState = app.invoke(init_state)
        return result


# ===========================================================================
# 5. Fast Script Enrichment & Full OSS Verification Entrypoints
# ===========================================================================

_SINGLETON_GUARD: Optional[NFLVietnameseGlossaryGuard] = None
_SINGLETON_CAUSAL: Optional[TemporalCausalStoryGraph] = None
_SINGLETON_QUOTES: Optional[DocumentaryQuoteAndResearchEngine] = None


def enrich_scenes_with_v8_storyline(
    scenes: Sequence[Any],
    multi_voice: bool = False,
    validate_glossary: bool = True,
) -> GlossaryAuditReport:
    """Fast (<15ms) deterministic V8 storyline enrichment & glossary gate for all 198 ``SceneCue``s."""
    global _SINGLETON_GUARD, _SINGLETON_CAUSAL, _SINGLETON_QUOTES
    if _SINGLETON_GUARD is None:
        _SINGLETON_GUARD = NFLVietnameseGlossaryGuard()
    if _SINGLETON_CAUSAL is None:
        _SINGLETON_CAUSAL = TemporalCausalStoryGraph()
    if _SINGLETON_QUOTES is None:
        _SINGLETON_QUOTES = DocumentaryQuoteAndResearchEngine()
    guard = _SINGLETON_GUARD
    causal = _SINGLETON_CAUSAL
    quotes_engine = _SINGLETON_QUOTES

    for sc in scenes:
        telem = sc.telemetry
        a_meta = sc.audio_meta
        clock_str = str(telem.get("clock", telem.get("game_clock", "Q1 15:00")))
        phase = str(telem.get("telemetry_phase", "in_game"))
        tension = float(telem.get("tension_level", 6.0))

        role, notes = assign_voice_role_and_director_notes(
            cue_id=sc.cue_id,
            visual_type=sc.visual_type,
            title=sc.title,
            act_index=sc.act_index,
            chapter_index=sc.chapter_index,
            tension_level=tension,
        )
        mood = resolve_v8_bgm_mood(
            cue_id=sc.cue_id,
            act_index=sc.act_index,
            chapter_index=sc.chapter_index,
            score=str(telem.get("score", "NE 0 - ATL 0")),
            tension_level=tension,
        )

        a_meta["voice_role"] = role
        a_meta["director_notes"] = notes
        a_meta["bgm_mood"] = mood
        a_meta["music_bed"] = mood

        if multi_voice:
            sc.speaker = role
        else:
            sc.speaker = "Fenrir"

        causal_ctx = causal.query_active_causal_context(
            clock_str=clock_str,
            act_index=sc.act_index,
            telemetry_phase=phase,
            cue_id=sc.cue_id,
        )
        matched_quotes = quotes_engine.get_quotes_for_cue(
            cue_id=sc.cue_id,
            clock_str=clock_str,
            act_index=sc.act_index,
            telemetry_phase=phase,
        )
        telem["falcons_def_snaps_cum"] = causal_ctx["cumulative_falcons_def_snaps"]
        if causal_ctx["direct_cue_nodes"]:
            a_meta.setdefault("causal_nodes", causal_ctx["direct_cue_nodes"])
        if matched_quotes:
            a_meta.setdefault("verified_quote_ids", [q["quote_id"] for q in matched_quotes])

    return guard.audit_script(
        scenes,
        enforce_word_envelope=True,
        raise_on_violation=validate_glossary,
    )


def verify_storyline_oss_arsenal() -> Dict[str, Any]:
    """Verify every installed Phase 15 Storyline OSS package & V8 integration contract."""
    guard = NFLVietnameseGlossaryGuard()
    causal = TemporalCausalStoryGraph(persist_cache=True)
    research = DocumentaryQuoteAndResearchEngine()
    writers_room = WritersRoomStateGraph(
        glossary_guard=guard,
        causal_graph=causal,
        quote_engine=research,
    )

    instructor_bundle = guard.build_instructor_schema_bundle()
    pai_agent = guard.build_pydantic_ai_critic_agent()
    episodes = causal.to_graphiti_episodes()
    lightrag_meta = causal.build_lightrag_adapter_metadata()
    research_meta = research.build_research_stack_adapters()
    dspy_sig = build_dspy_cue_signature()
    metagpt_meta = bind_metagpt_writers_room_sop()

    import nflreadpy
    import polars as pl

    sample_result = writers_room.invoke_cue(
        {
            "cue_id": "act5_ch09_cue004",
            "act_index": 5,
            "chapter_index": 9,
            "visual_type": "telestrator",
            "title": "The Strip-Sack: The Turning Point",
            "clock": "Q4 8:31",
            "score": "NE 12 - ATL 28",
            "telemetry_phase": "in_game",
            "wpa_delta": 0.039,
            "narration_text": (
                "Với sải chân dũng mãnh và tốc độ bùng nổ kinh hoàng, trung vệ Dont'a Hightower lao thẳng vào "
                "Matt Ryan như một quả tên lửa tầm nhiệt từ góc mù biên phải. Quarterback của Atlanta hoàn toàn "
                "không kịp trở tay khi còn đang mải quan sát đường chạy dọc sân của Aldrick Robinson ở phía xa."
            ),
        }
    )

    nfl_ver = getattr(nflreadpy, "__version__", "installed")
    pl_ver = getattr(pl, "__version__", "installed")
    approved = bool(sample_result.get("approved", False))
    all_passed = bool(
        guard.banned_terms_count >= 42
        and pai_agent is not None
        and len(episodes) >= 12
        and lightrag_meta.get("query_mode") == "hybrid"
        and research_meta.get("verified_quotes_loaded", 0) >= 8
        and metagpt_meta.get("sop_task_count", 0) == 4
        and approved
    )
    return {
        "all_passed": all_passed,
        "pydantic_glossary_rules": guard.banned_terms_count,
        "instructor": str(instructor_bundle["version"]),
        "pydantic_ai_agent_ready": pai_agent is not None,
        "graphiti_episodes": len(episodes),
        "graphiti_bitemporal_edges": episodes[0].get("bitemporal_edge_count", 0) if episodes else 0,
        "lightrag": lightrag_meta,
        "research_stack": research_meta,
        "dspy_signature": dspy_sig.__name__,
        "metagpt_sop": metagpt_meta,
        "nflreadpy_version": nfl_ver if isinstance(nfl_ver, str) else "installed",
        "polars_version": pl_ver if isinstance(pl_ver, str) else "installed",
        "langgraph_sample_approved": approved,
        "langgraph_sample_revisions": sample_result.get("revision_count", 0),
    }
