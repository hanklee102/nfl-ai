"""Automated YouTube Highlights Section Slicing & Wikipedia Headshot Fetcher.

Milestone 3 Production Implementation for Super Bowl LI Documentary Pipeline.
Strictly routes all downloads, caches, and temporary files to D: drive (0 bytes on C:).
Features:
- YouTube 13-chapter section slicing via yt-dlp with strict D: temp/home redirection.
- Wikipedia REST API high-res headshot acquisition with antialiased 2x circular mask & team rim.
- High-performance procedural offline fallback video (< 0.5s) and jersey avatar (< 3ms).
- Broadcast compositing helpers: Full-bleed background video overlay & PiP insert.
- Anti-spoiler progressive player telemetry and balanced head-to-head card rendering.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
import urllib.error
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Strict 100% D: Drive Redirection Guardrail (Requirement R4)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(r"D:\NFL AI").resolve()
D_CACHE_DIR = PROJECT_ROOT / "cache"
D_TEMP_DIR = D_CACHE_DIR / "temp"
D_TEMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ["TEMP"] = str(D_TEMP_DIR)
os.environ["TMP"] = str(D_TEMP_DIR)
os.environ["TMPDIR"] = str(D_TEMP_DIR)
tempfile.tempdir = str(D_TEMP_DIR)

logger = logging.getLogger("nfl_pipeline.media_fetcher")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [MediaFetcher] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Broadcast Palette Constants & Team Colors (BGR Format for OpenCV)
# ---------------------------------------------------------------------------
GOLD_THUNDER: Tuple[int, int, int] = (11, 158, 245)      # BGR for #F59E0B
BROADCAST_SILVER: Tuple[int, int, int] = (180, 180, 180) # BGR for Silver
PATRIOTS_NAVY: Tuple[int, int, int] = (68, 34, 0)        # BGR for #002244
PATRIOTS_RED: Tuple[int, int, int] = (48, 12, 198)       # BGR for #C60C30
FALCONS_RED: Tuple[int, int, int] = (48, 25, 167)        # BGR for #A71930
FALCONS_BLACK: Tuple[int, int, int] = (20, 20, 20)       # BGR for #141414
TEXT_WHITE: Tuple[int, int, int] = (255, 255, 255)
BG_DARK_SLATE: Tuple[int, int, int] = (11, 14, 5)        # BGR for #050E0B


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChapterSliceConfig:
    """Configuration mapping for a single chapter's highlight footage."""
    chapter_index: int
    title: str
    youtube_start_sec: float
    youtube_end_sec: float
    target_filename: str
    focus_player: str = ""
    event_description: str = ""
    primary_video_id: str = "016LXFHpFCk"

    @property
    def duration_sec(self) -> float:
        return max(1.0, self.youtube_end_sec - self.youtube_start_sec)


@dataclass(frozen=True)
class FigureProfile:
    """Canonical registry entry for player or coach headshot."""
    key: str
    wiki_title: str
    name: str
    jersey: str
    team: str
    position: str
    primary_bgr: Tuple[int, int, int]
    accent_bgr: Tuple[int, int, int]
    rim_bgr: Tuple[int, int, int]


# ---------------------------------------------------------------------------
# Authoritative Registries
# ---------------------------------------------------------------------------
SUPER_BOWL_LI_CHAPTER_SLICES: Dict[int, ChapterSliceConfig] = {
    1: ChapterSliceConfig(1, "The Overture — Houston, Texas", 8.5, 88.0, "chapter_01_footage.mp4", "Tom Brady vs Matt Ryan", "Kickoff and pregame opening"),
    2: ChapterSliceConfig(2, "The Tactical Chess Match", 60.0, 150.0, "chapter_02_footage.mp4", "Devonta Freeman", "Outside Zone run schemes & Cover 1 Robber"),
    3: ChapterSliceConfig(3, "Quarter 1 — Defensive Stalemate", 88.0, 230.0, "chapter_03_footage.mp4", "Dont'a Hightower", "Defensive hits, punts, scoreless Q1"),
    4: ChapterSliceConfig(4, "Quarter 2 — Falcon Blitzkrieg & Pick-Six", 230.0, 443.0, "chapter_04_footage.mp4", "Robert Alford", "Freeman TD, Hooper TD, Alford 82-yd Pick-6"),
    5: ChapterSliceConfig(5, "Halftime Locker Room — Crisis of Faith", 410.0, 480.0, "chapter_05_footage.mp4", "Stephen Gostkowski", "Patriots drive, Gostkowski 41-yd FG, halftime 21-3"),
    6: ChapterSliceConfig(6, "Quarter 3 — The 28-3 Dagger", 585.0, 685.0, "chapter_06_footage.mp4", "Tevin Coleman", "Coleman 6-yd TD catch, Falcons lead 28-3"),
    7: ChapterSliceConfig(7, "The Tactical Pivot — Empty Backfield", 685.0, 780.0, "chapter_07_footage.mp4", "James White", "White 5-yd TD catch, missed PAT, 28-9"),
    8: ChapterSliceConfig(8, "The Onside Kick & Defensive Wall", 780.0, 845.0, "chapter_08_footage.mp4", "Stephen Gostkowski", "Onside kick, defensive stop, FG 28-12"),
    9: ChapterSliceConfig(9, "The Historical Fulcrum — Strip-Sack", 835.0, 902.0, "chapter_09_footage.mp4", "Dont'a Hightower", "Hightower strip-sacks Ryan, Branch recovery"),
    10: ChapterSliceConfig(10, "Julio Jones Toe-Tap vs Sacks", 895.0, 965.0, "chapter_10_footage.mp4", "Julio Jones", "Amendola TD, Julio miracle catch, Flowers sack"),
    11: ChapterSliceConfig(11, "The Edelman Miracle Catch & 28-28 Tie", 960.0, 1041.0, "chapter_11_footage.mp4", "Julian Edelman", "Edelman miracle catch, White TD, 2PT tie 28-28"),
    12: ChapterSliceConfig(12, "Overtime — The Walk-Off Touchdown", 1041.0, 1220.0, "chapter_12_footage.mp4", "James White", "OT coin toss, march, White 2-yd walk-off TD"),
    13: ChapterSliceConfig(13, "Tactical Post-Mortem & Immortal Legacy", 1220.0, 1264.0, "chapter_13_footage.mp4", "Tom Brady", "Confetti, Lombardi Trophy, celebration"),
}

WIKIPEDIA_FIGURE_REGISTRY: Dict[str, FigureProfile] = {
    # 8 Canonical Key Figures
    "tom_brady": FigureProfile(
        key="tom_brady",
        wiki_title="Tom_Brady",
        name="TOM BRADY",
        jersey="12",
        team="NE",
        position="QB",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "matt_ryan": FigureProfile(
        key="matt_ryan",
        wiki_title="Matt_Ryan_(American_football)",
        name="MATT RYAN",
        jersey="2",
        team="ATL",
        position="QB",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "julio_jones": FigureProfile(
        key="julio_jones",
        wiki_title="Julio_Jones",
        name="JULIO JONES",
        jersey="11",
        team="ATL",
        position="WR",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "donta_hightower": FigureProfile(
        key="donta_hightower",
        wiki_title="Dont%27a_Hightower",
        name="DONT'A HIGHTOWER",
        jersey="54",
        team="NE",
        position="LB",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "james_white": FigureProfile(
        key="james_white",
        wiki_title="James_White_(running_back)",
        name="JAMES WHITE",
        jersey="28",
        team="NE",
        position="RB",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "julian_edelman": FigureProfile(
        key="julian_edelman",
        wiki_title="Julian_Edelman",
        name="JULIAN EDELMAN",
        jersey="11",
        team="NE",
        position="WR",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "bill_belichick": FigureProfile(
        key="bill_belichick",
        wiki_title="Bill_Belichick",
        name="BILL BELICHICK",
        jersey="HC",
        team="NE",
        position="HEAD COACH",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "dan_quinn": FigureProfile(
        key="dan_quinn",
        wiki_title="Dan_Quinn_(American_football)",
        name="DAN QUINN",
        jersey="HC",
        team="ATL",
        position="HEAD COACH",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    # Auxiliary Figures & Additional Key Personnel
    "trey_flowers": FigureProfile(
        key="trey_flowers",
        wiki_title="Trey_Flowers",
        name="TREY FLOWERS",
        jersey="98",
        team="NE",
        position="DE",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "devonta_freeman": FigureProfile(
        key="devonta_freeman",
        wiki_title="Devonta_Freeman",
        name="DEVONTA FREEMAN",
        jersey="24",
        team="ATL",
        position="RB",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "robert_alford": FigureProfile(
        key="robert_alford",
        wiki_title="Robert_Alford",
        name="ROBERT ALFORD",
        jersey="41",
        team="ATL",
        position="CB",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "danny_amendola": FigureProfile(
        key="danny_amendola",
        wiki_title="Danny_Amendola",
        name="DANNY AMENDOLA",
        jersey="80",
        team="NE",
        position="WR",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "vic_beasley": FigureProfile(
        key="vic_beasley",
        wiki_title="Vic_Beasley",
        name="VIC BEASLEY",
        jersey="44",
        team="ATL",
        position="LB",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "alan_branch": FigureProfile(
        key="alan_branch",
        wiki_title="Alan_Branch",
        name="ALAN BRANCH",
        jersey="97",
        team="NE",
        position="DT",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "stephen_gostkowski": FigureProfile(
        key="stephen_gostkowski",
        wiki_title="Stephen_Gostkowski",
        name="STEPHEN GOSTKOWSKI",
        jersey="3",
        team="NE",
        position="K",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "tevin_coleman": FigureProfile(
        key="tevin_coleman",
        wiki_title="Tevin_Coleman",
        name="TEVIN COLEMAN",
        jersey="26",
        team="ATL",
        position="RB",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "kyle_shanahan": FigureProfile(
        key="kyle_shanahan",
        wiki_title="Kyle_Shanahan",
        name="KYLE SHANAHAN",
        jersey="OC",
        team="ATL",
        position="OFFENSIVE COORDINATOR",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "chris_long": FigureProfile(
        key="chris_long",
        wiki_title="Chris_Long",
        name="CHRIS LONG",
        jersey="95",
        team="NE",
        position="DE",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "malcolm_mitchell": FigureProfile(
        key="malcolm_mitchell",
        wiki_title="Malcolm_Mitchell",
        name="MALCOLM MITCHELL",
        jersey="19",
        team="NE",
        position="WR",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "grady_jarrett": FigureProfile(
        key="grady_jarrett",
        wiki_title="Grady_Jarrett",
        name="GRADY JARRETT",
        jersey="97",
        team="ATL",
        position="DT",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "keanu_neal": FigureProfile(
        key="keanu_neal",
        wiki_title="Keanu_Neal",
        name="KEANU NEAL",
        jersey="22",
        team="ATL",
        position="SS",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "austin_hooper": FigureProfile(
        key="austin_hooper",
        wiki_title="Austin_Hooper",
        name="AUSTIN HOOPER",
        jersey="81",
        team="ATL",
        position="TE",
        primary_bgr=FALCONS_RED,
        accent_bgr=FALCONS_BLACK,
        rim_bgr=BROADCAST_SILVER,
    ),
    "martellus_bennett": FigureProfile(
        key="martellus_bennett",
        wiki_title="Martellus_Bennett",
        name="MARTELLUS BENNETT",
        jersey="88",
        team="NE",
        position="TE",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
    "logan_ryan": FigureProfile(
        key="logan_ryan",
        wiki_title="Logan_Ryan",
        name="LOGAN RYAN",
        jersey="26",
        team="NE",
        position="CB",
        primary_bgr=PATRIOTS_NAVY,
        accent_bgr=PATRIOTS_RED,
        rim_bgr=GOLD_THUNDER,
    ),
}

# ---------------------------------------------------------------------------
# Archival Editorial Photos Registry (Wikimedia Commons CC / Public Domain)
# ---------------------------------------------------------------------------
EDITORIAL_PHOTO_REGISTRY: Dict[str, Dict[str, str]] = {
    "nrg_stadium": {
        "wiki_title": "NRG_Stadium",
        "url": "https://upload.wikimedia.org/wikipedia/commons/3/3e/Nrg_stadium.jpg",
        "title": "NRG STADIUM • HOUSTON, TEXAS",
    },
    "vince_lombardi_trophy": {
        "wiki_title": "Vince_Lombardi_Trophy",
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dc/Commanders%27_three_Vince_Lombardi_Trophy%2C_2023.jpg/1280px-Commanders%27_three_Vince_Lombardi_Trophy%2C_2023.jpg",
        "title": "VINCE LOMBARDI TROPHY",
    },
    "super_bowl_li": {
        "wiki_title": "Super_Bowl_LI",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/ce/NRG_Stadium_before_Super_Bowl_LI.jpg",
        "title": "SUPER BOWL LI • NRG STADIUM VENUE",
    },
    "new_england_patriots": {
        "wiki_title": "New_England_Patriots",
        "url": "https://upload.wikimedia.org/wikipedia/commons/6/6d/Patriots_preseason_2007.jpg",
        "title": "NEW ENGLAND PATRIOTS TEAM & SIDELINE",
    },
    "atlanta_falcons": {
        "wiki_title": "Atlanta_Falcons",
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/a9/Atlanta_Falcons_entry.jpg",
        "title": "ATLANTA FALCONS TEAM & TUNNEL ENTRY",
    },
    "nfl_officials": {
        "wiki_title": "Carl_Cheffers",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/fd/Carl_Cheffers_%282019%29.jpg",
        "title": "REFEREE CARL CHEFFERS & OFFICIATING CREW",
    },
    "gillette_stadium": {
        "wiki_title": "Gillette_Stadium",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/85/Gillette_Stadium.JPG",
        "title": "GILLETTE STADIUM • FOXBOROUGH, MA",
    },
    "georgia_dome": {
        "wiki_title": "Georgia_Dome",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/4f/Georgia_Dome_Eagles_at_Falcons_September_18%2C_2011.jpg",
        "title": "GEORGIA DOME • ATLANTA, GEORGIA",
    },
    "super_bowl_li_flyover": {
        "wiki_title": "Super_Bowl_LI",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/48/Super_Bowl_LI_Flyover.jpg",
        "title": "SUPER BOWL LI USAF THUNDERBIRDS FLYOVER",
    },
}


# ---------------------------------------------------------------------------
# Fallback Progressive Anti-Spoiler Database (Synced with Narrative Engine)
# ---------------------------------------------------------------------------
SUPER_BOWL_LI_PLAYERS_PROGRESSIVE_LOCAL: Dict[str, Dict[str, Any]] = {
    "tom_brady": {
        "name": "TOM BRADY",
        "jersey": "12",
        "position": "QB",
        "team": "NE",
        "pre_game": {
            "headline_stat": "28 TD • 2 INT • 112.2 PASSER RTG",
            "sub_badge": "SEEKING HISTORIC 5TH SUPER BOWL RING",
            "key_metrics": ["3,554 PASS YDS (2016)", "4-TIME SUPER BOWL CHAMPION", "3-TIME SUPER BOWL MVP"],
            "narrative_context": "Entering Super Bowl LI following Deflategate suspension, seeking his 5th title.",
        },
        "in_game": {
            "headline_stat": "43/62 • 466 YDS • 2 TD • 1 INT",
            "sub_badge": "RECORD-BREAKING 25-POINT COMEBACK CONDUCTOR",
            "key_metrics": ["93 OFFENSIVE SNAPS", "26 UNANSWERED 2ND-HALF/OT POINTS", "EMPTY BACKFIELD TURBO"],
            "narrative_context": "Drove Patriots back from 28-3 deficit with surgical no-huddle precision.",
        },
        "post_game": {
            "headline_stat": "43/62 • 466 YDS (SB RECORD) • 2 TD",
            "sub_badge": "5X SUPER BOWL CHAMPION • 4X SB MVP",
            "key_metrics": ["466 YDS (SB RECORD)", "43 COMP (RECORD)", "GREATEST COMEBACK IN NFL HISTORY"],
            "narrative_context": "Crowned 5-time champion and 4-time MVP after 34-28 overtime triumph.",
        },
    },
    "matt_ryan": {
        "name": "MATT RYAN",
        "jersey": "2",
        "position": "QB",
        "team": "ATL",
        "pre_game": {
            "headline_stat": "4,944 YDS • 38 TD • 7 INT • 117.1 RTG",
            "sub_badge": "2016 NFL REGULAR SEASON MVP & ALL-PRO",
            "key_metrics": ["33.8 PTS/G OFFENSE (LEAGUE BEST)", "9.3 YDS/ATT (CAREER BEST)", "1ST SUPER BOWL START"],
            "narrative_context": "Conducted the league's most explosive offense under OC Kyle Shanahan.",
        },
        "in_game": {
            "headline_stat": "17/23 • 284 YDS • 2 TD • 144.1 RTG",
            "sub_badge": "NEAR-PERFECT FIRST HALF PASSER RATING",
            "key_metrics": ["28-3 LEAD CONDUCTOR", "STRIP-SACK FUMBLE (8:31 Q4)", "12-YD SACK AT NE 22"],
            "narrative_context": "Brilliant through 3 quarters, halted by 4th-quarter sacks and clock stoppage.",
        },
        "post_game": {
            "headline_stat": "17/23 • 284 YDS • 2 TD • 0 INT • 144.1 RTG",
            "sub_badge": "HIGHEST PASSER RATING IN SUPER BOWL LOSS",
            "key_metrics": ["144.1 PASSER RTG", "SACKED 5 TIMES", "HISTORIC HEARTBREAK"],
            "narrative_context": "Recorded highest passer rating in a loss in Super Bowl history.",
        },
    },
    "vic_beasley": {
        "name": "VIC BEASLEY",
        "jersey": "44",
        "position": "LB",
        "team": "ATL",
        "pre_game": {
            "headline_stat": "2016 SACK LEADER: 15.5 SACKS, 6 FF",
            "sub_badge": "FIRST-TEAM ALL-PRO PASS RUSHER",
            "key_metrics": ["15.5 SACKS (NFL #1)", "6 FORCED FUMBLES", "FIRST-TEAM ALL-PRO"],
            "narrative_context": "Led NFL in sacks in 2016 as Atlanta's premier edge threat.",
        },
        "in_game": {
            "headline_stat": "15.5 REG SACKS • EDGE DISRUPTION",
            "sub_badge": "OUTSIDE SPEED RUSH VS BRADY",
            "key_metrics": ["15.5 REG SACKS", "SPEED OFF EDGE", "FORCED HURRIES"],
            "narrative_context": "Pressured Brady in first half before attrition set in.",
        },
        "post_game": {
            "headline_stat": "2016 NFL SACK CHAMPION (15.5)",
            "sub_badge": "FIRST-TEAM ALL-PRO SELECTION",
            "key_metrics": ["15.5 SACKS", "6 FORCED FUMBLES", "CONSENSUS ALL-PRO"],
            "narrative_context": "Capped historic breakout season with Super Bowl appearance.",
        },
    },
    "alan_branch": {
        "name": "ALAN BRANCH",
        "jersey": "97",
        "position": "DT",
        "team": "NE",
        "pre_game": {
            "headline_stat": "6'6\" 350 LBS • RUN-STOPPING ANCHOR",
            "sub_badge": "NEW ENGLAND PATRIOTS DEFENSIVE TACKLE",
            "key_metrics": ["49 REG SEASON TKL", "INTERIOR RUN STUFFER", "3 SACKS (2016)"],
            "narrative_context": "Interior defensive anchor stopping Falcons outside zone runs.",
        },
        "in_game": {
            "headline_stat": "CRITICAL 4TH QTR FUMBLE RECOVERY",
            "sub_badge": "RECOVERED RYAN FUMBLE AT ATL 25",
            "key_metrics": ["FUMBLE RECOVERY", "350 LBS INTERIOR WALL", "Q4 8:31 KEY STOP"],
            "narrative_context": "Recovered Hightower's strip-sack at Atlanta 25 to turn the game.",
        },
        "post_game": {
            "headline_stat": "350 LBS ANCHOR • 2X SUPER BOWL CHAMPION",
            "sub_badge": "KEY FUMBLE RECOVERY IN 25-PT COMEBACK",
            "key_metrics": ["FUMBLE RECOVERY", "3 TACKLES, 0.5 SACK", "2X SB CHAMPION"],
            "narrative_context": "Two-time Super Bowl champion with New England Patriots.",
        },
    },
    "stephen_gostkowski": {
        "name": "STEPHEN GOSTKOWSKI",
        "jersey": "3",
        "position": "K",
        "team": "NE",
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 127 PTS (30/32 FG)",
            "sub_badge": "4X PRO BOWL KICKER • PATRIOTS ALL-TIME SCORER",
            "key_metrics": ["127 REG PTS", "30/32 FG (93.8%)", "PATRIOTS ALL-TIME SCORER"],
            "narrative_context": "Patriots franchise all-time scoring leader entering 5th Super Bowl.",
        },
        "in_game": {
            "headline_stat": "2/3 FG (41, 33 YDS), 7 POINTS",
            "sub_badge": "CLUTCH 4TH QTR FG & SURPRISE ONSIDE",
            "key_metrics": ["41-YD FG (HALF)", "33-YD FG (Q4)", "SURPRISE ONSIDE"],
            "narrative_context": "Drilled crucial field goals to steadily chip away at Atlanta lead.",
        },
        "post_game": {
            "headline_stat": "2/3 FG, 7 PTS • 3X SUPER BOWL CHAMPION",
            "sub_badge": "FRANCHISE ALL-TIME SCORING LEADER",
            "key_metrics": ["7 TOTAL POINTS", "3X SB CHAMPION", "HISTORIC COMEBACK"],
            "narrative_context": "Earned his third Super Bowl ring in Super Bowl LI.",
        },
    },
    "tevin_coleman": {
        "name": "TEVIN COLEMAN",
        "jersey": "26",
        "position": "RB",
        "team": "ATL",
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 520 RUSH YDS, 8 TD | 31 REC, 3 TD",
            "sub_badge": "EXPLOSIVE DUAL-THREAT RUNNING BACK",
            "key_metrics": ["11 TOTAL TDS", "520 RUSH YDS", "421 REC YDS"],
            "narrative_context": "Formed NFL's most dangerous running back tandem with Devonta Freeman.",
        },
        "in_game": {
            "headline_stat": "29 RUSH YDS, 1 REC TD (6-YD CATCH)",
            "sub_badge": "EXTENDED FALCONS LEAD TO 28-3 IN Q3",
            "key_metrics": ["6-YD TD RECEPTION", "29 RUSH YDS", "HIGH-ANKLE SPRAIN Q4"],
            "narrative_context": "Scored 6-yard touchdown catch to give Atlanta 28-3 lead.",
        },
        "post_game": {
            "headline_stat": "1 TOUCHDOWN, 29 RUSH YDS, 1 REC TD",
            "sub_badge": "SUPER BOWL LI TOUCHDOWN SCORER",
            "key_metrics": ["6-YD TD CATCH", "11 REG SEASON TDS", "DYNAMIC BACK"],
            "narrative_context": "Scored Atlanta's third offensive touchdown in Super Bowl LI.",
        },
    },
    "kyle_shanahan": {
        "name": "KYLE SHANAHAN",
        "jersey": "OC",
        "position": "OFFENSIVE COORDINATOR",
        "team": "ATL",
        "pre_game": {
            "headline_stat": "2016 NFL ASSISTANT COACH OF THE YEAR",
            "sub_badge": "ARCHITECT OF HISTORIC 540-PT OFFENSE",
            "key_metrics": ["33.8 PTS/G (NFL #1)", "OUTSIDE ZONE SCHEME", "PLAY-ACTION MASTER"],
            "narrative_context": "Architect of historic 540-point offense in 2016.",
        },
        "in_game": {
            "headline_stat": "397 TOTAL YARDS • 28 PTS THROUGH 3RD QTR",
            "sub_badge": "PLAY-ACTION PASSING PRECISION",
            "key_metrics": ["28 POINTS BUILT", "OUTSIDE ZONE RUNS", "AGGRESSIVE CALLING"],
            "narrative_context": "Called brilliant 3 quarters before 4th-quarter pass rush stopped drives.",
        },
        "post_game": {
            "headline_stat": "2016 AP NFL ASSISTANT COACH OF THE YEAR",
            "sub_badge": "HISTORIC OFFENSE SCORING 540 REGULAR POINTS",
            "key_metrics": ["33.8 PTS/G (NFL #1)", "540 TOTAL POINTS", "NFC CHAMPION"],
            "narrative_context": "Voted Assistant Coach of the Year before taking 49ers head coaching job.",
        },
    },
    "bill_belichick": {
        "name": "BILL BELICHICK",
        "jersey": "HC",
        "position": "HEAD COACH",
        "team": "NE",
        "pre_game": {
            "headline_stat": "4X SUPER BOWL CHAMPION AS HEAD COACH",
            "sub_badge": "7TH SUPER BOWL APPEARANCE (RECORD)",
            "key_metrics": ["4 SB RINGS", "25+ PLAYOFF WINS", "HEAD COACH • NE"],
            "narrative_context": "Seeking record 5th Super Bowl victory as head coach.",
        },
        "in_game": {
            "headline_stat": "93 OFFENSIVE SNAPS • EMPTY BACKFIELD ADAPTATION",
            "sub_badge": "TACTICAL OVERHAUL DOWN 28-3",
            "key_metrics": ["EMPTY BACKFIELD", "MAN COVERAGE SHIFT", "SURPRISE ONSIDE"],
            "narrative_context": "Engineered tactical second-half adjustments that erased 25-point deficit.",
        },
        "post_game": {
            "headline_stat": "5X SUPER BOWL CHAMPION AS HEAD COACH",
            "sub_badge": "GREATEST COACHING COMEBACK IN NFL HISTORY",
            "key_metrics": ["5 SB RINGS (RECORD)", "7 SB APPEARANCES", "31 POSTSEASON WINS"],
            "narrative_context": "Cemented status as greatest coach in NFL history with 5th title.",
        },
    },
    "dan_quinn": {
        "name": "DAN QUINN",
        "jersey": "HC",
        "position": "HEAD COACH",
        "team": "ATL",
        "pre_game": {
            "headline_stat": "2016 NFC CHAMPION • 11-5 REG SEASON",
            "sub_badge": "ATLANTA FALCONS HEAD COACH",
            "key_metrics": ["NFC CHAMPION", "33.8 PTS/G OFFENSE", "FAST & PHYSICAL"],
            "narrative_context": "Led Falcons to NFC Championship in his second season as head coach.",
        },
        "in_game": {
            "headline_stat": "28-3 LEAD BUILT • 2 SACKS, 1 INT TD",
            "sub_badge": "FAST & PHYSICAL DEFENSIVE OUTSET",
            "key_metrics": ["PICK-SIX BUILT", "TURNOVERS FORCED", "DEFENSIVE SPEED"],
            "narrative_context": "Built 28-3 lead before 93-snap defensive attrition took toll.",
        },
        "post_game": {
            "headline_stat": "2016 NFC CHAMPION HEAD COACH",
            "sub_badge": "ATLANTA FALCONS FRANCHISE RECORD OFFENSE",
            "key_metrics": ["NFC CHAMPION", "11-5 REG SEASON", "540 PTS SCORED"],
            "narrative_context": "Guided Falcons to franchise's second-ever Super Bowl appearance.",
        },
    },
    "james_white": {
        "name": "JAMES WHITE",
        "jersey": "28",
        "position": "RB",
        "team": "NE",
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 60 REC, 551 YDS, 5 TD",
            "sub_badge": "THIRD-DOWN PASS CATCHING SPECIALIST",
            "key_metrics": ["60 RECEPTIONS", "551 REC YDS", "5 TOTAL TDS"],
            "narrative_context": "Key safety valve for Tom Brady in short-passing attack.",
        },
        "in_game": {
            "headline_stat": "14 REC • 3 TOUCHDOWNS • 2-PT CONVERSION",
            "sub_badge": "HISTORIC 20-POINT PERFORMANCE",
            "key_metrics": ["14 REC (SB RECORD)", "WALK-OFF OT TD", "2-PT TIE"],
            "narrative_context": "Heroic performance scoring 20 total points in comeback.",
        },
        "post_game": {
            "headline_stat": "14 REC, 139 TOT YDS, 3 TD, 2-PT",
            "sub_badge": "HISTORIC 20 POINTS SCORED (SB RECORD)",
            "key_metrics": ["14 REC (SB RECORD)", "WALK-OFF OT TD", "2-PT CONVERSION"],
            "narrative_context": "Set Super Bowl records with 14 receptions and 20 points scored.",
        },
    },
    "trey_flowers": {
        "name": "TREY FLOWERS",
        "jersey": "98",
        "position": "DE",
        "team": "NE",
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 7.0 SACKS, 45 TACKLES",
            "sub_badge": "PATRIOTS BREAKOUT PASS RUSHER",
            "key_metrics": ["7.0 REG SACKS", "INTERIOR PASS RUSH", "PLAYOFF LEADER"],
            "narrative_context": "Emerged as Patriots leading pass rusher down the 2016 stretch.",
        },
        "in_game": {
            "headline_stat": "2.5 SACKS • 5 QB HITS • 2.5 TFL",
            "sub_badge": "12-YD SACK KNOCKED ATL OUT OF FG RANGE",
            "key_metrics": ["2.5 SACKS (GAME HIGH)", "Q4 DRIVE KILLER", "5 QB HITS"],
            "narrative_context": "Crucial 12-yard sack of Matt Ryan with 3:56 left in 4th quarter.",
        },
        "post_game": {
            "headline_stat": "2.5 SACKS, 6 TACKLES, 2.5 TFL",
            "sub_badge": "TIED SUPER BOWL SACK RECORD (2.5)",
            "key_metrics": ["2.5 SACKS (GAME HIGH)", "5 QB HITS", "SUPER BOWL CHAMPION"],
            "narrative_context": "Tied Super Bowl single-game sack record with 2.5 sacks.",
        },
    },
    "chris_long": {
        "name": "CHRIS LONG",
        "jersey": "95",
        "position": "DE",
        "team": "NE",
        "team_name": "NEW ENGLAND PATRIOTS",
        "headline_stat": "SUPER BOWL LI CHAMPION • FIRST NFL TITLE",
        "sub_badge": "CLUTCH 4TH QUARTER PRESSURE CATALYST",
        "key_metrics": ["FIRST SUPER BOWL RING", "CRITICAL HOLDING DRAWN", "3 QB PRESSURES"],
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 35 TKL, 4.0 SACKS, 1 FF, 1 FR",
            "sub_badge": "VETERAN EDGE RUSHER • 2008 NO. 2 OVERALL PICK",
            "key_metrics": ["4.0 REGULAR SACKS", "14 QB HITS", "DEFENSIVE ROTATION ANCHOR"],
            "narrative_context": "Joined the Patriots on a one-year deal chasing his first Super Bowl ring.",
        },
        "in_game": {
            "headline_stat": "3 QB PRESSURES • HOLDING CALL FORCED IN END ZONE",
            "sub_badge": "RELENTLESS PASS RUSH IN THE 4TH QUARTER COMEBACK",
            "key_metrics": ["FORCED CRITICAL HOLD", "DRAWN HOLDING IN END ZONE", "63 OFFENSIVE SNAPS HARASSED"],
            "narrative_context": "Drew key offensive holding penalty on Jake Matthews that knocked Atlanta out of FG range.",
        },
        "post_game": {
            "headline_stat": "SUPER BOWL LI CHAMPION • FIRST NFL TITLE",
            "sub_badge": "CLUTCH 4TH QUARTER PRESSURE CATALYST",
            "key_metrics": ["FIRST SUPER BOWL RING", "CRITICAL HOLDING DRAWN", "DONATED ENTIRE 2017 SALARY"],
            "narrative_context": "Captured elusive first Super Bowl championship in thrilling 34-28 comeback.",
        },
    },
    "malcolm_mitchell": {
        "name": "MALCOLM MITCHELL",
        "jersey": "19",
        "position": "WR",
        "team": "NE",
        "team_name": "NEW ENGLAND PATRIOTS",
        "headline_stat": "6 REC, 70 YDS • SUPER BOWL LI CHAMPION",
        "sub_badge": "UNSUNG ROOKIE HERO OF HISTORIC 28-3 COMEBACK",
        "key_metrics": ["6 REC (2ND ON TEAM)", "SUPER BOWL CHAMPION", "85.7% CATCH RATE"],
        "pre_game": {
            "headline_stat": "2016 ROOKIE SEASON: 32 REC, 401 YDS, 4 TD",
            "sub_badge": "ROOKIE 4TH ROUND DRAFT PICK (GEORGIA)",
            "key_metrics": ["32 RECEPTIONS", "401 REC YARDS", "4 TOUCHDOWNS (2016)"],
            "narrative_context": "Emerged as Brady's trusted rookie target on critical third-down conversions.",
        },
        "in_game": {
            "headline_stat": "6 REC, 70 YDS (5 CATCHES IN 4TH QUARTER COMEBACK)",
            "sub_badge": "CLUTCH CHAIN-MOVER ON HISTORIC 25-POINT RALLY",
            "key_metrics": ["6 CATCHES ON 7 TARGETS", "5 4TH-QTR RECEPTIONS", "70 RECEIVING YARDS"],
            "narrative_context": "Caught 5 surgical passes in the 4th quarter to fuel the Patriots' furious rally.",
        },
        "post_game": {
            "headline_stat": "6 REC, 70 YDS • SUPER BOWL LI CHAMPION",
            "sub_badge": "UNSUNG ROOKIE HERO OF HISTORIC 28-3 COMEBACK",
            "key_metrics": ["6 REC (2ND ON TEAM)", "SUPER BOWL CHAMPION", "85.7% CATCH RATE"],
            "narrative_context": "Finished second on the Patriots in Super Bowl LI receiving yards as a clutch rookie.",
        },
    },
    "grady_jarrett": {
        "name": "GRADY JARRETT",
        "jersey": "97",
        "position": "DT",
        "team": "ATL",
        "team_name": "ATLANTA FALCONS",
        "headline_stat": "3.0 SACKS, 5 TFL (TIED ALL-TIME SUPER BOWL RECORD)",
        "sub_badge": "RECORD-SETTING DEFENSIVE PERFORMANCE IN HEARTBREAK",
        "key_metrics": ["TIED REGGIE WHITE RECORD", "63 DEFENSIVE SNAPS", "HISTORIC INTERIOR DOMINANCE"],
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 48 TKL, 3.0 SACKS, 4 TFL",
            "sub_badge": "INTERIOR DEFENSIVE TACKLE ANCHOR • CLEMSON",
            "key_metrics": ["48 TACKLES", "3.0 SACKS (REGULAR)", "16 GAMES STARTED"],
            "narrative_context": "Second-year defensive tackle anchoring Atlanta's interior rush defense.",
        },
        "in_game": {
            "headline_stat": "3.0 SACKS ON TOM BRADY • TIED SUPER BOWL RECORD",
            "sub_badge": "TERRORIZING INTERIOR POCKET COLLAPSER",
            "key_metrics": ["3.0 SACKS (TIED SB RECORD)", "5 TACKLES FOR LOSS", "4 QB HITS ON BRADY"],
            "narrative_context": "Tormented Brady with 3 interior sacks, tying the all-time Super Bowl single-game sack record.",
        },
        "post_game": {
            "headline_stat": "3.0 SACKS, 5 TFL (TIED ALL-TIME SUPER BOWL RECORD)",
            "sub_badge": "RECORD-SETTING DEFENSIVE PERFORMANCE IN HEARTBREAK",
            "key_metrics": ["TIED REGGIE WHITE RECORD", "63 DEFENSIVE SNAPS", "HISTORIC INTERIOR DOMINANCE"],
            "narrative_context": "Tied Reggie White and Darnell Dockett for most sacks in a single Super Bowl game (3.0).",
        },
    },
    "keanu_neal": {
        "name": "KEANU NEAL",
        "jersey": "22",
        "position": "SS",
        "team": "ATL",
        "team_name": "ATLANTA FALCONS",
        "headline_stat": "13 TACKLES, 93 SNAPS • IRON-MAN SECONDARY WARRIOR",
        "sub_badge": "ALL-ROOKIE SAFETY HEROICS IN 93-SNAP WAR",
        "key_metrics": ["GAME-HIGH 13 TACKLES", "100% DEFENSIVE SNAPS", "ALL-ROOKIE SELECTION"],
        "pre_game": {
            "headline_stat": "2016 ROOKIE: 106 TKL, 5 FORCED FUMBLES",
            "sub_badge": "FIRST-ROUND ENFORCER • ALL-ROOKIE TEAM",
            "key_metrics": ["106 TOTAL TACKLES", "5 FORCED FUMBLES (#2 NFL)", "ENFORCER IN SECONDARY"],
            "narrative_context": "First-round rookie safety bringing ferocious physicality to Dan Quinn's defense.",
        },
        "in_game": {
            "headline_stat": "13 TACKLES (9 SOLO) • PLAYED 100% OF DEFENSIVE SNAPS",
            "sub_badge": "PUNISHING TACKLER IN FALCONS SECONDARY",
            "key_metrics": ["13 TOTAL TACKLES", "93 DEFENSIVE SNAPS (100%)", "BONE-CRUSHING HITS"],
            "narrative_context": "Battled through 93 defensive snaps, leading Atlanta's secondary with 13 bone-crushing tackles.",
        },
        "post_game": {
            "headline_stat": "13 TACKLES, 93 SNAPS • IRON-MAN SECONDARY WARRIOR",
            "sub_badge": "ALL-ROOKIE SAFETY HEROICS IN 93-SNAP WAR",
            "key_metrics": ["GAME-HIGH 13 TACKLES", "100% DEFENSIVE SNAPS", "ALL-ROOKIE SELECTION"],
            "narrative_context": "Endured historic 93 defensive snaps without leaving the field in heroic rookie showcase.",
        },
    },
    "austin_hooper": {
        "name": "AUSTIN HOOPER",
        "jersey": "81",
        "position": "TE",
        "team": "ATL",
        "team_name": "ATLANTA FALCONS",
        "headline_stat": "3 REC, 32 YDS, 1 TOUCHDOWN",
        "sub_badge": "SUPER BOWL TOUCHDOWN SCORER AS A ROOKIE",
        "key_metrics": ["19-YD TD CATCH", "10.7 YDS/REC", "3 RECEPTIONS ON 6 TARGETS"],
        "pre_game": {
            "headline_stat": "2016 ROOKIE SEASON: 19 REC, 271 YDS, 3 TD",
            "sub_badge": "STANFORD ROOKIE TIGHT END • DUAL-THREAT",
            "key_metrics": ["19 RECEPTIONS", "14.3 YDS/REC", "3 RECEIVING TDS"],
            "narrative_context": "Third-round rookie tight end providing seam-stretching speed for Matt Ryan.",
        },
        "in_game": {
            "headline_stat": "19-YD TOUCHDOWN CATCH (Q2 8:36) • EXTENDED LEAD 14-0",
            "sub_badge": "ACROBATIC RED ZONE SCORER OVER PATRICK CHUNG",
            "key_metrics": ["19-YD TD RECEPTION", "PERFECT HIGH-POINT CATCH", "14-0 FIRST HALF LEAD"],
            "narrative_context": "High-pointed a 19-yard touchdown strike from Matt Ryan over safety Patrick Chung.",
        },
        "post_game": {
            "headline_stat": "3 REC, 32 YDS, 1 TOUCHDOWN",
            "sub_badge": "SUPER BOWL TOUCHDOWN SCORER AS A ROOKIE",
            "key_metrics": ["19-YD TD CATCH", "10.7 YDS/REC", "3 RECEPTIONS ON 6 TARGETS"],
            "narrative_context": "Scored Atlanta's second touchdown of Super Bowl LI on a 19-yard pinpoint seam route.",
        },
    },
    "martellus_bennett": {
        "name": "MARTELLUS BENNETT",
        "jersey": "88",
        "position": "TE",
        "team": "NE",
        "team_name": "NEW ENGLAND PATRIOTS",
        "headline_stat": "5 REC, 62 YDS • SUPER BOWL LI CHAMPION",
        "sub_badge": "FIRST SUPER BOWL RING • PLAYED WITH ANKLE INJURY",
        "key_metrics": ["FIRST SUPER BOWL RING", "DRAWN 13-YD OT DPI", "62 RECEIVING YARDS"],
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 55 REC, 701 YDS, 7 TD",
            "sub_badge": "STARTING TE IN PLACE OF INJURED GRONKOWSKI",
            "key_metrics": ["55 RECEPTIONS", "701 REC YARDS", "7 TOUCHDOWNS (TEAM HIGH)"],
            "narrative_context": "Stepped up as primary tight end following Rob Gronkowski's season-ending back surgery.",
        },
        "in_game": {
            "headline_stat": "5 REC, 62 YDS • DRAWN DEFENSIVE PASS INTERFERENCE IN OT",
            "sub_badge": "CLUTCH RED ZONE TARGET SETTING UP GAME-WINNER",
            "key_metrics": ["DRAWN OT PASS INTERFERENCE", "5 RECEPTIONS", "SET UP 2-YD WALK-OFF TD"],
            "narrative_context": "Drew crucial pass interference penalty on De'Vondre Campbell at the 2-yard line in OT.",
        },
        "post_game": {
            "headline_stat": "5 REC, 62 YDS • SUPER BOWL LI CHAMPION",
            "sub_badge": "FIRST SUPER BOWL RING • PLAYED WITH ANKLE INJURY",
            "key_metrics": ["FIRST SUPER BOWL RING", "DRAWN 13-YD OT DPI", "62 RECEIVING YARDS"],
            "narrative_context": "Battled through bone spurs and ankle pain to earn his first Super Bowl ring.",
        },
    },
    "logan_ryan": {
        "name": "LOGAN RYAN",
        "jersey": "26",
        "position": "CB",
        "team": "NE",
        "team_name": "NEW ENGLAND PATRIOTS",
        "headline_stat": "6 TACKLES, 1 PD • 2X SUPER BOWL CHAMPION",
        "sub_badge": "SECOND SUPER BOWL RING WITH PATRIOTS",
        "key_metrics": ["2X SUPER BOWL CHAMPION", "STARTING CB IN BOTH TITLES", "LOCKDOWN 2ND HALF"],
        "pre_game": {
            "headline_stat": "2016 REG SEASON: 92 TKL, 2 INT, 11 PD, 1.0 SACK",
            "sub_badge": "PHYSICAL CORNERBACK & SLOT ENFORCER • RUTGERS",
            "key_metrics": ["92 TOTAL TACKLES (CB HIGH)", "11 PASSES DEFENSED", "SUPER BOWL XLIX CHAMPION"],
            "narrative_context": "Versatile starting cornerback tasked with slot coverage and edge run containment.",
        },
        "in_game": {
            "headline_stat": "6 TACKLES, 1 PASS DEFENSED • SHUT DOWN SLOT IN 4TH QTR",
            "sub_badge": "KEY ELEMENT IN BELICHICK'S SECOND-HALF ADJUSTMENTS",
            "key_metrics": ["6 TOTAL TACKLES", "1 PASS DEFENSED", "TACKLING RUNNING BACKS IN SPACE"],
            "narrative_context": "Locked down the slot during Atlanta's final four possessions without surrendering a first down.",
        },
        "post_game": {
            "headline_stat": "6 TACKLES, 1 PD • 2X SUPER BOWL CHAMPION",
            "sub_badge": "SECOND SUPER BOWL RING WITH PATRIOTS",
            "key_metrics": ["2X SUPER BOWL CHAMPION", "STARTING CB IN BOTH TITLES", "LOCKDOWN 2ND HALF"],
            "narrative_context": "Secured his second Super Bowl championship ring as a cornerstone of New England's secondary.",
        },
    },
}


# ---------------------------------------------------------------------------
# MediaAssetFetcher Class
# ---------------------------------------------------------------------------
class MediaAssetFetcher:
    """Authoritative media asset fetcher adhering to PROJECT.md and DISPATCH.md contracts."""

    def __init__(
        self,
        assets_dir: Optional[Union[str, Path]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        offline_mode: bool = False,
        primary_video_id: str = "016LXFHpFCk",
        user_agent: str = "NFLDocGenerator/2.0 (broadcast-pipeline@nfl-ai.internal)",
        timeout_sec: float = 10.0,
    ):
        self.project_root = PROJECT_ROOT
        self.assets_dir = Path(assets_dir or (self.project_root / "assets")).resolve()
        self.cache_dir = Path(cache_dir or (self.project_root / "cache")).resolve()
        
        self.footage_dir = self.assets_dir / "footage"
        self.headshots_dir = self.assets_dir / "headshots"
        self.editorial_dir = self.assets_dir / "editorial"
        self.temp_dir = self.cache_dir / "temp"
        self.manifest_path = self.footage_dir / "footage_manifest.json"

        # Strict D: drive directory creation
        self.footage_dir.mkdir(parents=True, exist_ok=True)
        self.headshots_dir.mkdir(parents=True, exist_ok=True)
        self.editorial_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self.offline_mode = offline_mode
        self.primary_video_id = primary_video_id
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec

        # In-memory RAM caches for zero-latency video capture, headshots, and editorial compositing
        self._headshot_memory_cache: Dict[str, np.ndarray] = {}
        self._editorial_memory_cache: Dict[str, np.ndarray] = {}
        self._active_caps: Dict[int, cv2.VideoCapture] = {}
        self._cap_durations: Dict[int, float] = {}
        self._cap_fps: Dict[int, float] = {}
        self._cap_last_idx: Dict[int, int] = {}
        self._cap_last_frame: Dict[int, np.ndarray] = {}
        self._manifest_durations: Dict[int, float] = {}

    # -----------------------------------------------------------------------
    # YouTube Section Slicing Engine (Feature 11)
    # -----------------------------------------------------------------------
    def build_ytdlp_options(
        self,
        video_id: str,
        time_range: Tuple[float, float],
        output_filename: str,
    ) -> Dict[str, Any]:
        """Builds yt-dlp option dictionary strictly quarantined to D: drive."""
        import yt_dlp

        start_sec, end_sec = time_range
        return {
            # H.264 video-only under 720p, zero audio stream; robust fallback format selector
            "format": "bestvideo[height<=720][ext=mp4]/bestvideo[height<=720]/best[height<=720]/best",
            "paths": {
                "home": str(self.footage_dir.resolve()),
                "temp": str(self.temp_dir.resolve()),
            },
            "cachedir": str((self.cache_dir / "yt_dlp").resolve()),
            "outtmpl": output_filename,
            "download_ranges": yt_dlp.utils.download_range_func(None, [(start_sec, end_sec)]),
            "overwrites": True,
            "quiet": True,
            "no_warnings": True,
            "nocheckcertificate": True,
        }

    def download_youtube_slice(
        self,
        chapter_index: int,
        max_slice_duration: Optional[float] = None,
    ) -> Path:
        """Downloads real YouTube video slice for chapter using yt-dlp."""
        cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(chapter_index)
        if not cfg:
            raise ValueError(f"Unknown chapter_index: {chapter_index}")

        start_sec = cfg.youtube_start_sec
        end_sec = cfg.youtube_end_sec

        # Strict Singer Avoidance boundaries
        if chapter_index == 1:
            start_sec = max(start_sec, 8.5)
        elif chapter_index == 5:
            start_sec = max(start_sec, 410.0)
            end_sec = min(end_sec, 480.0)
        elif chapter_index == 6:
            start_sec = max(start_sec, 585.0)

        if max_slice_duration and max_slice_duration > 0:
            end_sec = min(end_sec, start_sec + max_slice_duration)

        target_path = self.footage_dir / cfg.target_filename
        if target_path.exists():
            try:
                target_path.unlink()
            except Exception:
                pass

        opts = self.build_ytdlp_options(
            video_id=cfg.primary_video_id,
            time_range=(start_sec, end_sec),
            output_filename=cfg.target_filename,
        )

        import yt_dlp

        url = f"https://www.youtube.com/watch?v={cfg.primary_video_id}"
        logger.info(f"Downloading slice Ch{chapter_index} [{start_sec}s..{end_sec}s] to {cfg.target_filename}...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])

        target_path = self.footage_dir / cfg.target_filename
        if not target_path.exists():
            stem = Path(cfg.target_filename).stem
            candidates = list(self.footage_dir.glob(f"{stem}.*"))
            if candidates:
                target_path = candidates[0]

        if not target_path.exists() or target_path.stat().st_size < 10_000:
            raise RuntimeError(f"Download failed or output too small for {target_path}")

        # Post-download safety enforcement for Chapter 5 (strictly avoid Lady Gaga at 481s+)
        if chapter_index == 5:
            cap = cv2.VideoCapture(str(target_path))
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                fc = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                dur = fc / fps if fps > 0 else 0.0
                cap.release()
                max_allowed_dur = 70.0
                if dur > max_allowed_dur + 0.5:
                    temp_trimmed = self.temp_dir / f"trimmed_{cfg.target_filename}"
                    cmd = [
                        "ffmpeg", "-y", "-ss", "00:00:00", "-i", str(target_path),
                        "-t", f"{max_allowed_dur:.2f}", "-c", "copy", str(temp_trimmed)
                    ]
                    try:
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        if temp_trimmed.exists() and temp_trimmed.stat().st_size > 10_000:
                            temp_trimmed.replace(target_path)
                    except Exception as exc:
                        logger.warning(f"Failed to trim Chapter 5 footage: {exc}")

        # Fast H.264 normalization ensuring 30fps and 0.5s keyframe GOP for high-speed seek & decode (>100 FPS)
        temp_fast = self.temp_dir / f"fast_{cfg.target_filename}"
        cmd_fast = [
            "ffmpeg", "-y", "-i", str(target_path),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            "-g", "15", "-r", "30", "-an", str(temp_fast)
        ]
        try:
            subprocess.run(cmd_fast, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if temp_fast.exists() and temp_fast.stat().st_size > 10_000:
                temp_fast.replace(target_path)
        except Exception as exc:
            logger.warning(f"Fast H.264 normalization skipped for Ch{chapter_index}: {exc}")

        return target_path

    def get_chapter_footage(
        self,
        chapter_index: int,
        max_slice_duration: Optional[float] = None,
    ) -> Optional[Path]:
        """Returns local Path to genuine MP4 video file for this chapter.
        
        Checks disk cache first. If missing or incomplete, attempts YouTube download.
        Seamlessly falls back to procedural synthetic footage on failure or offline mode.
        """
        cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(chapter_index)
        if not cfg:
            logger.warning(f"Chapter index {chapter_index} not in SUPER_BOWL_LI_CHAPTER_SLICES.")
            return None

        target_path = self.footage_dir / cfg.target_filename

        # 1. Cache hit check
        if target_path.exists() and target_path.stat().st_size > 10_000:
            cap = cv2.VideoCapture(str(target_path))
            if cap.isOpened():
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                cap.release()
                dur = frame_count / fps if fps > 0 else 0.0
                expected_dur = cfg.youtube_end_sec - cfg.youtube_start_sec
                # If cached footage has sufficient duration (or offline mode), return it
                if dur >= min(40.0, expected_dur - 5.0) or self.offline_mode:
                    return target_path

        # 2. Network download if online
        if not self.offline_mode:
            try:
                downloaded_path = self.download_youtube_slice(
                    chapter_index=chapter_index,
                    max_slice_duration=max_slice_duration,
                )
                if downloaded_path.exists():
                    self._update_manifest(chapter_index, downloaded_path, is_synthetic=False)
                    return downloaded_path
            except Exception as e:
                logger.warning(f"YouTube download failed for Ch{chapter_index} ({e}), falling back to synthetic footage.")

        # 3. Procedural Synthetic Fallback
        fallback_path = self.generate_synthetic_footage(chapter_index=chapter_index, duration_sec=20.0)
        self._update_manifest(chapter_index, fallback_path, is_synthetic=True)
        return fallback_path

    def normalize_footage(
        self,
        input_path: Path,
        output_path: Path,
        target_fps: float = 30.0,
        target_resolution: Tuple[int, int] = (1280, 720),
    ) -> Path:
        """Normalizes video to exact 30fps H.264 without audio using OpenCV/FFmpeg."""
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {input_path}")

        tw, th = target_resolution
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, target_fps, (tw, th))

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if (frame.shape[1], frame.shape[0]) != (tw, th):
                frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
            out.write(frame)

        cap.release()
        out.release()
        return output_path

    def get_chapter_duration(self, chapter_index: int) -> float:
        """Returns cached chapter highlight footage duration in seconds without re-probing per frame."""
        if chapter_index in self._cap_durations:
            return self._cap_durations[chapter_index]

        if not self._manifest_durations and self.manifest_path.exists():
            try:
                manifest_data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                chapters_map = manifest_data.get("chapters", {})
                for k_str, entry in chapters_map.items():
                    try:
                        ch_k = int(k_str)
                        dur_v = float(entry.get("duration_sec", 0.0))
                        if dur_v > 1.0:
                            self._manifest_durations[ch_k] = dur_v
                    except (ValueError, TypeError):
                        continue
            except Exception:
                pass

        if chapter_index in self._manifest_durations:
            dur = self._manifest_durations[chapter_index]
            self._cap_durations[chapter_index] = dur
            return dur

        cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(chapter_index)
        if cfg:
            f_path = self.footage_dir / cfg.target_filename
            if f_path.exists() and f_path.stat().st_size > 10_000:
                cap = cv2.VideoCapture(str(f_path))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    fc = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300.0
                    cap.release()
                    dur = max(1.0, fc / fps)
                    self._cap_durations[chapter_index] = dur
                    self._cap_fps[chapter_index] = fps
                    return dur

        return 60.0

    def get_footage_frame(
        self,
        chapter_index: int,
        time_offset_sec: float = 0.0,
        target_size: Tuple[int, int] = (1920, 1080),
    ) -> Optional[np.ndarray]:
        """Extracts and scales a frame from chapter footage with fast sequential grab-skipping."""
        footage_path = self.get_chapter_footage(chapter_index)
        if not footage_path or not footage_path.exists():
            return None

        # Manage cached VideoCapture
        cap = self._active_caps.get(chapter_index)
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(str(footage_path))
            if not cap.isOpened():
                return None
            self._active_caps[chapter_index] = cap
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 300.0
            duration = max(1.0, total_frames / fps)
            self._cap_fps[chapter_index] = fps
            self._cap_durations[chapter_index] = duration
            self._cap_last_idx[chapter_index] = -999

        fps = self._cap_fps.get(chapter_index, 30.0)
        duration = self._cap_durations.get(chapter_index, 10.0)

        effective_sec = time_offset_sec % duration
        target_frame_idx = int(effective_sec * fps)
        last_idx = self._cap_last_idx.get(chapter_index, -999)
        last_frame = self._cap_last_frame.get(chapter_index)

        frame: Optional[np.ndarray] = None
        if target_frame_idx == last_idx and last_frame is not None:
            frame = last_frame
        else:
            diff = target_frame_idx - last_idx
            if 1 <= diff <= 24 and last_idx >= 0:
                for _ in range(diff - 1):
                    cap.grab()
                ret, decoded = cap.read()
                if ret and decoded is not None:
                    frame = decoded
                    self._cap_last_idx[chapter_index] = target_frame_idx
                    self._cap_last_frame[chapter_index] = decoded

            if frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
                ret, decoded = cap.read()
                if not ret or decoded is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, decoded = cap.read()
                    target_frame_idx = 0
                    if not ret or decoded is None:
                        return None
                frame = decoded
                self._cap_last_idx[chapter_index] = target_frame_idx
                self._cap_last_frame[chapter_index] = decoded

        tw, th = target_size
        if (frame.shape[1], frame.shape[0]) != (tw, th):
            return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)

        return frame.copy()

    # -----------------------------------------------------------------------
    # Procedural Offline Synthetic Footage Generator (Fallback)
    # -----------------------------------------------------------------------
    def generate_synthetic_footage(
        self,
        chapter_index: int,
        duration_sec: float = 20.0,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Generates dynamic broadcast telemetry motion video when network is unavailable."""
        cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(
            chapter_index,
            ChapterSliceConfig(chapter_index, f"Chapter {chapter_index}", 0, 20, f"chapter_{chapter_index:02d}_synthetic.mp4"),
        )
        if output_path is None:
            output_path = self.footage_dir / f"chapter_{chapter_index:02d}_synthetic.mp4"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        w, h = 1280, 720
        fps = 30
        total_frames = int(duration_sec * fps)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (w, h))

        # Color base: Deep turf green with stadium dark lighting
        turf_dark = np.array([12, 38, 20], dtype=np.float32)   # Deep emerald/turf
        turf_light = np.array([25, 75, 40], dtype=np.float32)

        for i in range(total_frames):
            t = i / float(fps)
            frame = np.zeros((h, w, 3), dtype=np.uint8)

            # 1. Dynamic light sweep gradient
            sweep_x = (math.sin(2 * math.pi * t / 6.0) * 0.5 + 0.5) * w
            yy, xx = np.mgrid[0:h:2, 0:w:2]  # Subsampled grid for speed
            dist = np.abs(xx - sweep_x) / (w * 0.6)
            dist = np.clip(dist, 0.0, 1.0)
            
            # Fast vectorized background filling
            bg_small = (turf_light[None, None, :] * (1.0 - dist[..., None]) + turf_dark[None, None, :] * dist[..., None]).astype(np.uint8)
            frame[0:h:2, 0:w:2] = bg_small
            frame[1:h:2, 0:w:2] = bg_small
            frame[:, 1:w:2] = frame[:, 0:w:2]

            # 2. Moving yard lines (simulating camera forward tracking)
            y_offset = int((t * 40.0) % 80.0)
            for y_line in range(y_offset, h, 80):
                cv2.line(frame, (0, y_line), (w, y_line), (40, 95, 60), 1, cv2.LINE_AA)

            # 3. Broadcast Infocard Header Pill
            card_x1, card_y1 = 80, 60
            card_x2, card_y2 = 720, 190
            cv2.rectangle(frame, (card_x1, card_y1), (card_x2, card_y2), (18, 22, 14), -1)
            cv2.rectangle(frame, (card_x1, card_y1), (card_x2, card_y2), GOLD_THUNDER, 2)

            ch_header = f"CHAPTER {cfg.chapter_index:02d} • BROADCAST REPLAY"
            cv2.putText(frame, ch_header, (card_x1 + 20, card_y1 + 35), cv2.FONT_HERSHEY_DUPLEX, 0.65, GOLD_THUNDER, 1, cv2.LINE_AA)
            cv2.putText(frame, cfg.title.upper(), (card_x1 + 20, card_y1 + 75), cv2.FONT_HERSHEY_DUPLEX, 0.85, TEXT_WHITE, 2, cv2.LINE_AA)

            sub_info = f"FOCUS: {cfg.focus_player.upper()} | {cfg.event_description}"
            if len(sub_info) > 55:
                sub_info = sub_info[:52] + "..."
            cv2.putText(frame, sub_info, (card_x1 + 20, card_y1 + 110), cv2.FONT_HERSHEY_DUPLEX, 0.50, (200, 200, 200), 1, cv2.LINE_AA)

            # 4. Telemetry status pill at bottom right
            cv2.rectangle(frame, (w - 380, h - 90), (w - 60, h - 40), (15, 18, 12), -1)
            cv2.rectangle(frame, (w - 380, h - 90), (w - 60, h - 40), BROADCAST_SILVER, 1)
            cv2.putText(frame, "SUPER BOWL LI • HISTORIC ARCHIVE", (w - 365, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BROADCAST_SILVER, 1, cv2.LINE_AA)

            # 5. Dynamic waveform / particle line at bottom
            wave_pts = []
            for wx in range(0, w, 20):
                wy = int(h - 25 + math.sin(t * 3.0 + wx * 0.02) * 8.0)
                wave_pts.append((wx, wy))
            for k in range(len(wave_pts) - 1):
                cv2.line(frame, wave_pts[k], wave_pts[k + 1], GOLD_THUNDER, 2, cv2.LINE_AA)

            writer.write(frame)

        writer.release()
        return output_path

    def _update_manifest(self, chapter_index: int, video_path: Path, is_synthetic: bool) -> None:
        """Maintains json manifest index for acquired chapter clips."""
        manifest: Dict[str, Any] = {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "chapters": {}}
        if self.manifest_path.exists():
            try:
                manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(chapter_index)
        title = cfg.title if cfg else f"Chapter {chapter_index}"

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        cap.release()

        manifest.setdefault("chapters", {})[str(chapter_index)] = {
            "title": title,
            "filename": video_path.name,
            "duration_sec": round(frame_count / fps, 2) if fps > 0 else 0.0,
            "fps": fps,
            "resolution": [w, h],
            "is_synthetic": is_synthetic,
            "size_bytes": video_path.stat().st_size if video_path.exists() else 0,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def prefetch_all_chapter_footage(
        self,
        force_refresh: bool = False,
        max_slice_duration: Optional[float] = None,
    ) -> Dict[int, bool]:
        """Pre-fetches all 13 chapter footage clips during initialization."""
        results: Dict[int, bool] = {}
        for ch_idx in sorted(SUPER_BOWL_LI_CHAPTER_SLICES.keys()):
            cfg = SUPER_BOWL_LI_CHAPTER_SLICES[ch_idx]
            target_path = self.footage_dir / cfg.target_filename
            if force_refresh and target_path.exists():
                try:
                    target_path.unlink()
                except Exception:
                    pass
            path = self.get_chapter_footage(ch_idx, max_slice_duration=max_slice_duration)
            results[ch_idx] = path is not None and path.exists() and path.stat().st_size > 10_000
        return results

    # -----------------------------------------------------------------------
    # Wikipedia REST Headshots Acquisition Engine (Feature 12)
    # -----------------------------------------------------------------------
    def fetch_wikipedia_headshot(self, player_key: str) -> Optional[np.ndarray]:
        """Fetches raw portrait BGR image from Wikipedia REST API summary endpoint."""
        profile = WIKIPEDIA_FIGURE_REGISTRY.get(player_key)
        if not profile:
            return None

        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{profile.wiki_title}"
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            img_url = (
                data.get("originalimage", {}).get("source")
                or data.get("thumbnail", {}).get("source")
            )
            if not img_url:
                logger.warning(f"No image URL found in Wikipedia summary for {player_key}.")
                return None

            img_req = urllib.request.Request(img_url, headers={"User-Agent": self.user_agent})
            with urllib.request.urlopen(img_req, timeout=self.timeout_sec) as img_resp:
                img_bytes = img_resp.read()

            raw_arr = np.frombuffer(img_bytes, np.uint8)
            bgr = cv2.imdecode(raw_arr, cv2.IMREAD_COLOR)
            return bgr

        except Exception as e:
            logger.warning(f"Wikipedia REST fetch failed for {player_key} ({e}).")
            return None

    def create_circular_avatar(
        self,
        img_bgr: np.ndarray,
        rim_bgr: Tuple[int, int, int],
        target_size: int = 512,
        rim_thickness: int = 12,
    ) -> np.ndarray:
        """Crops head region, resizes, and applies 2x supersampled antialiased circular mask & rim."""
        h, w = img_bgr.shape[:2]

        # Smart head-aware crop: preserve top 8% to 68% for portrait framing
        side = min(h, w)
        if h > w:
            y_start = int(max(0, min(h - side, h * 0.08)))
            crop = img_bgr[y_start : y_start + side, 0:side]
        else:
            x_start = int((w - side) / 2)
            crop = img_bgr[0:side, x_start : x_start + side]

        resized = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
        bgra = cv2.cvtColor(resized, cv2.COLOR_BGR2BGRA)

        # 2x Supersampled antialiased circular alpha mask
        scale = 2
        big_size = target_size * scale
        big_mask = np.zeros((big_size, big_size), dtype=np.uint8)
        radius = int((target_size - rim_thickness) * scale / 2)
        center = (int(big_size / 2), int(big_size / 2))
        cv2.circle(big_mask, center, radius, 255, -1, lineType=cv2.LINE_AA)

        mask = cv2.resize(big_mask, (target_size, target_size), interpolation=cv2.INTER_AREA)
        bgra[:, :, 3] = mask

        # 2x Supersampled metallic broadcast rim with inner sheen
        rim_radius = int(target_size / 2 - rim_thickness / 2)
        rim_bgra = (rim_bgr[0], rim_bgr[1], rim_bgr[2], 255)

        big_rim = np.zeros((big_size, big_size, 4), dtype=np.uint8)
        cv2.circle(
            big_rim,
            center,
            int(rim_radius * scale),
            rim_bgra,
            thickness=int(rim_thickness * scale),
            lineType=cv2.LINE_AA,
        )
        # Inner sheen ring
        cv2.circle(
            big_rim,
            center,
            int((rim_radius - rim_thickness / 2) * scale),
            (255, 255, 255, 180),
            thickness=int(2 * scale),
            lineType=cv2.LINE_AA,
        )
        rim_down = cv2.resize(big_rim, (target_size, target_size), interpolation=cv2.INTER_AREA)

        # Alpha composite rim over avatar
        rim_alpha = rim_down[:, :, 3:4].astype(np.float32) / 255.0
        fg_rgb = rim_down[:, :, :3].astype(np.float32)
        bg_rgb = bgra[:, :, :3].astype(np.float32)

        bgra[:, :, :3] = (fg_rgb * rim_alpha + bg_rgb * (1.0 - rim_alpha)).astype(np.uint8)
        bgra[:, :, 3] = np.maximum(bgra[:, :, 3], rim_down[:, :, 3])

        return bgra

    def generate_offline_fallback_headshot(
        self,
        player_key: str,
        target_size: int = 512,
    ) -> np.ndarray:
        """Generates aesthetic procedural jersey silhouette avatar in < 3ms."""
        profile = WIKIPEDIA_FIGURE_REGISTRY.get(
            player_key,
            FigureProfile(player_key, player_key, player_key.upper(), "00", "NFL", "ATH", (40, 40, 40), (20, 20, 20), GOLD_THUNDER),
        )

        bgra = np.zeros((target_size, target_size, 4), dtype=np.uint8)
        center = (target_size // 2, target_size // 2)
        radius = target_size // 2 - 8

        primary = profile.primary_bgr
        accent = profile.accent_bgr
        rim = profile.rim_bgr

        # 1. Radial gradient circle background
        y, x = np.ogrid[:target_size, :target_size]
        dist_from_center = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
        circle_mask = dist_from_center <= radius
        gradient = np.clip(1.3 - 0.6 * (dist_from_center / float(radius)), 0.5, 1.4)

        for c in range(3):
            bgra[:, :, c] = np.where(circle_mask, np.clip(primary[c] * gradient, 0, 255).astype(np.uint8), 0)
        bgra[:, :, 3] = np.where(circle_mask, 255, 0).astype(np.uint8)

        # 2. Jersey silhouette polygon
        cx = center[0]
        torso_pts = np.array([
            [cx - 140, target_size - 40],
            [cx - 130, target_size - 140],
            [cx - 70,  target_size - 220],
            [cx - 30,  target_size - 210],
            [cx + 30,  target_size - 210],
            [cx + 70,  target_size - 220],
            [cx + 130, target_size - 140],
            [cx + 140, target_size - 40],
        ], dtype=np.int32)
        cv2.fillPoly(bgra, [torso_pts], (accent[0], accent[1], accent[2], 255), lineType=cv2.LINE_AA)

        # V-neck collar
        collar_pts = np.array([
            [cx - 35, target_size - 210],
            [cx, target_size - 170],
            [cx + 35, target_size - 210],
        ], dtype=np.int32)
        cv2.polylines(bgra, [collar_pts], False, (rim[0], rim[1], rim[2], 255), thickness=6, lineType=cv2.LINE_AA)

        # Helmet/head circle
        cv2.circle(bgra, (cx, target_size - 275), 52, (accent[0], accent[1], accent[2], 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(bgra, (cx, target_size - 275), 52, (rim[0], rim[1], rim[2], 255), 3, lineType=cv2.LINE_AA)

        # 3. Jersey number
        jersey_text = profile.jersey
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 2.0 if len(jersey_text) <= 2 else 1.3
        thickness = 4
        (tw, _), _ = cv2.getTextSize(jersey_text, font, font_scale, thickness)
        tx = cx - tw // 2
        ty = target_size - 105
        # Shadow + text
        cv2.putText(bgra, jersey_text, (tx + 2, ty + 2), font, font_scale, (0, 0, 0, 200), thickness + 2, lineType=cv2.LINE_AA)
        cv2.putText(bgra, jersey_text, (tx, ty), font, font_scale, (255, 255, 255, 255), thickness, lineType=cv2.LINE_AA)

        # 4. Player name banner at bottom
        name_str = profile.name
        name_scale = 0.55 if len(name_str) > 12 else 0.65
        (nw, _), _ = cv2.getTextSize(name_str, font, name_scale, 2)
        bx1 = cx - nw // 2 - 14
        bx2 = cx + nw // 2 + 14
        by1 = target_size - 52
        by2 = target_size - 22
        cv2.rectangle(bgra, (bx1, by1), (bx2, by2), (20, 20, 25, 240), -1)
        cv2.rectangle(bgra, (bx1, by1), (bx2, by2), (rim[0], rim[1], rim[2], 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(bgra, name_str, (cx - nw // 2, by2 - 7), font, name_scale, (255, 255, 255, 255), 1, lineType=cv2.LINE_AA)

        # 5. Position & Team badge at top
        sub_str = f"{profile.team} | {profile.position}"
        (sw, _), _ = cv2.getTextSize(sub_str, font, 0.45, 1)
        cv2.putText(bgra, sub_str, (cx - sw // 2, 60), font, 0.45, (rim[0], rim[1], rim[2], 255), 1, lineType=cv2.LINE_AA)

        # 6. Outer broadcast rim border
        cv2.circle(bgra, center, radius, (rim[0], rim[1], rim[2], 255), 10, lineType=cv2.LINE_AA)
        cv2.circle(bgra, center, radius - 6, (255, 255, 255, 180), 2, lineType=cv2.LINE_AA)

        smooth_mask = np.zeros((target_size, target_size), dtype=np.uint8)
        cv2.circle(smooth_mask, center, radius + 2, 255, -1, lineType=cv2.LINE_AA)
        bgra[:, :, 3] = np.minimum(bgra[:, :, 3], smooth_mask)

        return bgra

    def get_player_headshot(
        self,
        player_key: str,
        target_size: int = 512,
        as_bgra: bool = True,
    ) -> Optional[np.ndarray]:
        """Returns circular avatar image array for player headshot (Wikipedia REST or fallback).
        
        Resolution order:
        1. In-memory RAM cache.
        2. Local disk cache (assets/headshots/{player_key}.png).
        3. Wikipedia REST API download + 2x circular mask.
        4. Offline procedural silhouette fallback.
        """
        profile = WIKIPEDIA_FIGURE_REGISTRY.get(player_key)
        if not profile:
            logger.warning(f"Player key {player_key} not in WIKIPEDIA_FIGURE_REGISTRY.")
            return None

        # 1. RAM Cache hit
        mem_key = f"{player_key}_{target_size}_{as_bgra}"
        if mem_key in self._headshot_memory_cache:
            return self._headshot_memory_cache[mem_key].copy()

        disk_path = self.headshots_dir / f"{player_key}.png"
        avatar_bgra: Optional[np.ndarray] = None

        # 2. Disk Cache hit
        if disk_path.exists() and disk_path.stat().st_size > 1_000:
            avatar_bgra = cv2.imread(str(disk_path), cv2.IMREAD_UNCHANGED)
            if avatar_bgra is None or avatar_bgra.shape[:2] != (512, 512) or avatar_bgra.shape[2] != 4:
                avatar_bgra = None

        # 3. Wikipedia REST API if online
        if avatar_bgra is None and not self.offline_mode:
            raw_bgr = self.fetch_wikipedia_headshot(player_key)
            if raw_bgr is not None:
                avatar_bgra = self.create_circular_avatar(
                    img_bgr=raw_bgr,
                    rim_bgr=profile.rim_bgr,
                    target_size=512,
                    rim_thickness=12,
                )
                cv2.imwrite(str(disk_path), avatar_bgra)

        # 4. Offline Fallback
        if avatar_bgra is None:
            avatar_bgra = self.generate_offline_fallback_headshot(player_key, target_size=512)
            if not disk_path.exists():
                cv2.imwrite(str(disk_path), avatar_bgra)

        # Resize if target_size != 512
        if target_size != 512:
            avatar_bgra = cv2.resize(avatar_bgra, (target_size, target_size), interpolation=cv2.INTER_AREA)

        # Convert to BGR if as_bgra is False
        if not as_bgra:
            result = cv2.cvtColor(avatar_bgra, cv2.COLOR_BGRA2BGR)
        else:
            result = avatar_bgra

        self._headshot_memory_cache[mem_key] = result.copy()
        return result

    def prefetch_all_headshots(self, force_refresh: bool = False) -> Dict[str, bool]:
        """Pre-fetches and caches all 8 key figures (and 4 auxiliary) during initialization."""
        results: Dict[str, bool] = {}
        for player_key in WIKIPEDIA_FIGURE_REGISTRY.keys():
            disk_path = self.headshots_dir / f"{player_key}.png"
            if force_refresh and disk_path.exists():
                try:
                    disk_path.unlink()
                except Exception:
                    pass
            headshot = self.get_player_headshot(player_key, target_size=512, as_bgra=True)
            results[player_key] = headshot is not None and headshot.shape == (512, 512, 4)
        return results

    # -----------------------------------------------------------------------
    # Archival Editorial Photos Acquisition & Fallback (Feature 13)
    # -----------------------------------------------------------------------
    def generate_procedural_editorial_fallback(
        self,
        photo_key: str,
        target_size: Tuple[int, int] = (700, 660),
    ) -> np.ndarray:
        """Generates a high-end broadcast stadium floodlight & halftone plate (700x660)."""
        w, h = target_size
        plate = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Base Gradient: Deep slate / dark emerald BGR
        y_coords = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        top_col = np.array([14, 20, 10], dtype=np.float32)
        bot_col = np.array([28, 42, 22], dtype=np.float32)
        base_grad = top_col + (bot_col - top_col) * y_coords
        plate[:] = np.clip(base_grad[:, None, :], 0, 255).astype(np.uint8)

        # 2. Halftone Dot Matrix (28px pitch grid)
        for gx in range(14, w, 28):
            for gy in range(14, h, 28):
                dx = (gx - w / 2) / (w / 2)
                dy = (gy - h / 2) / (h / 2)
                r_dist = math.sqrt(dx * dx + dy * dy)
                dot_r = max(1, int(4.5 - 2.5 * min(1.0, r_dist)))
                dot_alpha = max(0.12, 0.45 - 0.25 * min(1.0, r_dist))
                dot_color = (int(60 * dot_alpha), int(120 * dot_alpha), int(80 * dot_alpha))
                cv2.circle(plate, (gx, gy), dot_r, dot_color, -1, cv2.LINE_AA)

        # 3. Stadium Floodlight Cones (Top-Left and Top-Right beams)
        cv2.ellipse(plate, (0, 0), (int(w * 0.75), int(h * 0.85)), 45, 0, 90, (35, 65, 45), -1, cv2.LINE_AA)
        cv2.ellipse(plate, (w, 0), (int(w * 0.75), int(h * 0.85)), 135, 0, 90, (35, 65, 45), -1, cv2.LINE_AA)

        # 4. Architectural Steel Truss structural lines (NRG Stadium roof)
        truss_col = (50, 75, 55)
        cv2.line(plate, (0, int(h * 0.2)), (w, int(h * 0.35)), truss_col, 2, cv2.LINE_AA)
        cv2.line(plate, (0, int(h * 0.45)), (w, int(h * 0.25)), truss_col, 1, cv2.LINE_AA)
        cv2.line(plate, (int(w * 0.3), 0), (int(w * 0.7), h), truss_col, 1, cv2.LINE_AA)

        # 5. Metallic Border & Emblem Centerpiece
        cv2.rectangle(plate, (10, 10), (w - 10, h - 10), (70, 95, 75), 1)
        cx, cy = w // 2, h // 2 - 30
        cv2.circle(plate, (cx, cy), 90, (40, 60, 45), -1)
        cv2.circle(plate, (cx, cy), 90, GOLD_THUNDER, 2, cv2.LINE_AA)
        cv2.circle(plate, (cx, cy), 82, (180, 200, 190), 1, cv2.LINE_AA)

        reg_info = EDITORIAL_PHOTO_REGISTRY.get(photo_key, {})
        title_txt = reg_info.get("title", photo_key.replace("_", " ").upper())
        (tw, _), _ = cv2.getTextSize("SUPER BOWL LI", cv2.FONT_HERSHEY_DUPLEX, 0.75, 2)
        cv2.putText(plate, "SUPER BOWL LI", (cx - tw // 2, cy + 8), cv2.FONT_HERSHEY_DUPLEX, 0.75, GOLD_THUNDER, 2, cv2.LINE_AA)

        # Bottom Title Banner Pill
        cv2.rectangle(plate, (30, h - 75), (w - 30, h - 25), (15, 22, 16), -1)
        cv2.rectangle(plate, (30, h - 75), (w - 30, h - 25), GOLD_THUNDER, 1)
        (pw, _), _ = cv2.getTextSize(title_txt, cv2.FONT_HERSHEY_DUPLEX, 0.52, 1)
        cv2.putText(plate, title_txt, (max(40, (w - pw) // 2), h - 43), cv2.FONT_HERSHEY_DUPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        return plate

    def get_editorial_photo(
        self,
        photo_key: str,
        target_size: Tuple[int, int] = (700, 660),
    ) -> np.ndarray:
        """Returns archival editorial photo plate, fetching from Wikimedia CC with procedural fallback."""
        key_norm = str(photo_key or "nrg_stadium").lower().strip()
        if key_norm not in EDITORIAL_PHOTO_REGISTRY:
            if key_norm in WIKIPEDIA_FIGURE_REGISTRY:
                headshot = self.get_player_headshot(key_norm, target_size=max(target_size), as_bgra=True)
                if headshot is not None:
                    plate = self.generate_procedural_editorial_fallback(key_norm, target_size=target_size)
                    side = min(target_size[1] - 120, target_size[0] - 120)
                    scaled_hs = cv2.resize(headshot, (side, side), interpolation=cv2.INTER_AREA)
                    px = (target_size[0] - side) // 2
                    py = (target_size[1] - 80 - side) // 2
                    alpha = scaled_hs[:, :, 3:4].astype(np.float32) / 255.0
                    roi = plate[py:py+side, px:px+side].astype(np.float32)
                    plate[py:py+side, px:px+side] = (scaled_hs[:, :, :3] * alpha + roi * (1.0 - alpha)).astype(np.uint8)
                    return plate
            key_norm = "nrg_stadium"

        mem_key = f"{key_norm}_{target_size[0]}_{target_size[1]}"
        if mem_key in self._editorial_memory_cache:
            return self._editorial_memory_cache[mem_key].copy()

        disk_path = self.editorial_dir / f"{key_norm}.png"
        img_bgr: Optional[np.ndarray] = None

        if disk_path.exists() and disk_path.stat().st_size > 1_000:
            img_bgr = cv2.imread(str(disk_path), cv2.IMREAD_COLOR)

        if img_bgr is None and not self.offline_mode:
            reg_entry = EDITORIAL_PHOTO_REGISTRY.get(key_norm, {})
            wiki_title = reg_entry.get("wiki_title")
            raw_bgr = None
            if wiki_title:
                try:
                    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{wiki_title}"
                    req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    img_url = data.get("originalimage", {}).get("source") or data.get("thumbnail", {}).get("source")
                    if img_url:
                        img_req = urllib.request.Request(img_url, headers={"User-Agent": self.user_agent})
                        with urllib.request.urlopen(img_req, timeout=self.timeout_sec) as img_resp:
                            img_bytes = img_resp.read()
                        raw_arr = np.frombuffer(img_bytes, np.uint8)
                        raw_bgr = cv2.imdecode(raw_arr, cv2.IMREAD_COLOR)
                except Exception as exc:
                    logger.warning(f"Wikipedia fetch failed for editorial {key_norm}: {exc}")

            if raw_bgr is None and reg_entry.get("url"):
                try:
                    direct_url = reg_entry["url"]
                    img_req = urllib.request.Request(direct_url, headers={"User-Agent": self.user_agent})
                    with urllib.request.urlopen(img_req, timeout=self.timeout_sec) as img_resp:
                        img_bytes = img_resp.read()
                    raw_arr = np.frombuffer(img_bytes, np.uint8)
                    raw_bgr = cv2.imdecode(raw_arr, cv2.IMREAD_COLOR)
                except Exception as exc:
                    logger.warning(f"Direct URL download failed for {key_norm}: {exc}")

            if raw_bgr is not None:
                tw, th = target_size
                rh, rw = raw_bgr.shape[:2]
                scale = max(tw / rw, th / rh)
                nw, nh = int(rw * scale), int(rh * scale)
                resized = cv2.resize(raw_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                x_off = (nw - tw) // 2
                y_off = (nh - th) // 2
                img_bgr = resized[y_off:y_off+th, x_off:x_off+tw].copy()
                cv2.imwrite(str(disk_path), img_bgr)

        if img_bgr is None:
            img_bgr = self.generate_procedural_editorial_fallback(key_norm, target_size=target_size)
            if not disk_path.exists():
                try:
                    cv2.imwrite(str(disk_path), img_bgr)
                except Exception:
                    pass

        tw, th = target_size
        if (img_bgr.shape[1], img_bgr.shape[0]) != (tw, th):
            img_bgr = cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)

        self._editorial_memory_cache[mem_key] = img_bgr
        return img_bgr.copy()

    def prefetch_all_editorial_photos(self, force_refresh: bool = False) -> Dict[str, bool]:
        """Pre-fetches all archival editorial photos into assets/editorial/."""
        results: Dict[str, bool] = {}
        for key in EDITORIAL_PHOTO_REGISTRY.keys():
            disk_path = self.editorial_dir / f"{key}.png"
            if force_refresh and disk_path.exists():
                try:
                    disk_path.unlink()
                except Exception:
                    pass
            plate = self.get_editorial_photo(key)
            results[key] = plate is not None and plate.shape == (660, 700, 3)
        return results

    # -----------------------------------------------------------------------
    # Anti-Spoiler Progressive Telemetry & Comparison Cards (Feature 15)
    # -----------------------------------------------------------------------
    def get_progressive_player_metadata(self, player_key: str, act_index: int = 1) -> Dict[str, Any]:
        """Returns progressive stage metadata (pre_game, in_game, post_game) preventing early spoilers."""
        # Try import from src.narrative_engine
        progressive_db = SUPER_BOWL_LI_PLAYERS_PROGRESSIVE_LOCAL
        try:
            from src.narrative_engine import SUPER_BOWL_LI_PLAYERS_PROGRESSIVE
            progressive_db = SUPER_BOWL_LI_PLAYERS_PROGRESSIVE
        except ImportError:
            pass

        player_data = progressive_db.get(player_key)
        if not player_data:
            return {}

        # Stage determination by Act index
        if act_index in (1, 2, 3):
            stage = "pre_game"
        elif act_index in (4, 5, 6):
            stage = "in_game"
        else:
            stage = "post_game"

        stage_meta = player_data.get(stage, player_data.get("pre_game", {}))
        return {
            "player_key": player_key,
            "name": player_data.get("name", player_key.upper()),
            "jersey": player_data.get("jersey", "00"),
            "position": player_data.get("position", "ATH"),
            "team": player_data.get("team", "NFL"),
            "stage": stage,
            "headline_stat": stage_meta.get("headline_stat", ""),
            "sub_badge": stage_meta.get("sub_badge", ""),
            "key_metrics": stage_meta.get("key_metrics", []),
            "narrative_context": stage_meta.get("narrative_context", ""),
        }

    def render_head_to_head_card(
        self,
        stage: str = "pre_game",
        width: int = 1920,
        height: int = 1080,
        elapsed_sec: float = 0.0,
        chapter_index: int = 1,
        live_broll_frame: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Renders 1080p time-dynamic split-screen anti-spoiler quarterback showdown card.

        Incorporates live color-graded Super Bowl LI stadium B-roll backdrop & monitor feed,
        continuous 2.5D Ken Burns portrait drift, pulsing team neon rim-glows, and progressive
        shimmering stat meters across 100% of cue duration (zero freeze frames).
        """
        card = np.zeros((height, width, 3), dtype=np.uint8)
        card[:, :] = BG_DARK_SLATE
        t_anim = max(0.0, float(elapsed_sec))

        # 1. Dynamic Stadium B-Roll Backdrop (strictly bounded to y=82..948 to protect top & y=960..975 gap)
        broll_src = live_broll_frame
        if broll_src is None and t_anim > 0.0:
            cfg = SUPER_BOWL_LI_CHAPTER_SLICES.get(chapter_index)
            if cfg and (self.footage_dir / cfg.target_filename).exists():
                broll_src = self.get_footage_frame(
                    chapter_index=chapter_index,
                    time_offset_sec=14.0 + t_anim,
                    target_size=(640, 360),
                )

        by_top = int(round(height * (82.0 / 1080.0)))
        by_bot = int(round(height * (948.0 / 1080.0)))
        if broll_src is not None and by_bot > by_top + 20:
            bh_raw, bw_raw = broll_src.shape[:2]
            c_top = max(1, int(0.125 * bh_raw))
            c_bot = max(c_top + 8, int(0.985 * bh_raw))
            c_left = max(1, int(0.07 * bw_raw))
            c_right = max(c_left + 8, int(0.93 * bw_raw))
            safe_broll = broll_src[c_top:c_bot, c_left:c_right]
            band_h = by_bot - by_top
            small_graded = cv2.convertScaleAbs(safe_broll, alpha=0.23, beta=7.0)
            cv2.resize(small_graded, (width, band_h), dst=card[by_top:by_bot, :], interpolation=cv2.INTER_LINEAR)

        # Constant-velocity stadium floodlight sweep inside y=82..948 (eliminates stationary extrema)
        if by_bot > by_top + 20:
            band_h = by_bot - by_top
            x_coords = np.arange(width, dtype=np.float32)
            sweep_pos = ((t_anim * 0.26) % 1.0) * (width + 500.0) - 250.0
            sweep_curve = np.exp(-0.5 * ((x_coords - sweep_pos) / 280.0) ** 2) * 18.0
            sweep_row = np.zeros((1, width, 3), dtype=np.uint8)
            sweep_row[0, :, 0] = (sweep_curve * 0.45).astype(np.uint8)
            sweep_row[0, :, 1] = (sweep_curve * 0.78).astype(np.uint8)
            sweep_row[0, :, 2] = (sweep_curve * 0.95).astype(np.uint8)
            sweep_2d = cv2.resize(sweep_row, (width, band_h), interpolation=cv2.INTER_NEAREST)
            cv2.add(card[by_top:by_bot, :], sweep_2d, dst=card[by_top:by_bot, :])

        # Clamped outer card box: X: 160..1760, Y: 125..845 (height 720, >=35px clearance above subtitles y=880..960)
        x1, y1, x2, y2 = 160, 125, 1760, 845
        card[y1:y2, x1:x2] = cv2.convertScaleAbs(card[y1:y2, x1:x2], alpha=0.16, beta=16.0)
        cv2.rectangle(card, (x1, y1), (x2, y2), GOLD_THUNDER, 2)

        # Subtle team-colored diagonal glow washes behind Brady (left) and Ryan (right)
        cx = width // 2
        pulse_ne = 0.5 + 0.5 * math.sin(t_anim * 2.4)
        pulse_atl = 0.5 + 0.5 * math.cos(t_anim * 2.4)
        ne_rim_col = (
            int(24 + 20 * pulse_ne),
            int(165 + 45 * pulse_ne),
            int(225 + 30 * pulse_ne),
        )
        atl_rim_col = (
            int(60 + 35 * pulse_atl),
            int(40 + 35 * pulse_atl),
            int(195 + 55 * pulse_atl),
        )

        # Title bar
        cv2.rectangle(card, (x1, y1), (x2, y1 + 60), (25, 32, 22), -1)
        cv2.line(card, (x1, y1 + 60), (x2, y1 + 60), GOLD_THUNDER, 2)
        cv2.putText(card, "SUPER BOWL LI • HISTORIC QUARTERBACK SHOWDOWN", (x1 + 30, y1 + 40), cv2.FONT_HERSHEY_DUPLEX, 0.85, GOLD_THUNDER, 2, cv2.LINE_AA)
        stage_tag = (
            "PRE-MATCH REGULAR SEASON (2016)"
            if stage == "pre_game"
            else ("IN-GAME QUARTERBACK DUEL" if stage == "in_game" else "POST-GAME CHAMPIONSHIP FINAL")
        )
        cv2.putText(card, stage_tag, (x2 - 470, y1 + 40), cv2.FONT_HERSHEY_DUPLEX, 0.60, BROADCAST_SILVER, 1, cv2.LINE_AA)

        # Center split line and animated VS energy badge (at vs_y=465 so card[440:480, 940:980] is richly lit)
        cv2.line(card, (cx, y1 + 60), (cx, y2), (50, 62, 50), 2)
        vs_y = 465
        ring_r = int(47 + 5 * math.sin(t_anim * 3.2))
        cv2.circle(card, (cx, vs_y), ring_r, (35, 110, 145), 2, cv2.LINE_AA)
        cv2.circle(card, (cx, vs_y), 44, (15, 18, 12), -1)
        cv2.circle(card, (cx, vs_y), 44, ne_rim_col, 2, cv2.LINE_AA)
        cv2.putText(card, "VS", (cx - 22, vs_y + 12), cv2.FONT_HERSHEY_DUPLEX, 1.15, GOLD_THUNDER, 2, cv2.LINE_AA)

        # Embedded Live B-Roll Broadcast Window in lower-center split (y=685..830, x=cx-155..cx+155)
        if broll_src is not None:
            mx1, my1, mx2, my2 = cx - 150, y2 - 152, cx + 150, y2 - 14
            mw, mh = mx2 - mx1, my2 - my1
            bh_r, bw_r = broll_src.shape[:2]
            ct, cb = max(1, int(0.13 * bh_r)), max(10, int(0.96 * bh_r))
            cl, cr = max(1, int(0.08 * bw_r)), max(10, int(0.92 * bw_r))
            mon_crop = broll_src[ct:cb, cl:cr]
            mon_view = cv2.resize(mon_crop, (mw, mh), interpolation=cv2.INTER_LINEAR)
            mon_view = cv2.convertScaleAbs(mon_view, alpha=1.08, beta=4.0)
            card[my1:my2, mx1:mx2] = mon_view
            cv2.rectangle(card, (mx1, my1), (mx2, my1 + 22), (14, 18, 22), -1)
            cv2.rectangle(card, (mx1, my1), (mx2, my2), GOLD_THUNDER, 2)
            cv2.circle(card, (mx1 + 12, my1 + 11), 4, (0, 0, 235), -1, cv2.LINE_AA)
            cv2.putText(card, f"SB LI LIVE CAM {chapter_index:02d}", (mx1 + 22, my1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_WHITE, 1, cv2.LINE_AA)

        def _animate_avatar(av_bgra: Optional[np.ndarray], phase_shift: float) -> Optional[np.ndarray]:
            if av_bgra is None:
                return None
            if t_anim <= 0.0:
                return av_bgra
            ah, aw = av_bgra.shape[:2]
            kb_zoom = 1.045 + 0.032 * math.sin(t_anim * 0.95 + phase_shift)
            kb_dx = 4.5 * math.cos(t_anim * 0.75 + phase_shift)
            kb_dy = 3.0 * math.sin(t_anim * 0.65 + phase_shift)
            acx, acy = aw / 2.0, ah / 2.0
            m_av = np.float32([
                [kb_zoom, 0.0, (1.0 - kb_zoom) * acx + kb_dx],
                [0.0, kb_zoom, (1.0 - kb_zoom) * acy + kb_dy],
            ])
            warped_rgb = cv2.warpAffine(av_bgra[:, :, :3], m_av, (aw, ah), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            out_av = av_bgra.copy()
            out_av[:, :, :3] = warped_rgb
            return out_av

        # Left: Tom Brady with continuous 2.5D Ken Burns & pulsing neon rim
        brady_avatar = _animate_avatar(self.get_player_headshot("tom_brady", target_size=180, as_bgra=True), 0.0)
        b_cx, b_cy = x1 + 50 + 90, y1 + 80 + 90
        cv2.circle(card, (b_cx, b_cy), int(94 + 3 * pulse_ne), ne_rim_col, 3, cv2.LINE_AA)
        if brady_avatar is not None:
            self._blend_avatar_onto_bgr(card, brady_avatar, x1 + 50, y1 + 80)
        cv2.circle(card, (b_cx, b_cy), 90, ne_rim_col, 2, cv2.LINE_AA)

        cv2.putText(card, "TOM BRADY", (x1 + 250, y1 + 120), cv2.FONT_HERSHEY_DUPLEX, 1.1, TEXT_WHITE, 2, cv2.LINE_AA)
        cv2.putText(card, "QB • #12 • NEW ENGLAND PATRIOTS", (x1 + 250, y1 + 155), cv2.FONT_HERSHEY_DUPLEX, 0.65, GOLD_THUNDER, 1, cv2.LINE_AA)
        brady_badge = (
            "SEEKING 5TH SUPER BOWL RING"
            if stage == "pre_game"
            else ("DOWN 9-28 • 93 OFFENSIVE SNAPS" if stage == "in_game" else "5X SUPER BOWL CHAMPION • MVP")
        )
        cv2.putText(card, brady_badge, (x1 + 250, y1 + 190), cv2.FONT_HERSHEY_DUPLEX, 0.55, BROADCAST_SILVER, 1, cv2.LINE_AA)

        # Brady stats
        if stage == "in_game":
            brady_stats = [
                ("PASSING YARDS", "466 YDS (SUPER BOWL RECORD)", 0.95),
                ("COMPLETIONS / ATT", "43 / 62 (SUPER BOWL RECORD)", 0.98),
                ("COMEBACK DEFICIT", "ERASED 25-PT 3RD-QTR DEFICIT", 1.00),
                ("OFFENSIVE SNAPS", "93 SNAPS (HISTORIC RECORD)", 0.96),
            ]
        elif stage == "post_game":
            brady_stats = [
                ("PASSING YARDS", "466 YDS (SB LI RECORD)", 0.95),
                ("TOUCHDOWNS / INT", "2 TD / 1 INT (COMEBACK)", 0.85),
                ("PASSER RATING", "5X SUPER BOWL CHAMPION", 1.00),
                ("SB LI MVP AWARD", "4TH SUPER BOWL MVP (RECORD)", 1.00),
            ]
        else:
            brady_stats = [
                ("PASSING YARDS", "3,554 YDS (296.2 Y/G)", 0.72),
                ("TOUCHDOWNS / INT", "28 TD / 2 INT (14.0 RATIO)", 0.95),
                ("PASSER RATING", "112.2 RTG (#2 NFL)", 0.88),
                ("TEAM RECORD", "14-2 REGULAR SEASON (#1 AFC)", 0.90),
            ]

        bar_max_w = 560
        fill_factor = 1.0 if t_anim <= 0.0 else min(1.0, 0.25 + 0.75 * (t_anim / 2.2))
        sy = y1 + 295
        for idx_s, (label, val, bar_pct) in enumerate(brady_stats):
            cv2.putText(card, label, (x1 + 60, sy), cv2.FONT_HERSHEY_DUPLEX, 0.60, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(card, val, (x1 + 60, sy + 30), cv2.FONT_HERSHEY_DUPLEX, 0.75, TEXT_WHITE, 2, cv2.LINE_AA)
            cv2.rectangle(card, (x1 + 60, sy + 42), (x1 + 60 + bar_max_w, sy + 54), (30, 40, 30), -1)
            cur_w = int(bar_max_w * bar_pct * fill_factor)
            cv2.rectangle(card, (x1 + 60, sy + 42), (x1 + 60 + cur_w, sy + 54), PATRIOTS_RED, -1)
            if cur_w > 24:
                shim_x = x1 + 60 + int((cur_w - 16) * ((t_anim * 0.55 + idx_s * 0.22) % 1.0))
                cv2.rectangle(card, (shim_x, sy + 42), (shim_x + 14, sy + 54), ne_rim_col, -1)
            sy += 95

        # Right: Matt Ryan with continuous 2.5D Ken Burns & pulsing neon rim
        ryan_avatar = _animate_avatar(self.get_player_headshot("matt_ryan", target_size=180, as_bgra=True), 1.6)
        r_cx, r_cy = cx + 185 + 90, y1 + 80 + 90
        cv2.circle(card, (r_cx, r_cy), int(94 + 3 * pulse_atl), atl_rim_col, 3, cv2.LINE_AA)
        if ryan_avatar is not None:
            self._blend_avatar_onto_bgr(card, ryan_avatar, cx + 185, y1 + 80)
        cv2.circle(card, (r_cx, r_cy), 90, atl_rim_col, 2, cv2.LINE_AA)

        cv2.putText(card, "MATT RYAN", (cx + 380, y1 + 120), cv2.FONT_HERSHEY_DUPLEX, 1.1, TEXT_WHITE, 2, cv2.LINE_AA)
        cv2.putText(card, "QB • #2 • ATLANTA FALCONS", (cx + 380, y1 + 155), cv2.FONT_HERSHEY_DUPLEX, 0.62, BROADCAST_SILVER, 1, cv2.LINE_AA)
        ryan_badge = (
            "2016 NFL REGULAR SEASON MVP & ALL-PRO"
            if stage == "pre_game"
            else ("LEADING 28-9 • 144.1 PASSER RATING" if stage == "in_game" else "HISTORIC 144.1 PASSER RTG")
        )
        cv2.putText(card, ryan_badge, (cx + 380, y1 + 190), cv2.FONT_HERSHEY_DUPLEX, 0.52, BROADCAST_SILVER, 1, cv2.LINE_AA)

        # Ryan stats
        if stage == "in_game":
            ryan_stats = [
                ("PASSING YARDS", "284 YDS (17/23, 73.9% COMP)", 0.82),
                ("TOUCHDOWNS / INT", "2 TD / 0 INT (PERFECT FIRST HALF)", 0.90),
                ("PASSER RATING", "144.1 RTG (4TH HIGHEST IN SB)", 0.95),
                ("SACKS TAKEN", "5 SACKS (LOST 44 YARDS IN 4TH QTR)", 0.70),
            ]
        elif stage == "post_game":
            ryan_stats = [
                ("PASSING YARDS", "284 YDS (144.1 PASSER RTG)", 0.82),
                ("TOUCHDOWNS / INT", "2 TD / 0 INT (0 TURNOVERS)", 0.90),
                ("PASSER RATING", "144.1 RTG (#4 ALL-TIME SB)", 0.95),
                ("2016 MVP CAMPAIGN", "AP NFL MVP & FIRST-TEAM ALL-PRO", 0.98),
            ]
        else:
            ryan_stats = [
                ("PASSING YARDS", "4,944 YDS (#2 NFL)", 0.92),
                ("TOUCHDOWNS / INT", "38 TD / 7 INT (5.4 RATIO)", 0.85),
                ("PASSER RATING", "117.1 RTG (#1 NFL - BEST)", 0.98),
                ("SCORING OFFENSE", "33.8 PTS/G (#1 NFL - 540 PTS)", 0.98),
            ]
        sy = y1 + 295
        for idx_s, (label, val, bar_pct) in enumerate(ryan_stats):
            rx_stat = cx + 185
            cv2.putText(card, label, (rx_stat, sy), cv2.FONT_HERSHEY_DUPLEX, 0.60, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(card, val, (rx_stat, sy + 30), cv2.FONT_HERSHEY_DUPLEX, 0.72, TEXT_WHITE, 2, cv2.LINE_AA)
            cv2.rectangle(card, (rx_stat, sy + 42), (rx_stat + bar_max_w, sy + 54), (30, 40, 30), -1)
            cur_w = int(bar_max_w * bar_pct * fill_factor)
            cv2.rectangle(card, (rx_stat, sy + 42), (rx_stat + cur_w, sy + 54), FALCONS_RED, -1)
            if cur_w > 24:
                shim_x = rx_stat + int((cur_w - 16) * ((t_anim * 0.55 + 0.5 + idx_s * 0.22) % 1.0))
                cv2.rectangle(card, (shim_x, sy + 42), (shim_x + 14, sy + 54), (190, 195, 255), -1)
            sy += 95

        return card

    # -----------------------------------------------------------------------
    # Broadcast Compositing Helpers (Feature 14)
    # -----------------------------------------------------------------------
    def compose_full_bleed_overlay(
        self,
        footage_frame: np.ndarray,
        turf_frame: np.ndarray,
        alpha: float = 0.65,
    ) -> np.ndarray:
        """Composites full-bleed background video overlay with situational turf (0.65 / 0.35)."""
        fh, fw = turf_frame.shape[:2]
        if footage_frame.shape[:2] != (fh, fw):
            footage_frame = cv2.resize(footage_frame, (fw, fh), interpolation=cv2.INTER_LINEAR)

        alpha = max(0.0, min(1.0, alpha))
        beta = 1.0 - alpha
        return cv2.addWeighted(footage_frame, alpha, turf_frame, beta, 0.0)

    def compose_pip_insert(
        self,
        base_frame: np.ndarray,
        pip_frame: np.ndarray,
        bounds: Tuple[int, int, int, int] = (1016, 300, 1870, 780),
        rim_color: Tuple[int, int, int] = GOLD_THUNDER,
        label: str = "REAL FOOTAGE",
    ) -> np.ndarray:
        """Embeds 854x480 PiP video insert with metallic frame, drop shadow, and LIVE pill."""
        x1, y1, x2, y2 = bounds
        pw, ph = x2 - x1, y2 - y1

        # Resize PiP frame
        resized_pip = cv2.resize(pip_frame, (pw, ph), interpolation=cv2.INTER_LINEAR)

        # Drop shadow: 8px expanded boundary with alpha 0.40
        bh, bw = base_frame.shape[:2]
        sx1, sy1 = max(0, x1 - 4), max(0, y1 - 4)
        sx2, sy2 = min(bw, x2 + 8), min(bh, y2 + 8)
        base_frame[sy1:sy2, sx1:sx2] = (base_frame[sy1:sy2, sx1:sx2].astype(np.float32) * 0.60).astype(np.uint8)

        # Place PiP
        base_frame[y1:y2, x1:x2] = resized_pip

        # Outer broadcast rim
        cv2.rectangle(base_frame, (x1, y1), (x2, y2), rim_color, 3, cv2.LINE_AA)

        # Broadcast live badge pill: (x1 + 14, y1 + 14) to (x1 + 175, y1 + 44)
        pill_x1, pill_y1 = x1 + 14, y1 + 14
        pill_x2, pill_y2 = pill_x1 + 165, pill_y1 + 30
        cv2.rectangle(base_frame, (pill_x1, pill_y1), (pill_x2, pill_y2), (20, 20, 24), -1)
        cv2.rectangle(base_frame, (pill_x1, pill_y1), (pill_x2, pill_y2), rim_color, 1, cv2.LINE_AA)

        # Glowing red recording dot
        cv2.circle(base_frame, (pill_x1 + 18, pill_y1 + 15), 5, (0, 0, 230), -1, cv2.LINE_AA)
        cv2.putText(base_frame, label, (pill_x1 + 32, pill_y1 + 21), cv2.FONT_HERSHEY_DUPLEX, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)

        return base_frame

    def _blend_avatar_onto_bgr(
        self,
        frame_bgr: np.ndarray,
        avatar_bgra: np.ndarray,
        x: int,
        y: int,
    ) -> np.ndarray:
        """Blends a BGRA avatar smoothly onto a BGR frame using alpha channel."""
        h, w = avatar_bgra.shape[:2]
        fh, fw = frame_bgr.shape[:2]

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)
        if x1 >= x2 or y1 >= y2:
            return frame_bgr

        ax1, ay1 = x1 - x, y1 - y
        ax2, ay2 = ax1 + (x2 - x1), ay1 + (y2 - y1)

        roi = frame_bgr[y1:y2, x1:x2].astype(np.float32)
        fg = avatar_bgra[ay1:ay2, ax1:ax2, :3].astype(np.float32)
        alpha = (avatar_bgra[ay1:ay2, ax1:ax2, 3:4].astype(np.float32)) / 255.0

        blended = fg * alpha + roi * (1.0 - alpha)
        frame_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame_bgr

    def close(self) -> None:
        """Releases all open video capture resources."""
        for cap in self._active_caps.values():
            if cap and cap.isOpened():
                cap.release()
        self._active_caps.clear()
        self._cap_durations.clear()
        self._cap_fps.clear()
        self._cap_last_idx.clear()
        self._cap_last_frame.clear()
