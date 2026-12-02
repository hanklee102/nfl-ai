"""NFL Match Deliverables & Broadcast Analytics Export Engine.

Generates standard production deliverables:
1. drive_chart.json - Sequential drive log with possession, duration, net yardage, and drive outcomes.
2. play_by_play.json - Comprehensive play telemetry, timestamps, down & distance, and tactical narrative.
3. highlights.json - Algorithmic excitement-ranked top plays powered by crowd roar, turnovers, and touchdowns.
4. game_summary.md - Executive NFL broadcast recap with box score, team statistics comparison, and MVP honors.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from config.settings import settings

logger = logging.getLogger("nfl_pipeline.deliverables")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class DeliverablesManager:
    """Manages compilation, scoring, and file export of NFL broadcast deliverables."""

    def __init__(self, output_dir: Optional[Union[str, Path]] = None):
        if output_dir is not None:
            self.output_dir = Path(output_dir).resolve()
        else:
            self.output_dir = Path(settings.OUTPUT_DIR).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_drive_chart(
        self,
        drives: List[Dict[str, Any]],
        output_path: Optional[Path] = None,
    ) -> Path:
        """Export offensive possession drive chart to JSON format.

        Args:
            drives: List of drive summary dictionaries.
            output_path: Optional target file path (defaults to output_dir / 'drive_chart.json').

        Returns:
            Path to written JSON file.
        """
        dest = Path(output_path).resolve() if output_path else self.output_dir / "drive_chart.json"
        dest.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_drives": len(drives),
            "drives": drives,
        }

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported drive chart ({len(drives)} drives) to {dest}")
        return dest

    def export_play_by_play(
        self,
        plays: List[Dict[str, Any]],
        output_path: Optional[Path] = None,
    ) -> Path:
        """Export comprehensive play-by-play telemetry ledger to JSON format.

        Args:
            plays: List of granular play dictionaries.
            output_path: Optional target file path (defaults to output_dir / 'play_by_play.json').

        Returns:
            Path to written JSON file.
        """
        dest = Path(output_path).resolve() if output_path else self.output_dir / "play_by_play.json"
        dest.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_plays": len(plays),
            "plays": plays,
        }

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported play-by-play ledger ({len(plays)} plays) to {dest}")
        return dest

    def calculate_excitement_score(self, play: Dict[str, Any]) -> Tuple[float, List[str]]:
        """Calculate algorithmic excitement score for highlight ranking.

        Factors:
        - Touchdown: +50 pts
        - Turnover (Interception/Fumble): +45 pts
        - Big Yardage Play (>= 20 yards): +30 pts (+ yardage bonus)
        - Sack / Tackle for Loss on critical down: +25 pts (+ loss bonus)
        - Acoustic Crowd Roar Surge: up to +20 pts based on surge dB / confidence
        - 4th Down Conversion / Stop: +15 pts
        - Late 4th Quarter Closeness: +10 pts
        """
        score = 0.0
        reasons: List[str] = []

        is_td = play.get("is_touchdown", False)
        is_to = play.get("is_turnover", False)
        is_sack = play.get("is_sack", False)
        gain = play.get("gain_yards") or 0
        quarter = play.get("quarter", 1)
        down = play.get("down", 1)

        # 1. Touchdown
        if is_td:
            score += 50.0
            reasons.append("TOUCHDOWN")

        # 2. Turnover
        if is_to:
            score += 45.0
            reasons.append("TURNOVER")

        # 3. Big Play
        if gain >= 20:
            score += 30.0 + min(20.0, (gain - 20) * 0.5)
            reasons.append(f"BIG_PLAY_{gain}_YDS")

        # 4. Quarterback Sack
        if is_sack:
            loss = abs(gain)
            score += 25.0 + min(10.0, loss * 0.5)
            reasons.append(f"SACK_{loss}_YDS")

        # 5. Critical 4th Down Stop / Play
        if down == 4:
            score += 15.0
            reasons.append("FOURTH_DOWN_PLAY")

        # 6. Acoustic Crowd Roar Energy
        crowd_surge_conf = play.get("crowd_surge_confidence") or 0.0
        crowd_surge_db = play.get("crowd_surge_db") or 0.0
        if crowd_surge_conf > 0.0 or crowd_surge_db > 0.0:
            acoustic_pts = min(20.0, crowd_surge_conf * 15.0 + min(5.0, crowd_surge_db * 0.5))
            score += acoustic_pts
            reasons.append(f"CROWD_ROAR_{round(acoustic_pts, 1)}PTS")

        # 7. Fourth Quarter High-Stakes
        if quarter == 4:
            score += 10.0
            reasons.append("4TH_QUARTER_LEVERAGE")

        # Baseline play excitement
        score += min(10.0, max(0.0, gain * 0.5))

        return round(score, 2), reasons

    def export_highlights(
        self,
        plays: List[Dict[str, Any]],
        output_path: Optional[Path] = None,
        top_n: int = 10,
    ) -> Path:
        """Filter, rank, and export top game highlights based on excitement scoring.

        Args:
            plays: Complete list of play dictionaries.
            output_path: Optional target file path (defaults to output_dir / 'highlights.json').
            top_n: Maximum number of highlights to return (default: 10).

        Returns:
            Path to written JSON file.
        """
        dest = Path(output_path).resolve() if output_path else self.output_dir / "highlights.json"
        dest.parent.mkdir(parents=True, exist_ok=True)

        scored_plays = []
        for play in plays:
            score, reasons = self.calculate_excitement_score(play)
            scored = dict(play)
            scored["excitement_score"] = score
            scored["highlight_reasons"] = reasons
            scored_plays.append(scored)

        # Sort descending by excitement score
        scored_plays.sort(key=lambda p: p["excitement_score"], reverse=True)
        top_highlights = scored_plays[:top_n]

        # Add ranking index
        for rank, p in enumerate(top_highlights, start=1):
            p["rank"] = rank

        payload = {
            "version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "requested_top_n": top_n,
            "highlights_count": len(top_highlights),
            "highlights": top_highlights,
        }

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported {len(top_highlights)} top highlights to {dest}")
        return dest

    def export_game_summary(
        self,
        game_meta: Dict[str, Any],
        drives: List[Dict[str, Any]],
        plays: List[Dict[str, Any]],
        output_path: Optional[Path] = None,
    ) -> Path:
        """Generate comprehensive NFL broadcast match summary report in Markdown format.

        Args:
            game_meta: Metadata dict (home_team, away_team, final_score, venue, date, etc.).
            drives: Possession drive summary list.
            plays: Granular play list.
            output_path: Optional target file path (defaults to output_dir / 'game_summary.md').

        Returns:
            Path to written Markdown file.
        """
        dest = Path(output_path).resolve() if output_path else self.output_dir / "game_summary.md"
        dest.parent.mkdir(parents=True, exist_ok=True)

        home = game_meta.get("home_team", "HOME")
        away = game_meta.get("away_team", "AWAY")
        home_score = game_meta.get("home_score", 0)
        away_score = game_meta.get("away_score", 0)
        box = game_meta.get("box_score") or {
            "Q1": {"away": 0, "home": 0},
            "Q2": {"away": 0, "home": 0},
            "Q3": {"away": 0, "home": 0},
            "Q4": {"away": 0, "home": 0},
            "OT": {"away": 0, "home": 0},
        }
        venue = game_meta.get("venue", "NFL Stadium")
        match_date = game_meta.get("date", datetime.now(timezone.utc).strftime("%B %d, %Y"))

        # Calculate Team Aggregates from Plays
        stats = self._compute_team_statistics(home, away, plays, drives)

        # Identify Top 3 Game Changing Turning Points
        scored_plays = []
        for p in plays:
            score, reasons = self.calculate_excitement_score(p)
            scored_plays.append((score, reasons, p))
        scored_plays.sort(key=lambda item: item[0], reverse=True)
        turning_points = scored_plays[:3]

        # Determine MVPs
        mvp_off, mvp_def = self._determine_game_mvps(home, away, plays, home_score, away_score)

        # Markdown Document Generation
        lines = [
            f"# NFL Game Summary Report: {away} @ {home}",
            "",
            f"**Matchup**: {away} ({away_score}) at {home} ({home_score})  ",
            f"**Date**: {match_date}  ",
            f"**Venue**: {venue}  ",
            f"**Analysis Engine**: NFL AI Multimodal Production Pipeline v1.0  ",
            "",
            "---",
            "",
            "## 1. Box Score & Final Result",
            "",
            "| Team | Q1 | Q2 | Q3 | Q4 | OT | Final |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **{away}** | {(box.get('Q1') or {}).get('away', 0)} | {(box.get('Q2') or {}).get('away', 0)} | {(box.get('Q3') or {}).get('away', 0)} | {(box.get('Q4') or {}).get('away', 0)} | {(box.get('OT') or {}).get('away', 0)} | **{away_score}** |",
            f"| **{home}** | {(box.get('Q1') or {}).get('home', 0)} | {(box.get('Q2') or {}).get('home', 0)} | {(box.get('Q3') or {}).get('home', 0)} | {(box.get('Q4') or {}).get('home', 0)} | {(box.get('OT') or {}).get('home', 0)} | **{home_score}** |",
            "",
            "### Executive Match Overview",
            self._generate_executive_narrative(home, away, home_score, away_score, stats),
            "",
            "---",
            "",
            "## 2. Team Statistics Comparison",
            "",
            "| Team Metric | " + f"{away} | {home} |",
            "| :--- | :---: | :---: |",
            f"| **Total Net Yards** | {stats[away]['total_yards']} | {stats[home]['total_yards']} |",
            f"| **Passing Yards** | {stats[away]['pass_yards']} | {stats[home]['pass_yards']} |",
            f"| **Rushing Yards** | {stats[away]['rush_yards']} | {stats[home]['rush_yards']} |",
            f"| **First Downs** | {stats[away]['first_downs']} | {stats[home]['first_downs']} |",
            f"| **3rd Down Efficiency** | {stats[away]['third_down_conv']}/{stats[away]['third_down_att']} ({stats[away]['third_down_pct']}%) | {stats[home]['third_down_conv']}/{stats[home]['third_down_att']} ({stats[home]['third_down_pct']}%) |",
            f"| **Total Plays** | {stats[away]['play_count']} | {stats[home]['play_count']} |",
            f"| **Turnovers Lost** | {stats[away]['turnovers']} | {stats[home]['turnovers']} |",
            f"| **Sacks Allowed** | {stats[away]['sacks']} | {stats[home]['sacks']} |",
            f"| **Penalties - Yards** | {stats[away]['penalties']}-{stats[away]['penalty_yards']} | {stats[home]['penalties']}-{stats[home]['penalty_yards']} |",
            f"| **Time of Possession** | {stats[away]['top_str']} | {stats[home]['top_str']} |",
            "",
            "---",
            "",
            "## 3. Decisive Game Turning Points",
            "",
        ]

        if turning_points:
            for idx, (score, reasons, p) in enumerate(turning_points, start=1):
                clock = p.get("clock", "00:00")
                quarter = p.get("quarter", 1)
                possession = p.get("possession", "OFF")
                down = p.get("down", 1)
                distance = p.get("distance", "10")
                yardline = p.get("yardline", "50")
                commentary = p.get("commentary", "Critical high-leverage play.")
                gain = p.get("gain_yards") or 0

                lines.extend([
                    f"### #{idx}: {possession} - Q{quarter} ({clock}) [Excitement: {score}]",
                    f"- **Situation**: {down} & {distance} at {yardline}",
                    f"- **Play Concept**: {p.get('formation', 'Standard')} | {p.get('play_type', 'Play').title()} ({gain} yds)",
                    f"- **Signals**: {', '.join(reasons)}",
                    f"- **Tactical Breakdown**: {commentary}",
                    "",
                ])
        else:
            lines.append("No decisive turning points recorded.\n")

        lines.extend([
            "---",
            "",
            "## 4. Drive Chart Breakdown",
            "",
            "| # | Team | Start Qtr/Clock | End Qtr/Clock | Plays | Yards | TOP | Drive Result |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])

        if drives:
            for idx, d in enumerate(drives, start=1):
                team = d.get("possession_team", "N/A")
                start_c = f"Q{d.get('start_quarter', 1)} {d.get('start_clock', '--:--')}"
                end_c = f"Q{d.get('end_quarter', 1)} {d.get('end_clock', '--:--')}"
                plays_cnt = d.get("play_count", 0)
                net_yds = d.get("net_yards", 0)
                top = d.get("time_of_possession", "0:00")
                result = d.get("result", "Punt")
                lines.append(f"| {idx} | **{team}** | {start_c} | {end_c} | {plays_cnt} | {net_yds} | {top} | **{result}** |")
        else:
            lines.append("| - | - | - | - | - | - | - | No drives recorded |")

        lines.extend([
            "",
            "---",
            "",
            "## 5. Player Accolades & Impact Performances",
            "",
            f"### 🏅 Offensive Player of the Game: {mvp_off['name']} ({mvp_off['team']})",
            f"- **Performance**: {mvp_off['stat_line']}",
            f"- **Game Impact**: {mvp_off['impact_summary']}",
            "",
            f"### 🛡️ Defensive Player of the Game: {mvp_def['name']} ({mvp_def['team']})",
            f"- **Performance**: {mvp_def['stat_line']}",
            f"- **Game Impact**: {mvp_def['impact_summary']}",
            "",
            "---",
            f"*Generated automatically by NFL AI Tactical Analysis Engine on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}*",
            "",
        ])

        markdown_content = "\n".join(lines)
        with open(dest, "w", encoding="utf-8") as f:
            f.write(markdown_content)

        logger.info(f"Exported executive game summary to {dest}")
        return dest

    def generate_all(
        self,
        game_meta: Dict[str, Any],
        drives: List[Dict[str, Any]],
        plays: List[Dict[str, Any]],
        output_dir: Optional[Path] = None,
        top_n_highlights: int = 10,
    ) -> Dict[str, Path]:
        """Generate all four production deliverables in a single coordinated operation.

        Args:
            game_meta: Match metadata dictionary.
            drives: Possession drive list.
            plays: Complete play-by-play list.
            output_dir: Optional destination directory override.
            top_n_highlights: Number of highlights to export.

        Returns:
            Dictionary containing paths to all 4 deliverables.
        """
        target_dir = Path(output_dir).resolve() if output_dir else self.output_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        drive_chart_path = self.export_drive_chart(drives, target_dir / "drive_chart.json")
        play_by_play_path = self.export_play_by_play(plays, target_dir / "play_by_play.json")
        highlights_path = self.export_highlights(plays, target_dir / "highlights.json", top_n=top_n_highlights)
        game_summary_path = self.export_game_summary(game_meta, drives, plays, target_dir / "game_summary.md")

        return {
            "drive_chart": drive_chart_path,
            "play_by_play": play_by_play_path,
            "highlights": highlights_path,
            "game_summary": game_summary_path,
        }

    def _compute_team_statistics(
        self,
        home: str,
        away: str,
        plays: List[Dict[str, Any]],
        drives: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Calculate structured aggregate statistics per team from play telemetry."""
        stats: Dict[str, Dict[str, Any]] = {
            home: {
                "total_yards": 0, "pass_yards": 0, "rush_yards": 0,
                "first_downs": 0, "third_down_conv": 0, "third_down_att": 0,
                "play_count": 0, "turnovers": 0, "sacks": 0,
                "penalties": 0, "penalty_yards": 0, "top_sec": 0,
            },
            away: {
                "total_yards": 0, "pass_yards": 0, "rush_yards": 0,
                "first_downs": 0, "third_down_conv": 0, "third_down_att": 0,
                "play_count": 0, "turnovers": 0, "sacks": 0,
                "penalties": 0, "penalty_yards": 0, "top_sec": 0,
            },
        }

        # Accumulate play stats
        for p in plays:
            possession = p.get("possession", home)
            if possession not in stats:
                stats[possession] = {
                    "total_yards": 0, "pass_yards": 0, "rush_yards": 0,
                    "first_downs": 0, "third_down_conv": 0, "third_down_att": 0,
                    "play_count": 0, "turnovers": 0, "sacks": 0,
                    "penalties": 0, "penalty_yards": 0, "top_sec": 0,
                }
            t_stat = stats[possession]
            gain = p.get("gain_yards") or 0
            p_type = str(p.get("play_type", "")).lower()

            t_stat["play_count"] += 1
            t_stat["total_yards"] += gain

            if p_type in ("pass", "play_action", "screen"):
                t_stat["pass_yards"] += gain
            elif p_type == "run":
                t_stat["rush_yards"] += gain

            # First downs achieved
            distance = p.get("distance", "10")
            dist_val = int(distance) if str(distance).isdigit() else 10
            if gain >= dist_val and not p.get("is_turnover", False):
                t_stat["first_downs"] += 1

            # 3rd Down Efficiency
            if p.get("down") == 3:
                t_stat["third_down_att"] += 1
                if gain >= dist_val and not p.get("is_turnover", False):
                    t_stat["third_down_conv"] += 1

            # Turnovers & Sacks
            if p.get("is_turnover", False):
                t_stat["turnovers"] += 1
            if p.get("is_sack", False):
                t_stat["sacks"] += 1

            # Penalties
            pen_yds = p.get("penalty_yards") or 0
            if pen_yds > 0:
                t_stat["penalties"] += 1
                t_stat["penalty_yards"] += pen_yds

        # Compute Time of Possession from drives
        for d in drives:
            team = d.get("possession_team", home)
            top_str = d.get("time_of_possession") or "0:00"
            sec = 0
            if ":" in top_str:
                parts = top_str.split(":")
                sec = int(parts[0]) * 60 + int(parts[1])
            if team in stats:
                stats[team]["top_sec"] += sec

        # Format percentage and TOP strings
        for team, s in stats.items():
            att = s["third_down_att"]
            conv = s["third_down_conv"]
            s["third_down_pct"] = round((conv / att * 100.0), 1) if att > 0 else 0.0

            total_sec = s["top_sec"]
            m, sc = divmod(total_sec, 60)
            s["top_str"] = f"{m:02d}:{sc:02d}"

        return stats

    def _generate_executive_narrative(
        self,
        home: str,
        away: str,
        home_score: int,
        away_score: int,
        stats: Dict[str, Dict[str, Any]],
    ) -> str:
        """Create a professional narrative match recap."""
        winner, loser = (home, away) if home_score >= away_score else (away, home)
        win_score, lose_score = max(home_score, away_score), min(home_score, away_score)
        margin = win_score - lose_score

        win_yds = stats.get(winner, {}).get("total_yards", 0)
        lose_yds = stats.get(loser, {}).get("total_yards", 0)
        win_to = stats.get(winner, {}).get("turnovers", 0)
        lose_to = stats.get(loser, {}).get("turnovers", 0)

        if margin == 0:
            narrative = (
                f"In an extraordinarily competitive battle, the {away} and {home} concluded regulation deadlocked at "
                f"{home_score}-{away_score}. Both squads demonstrated relentless defensive fortitude and balanced offensive execution."
            )
        elif margin <= 7:
            narrative = (
                f"In a high-intensity, one-possession contest that came down to the final whistle, the {winner} prevailed "
                f"over the {loser} {win_score} to {lose_score}. {winner}'s offense amassed {win_yds} total yards while capitalizing "
                f"on {lose_to} critical turnovers by the {loser} defense in crucial fourth-quarter drives."
            )
        else:
            narrative = (
                f"The {winner} delivered a commanding performance to defeat the {loser} by a score of {win_score} to {lose_score}. "
                f"Dominating both sides of the line of scrimmage, {winner} racked up {win_yds} yards of total offense compared to "
                f"{lose_yds} yards for {loser}, controlling the tempo from the opening quarter to the final gun."
            )
        return narrative

    def _determine_game_mvps(
        self,
        home: str,
        away: str,
        plays: List[Dict[str, Any]],
        home_score: int,
        away_score: int,
    ) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Identify standout offensive and defensive performers."""
        winning_team = home if home_score >= away_score else away

        # Offensive MVP
        td_plays = [p for p in plays if p.get("is_touchdown", False) and p.get("possession") == winning_team]
        big_plays = [p for p in plays if (p.get("gain_yards") or 0) >= 20 and p.get("possession") == winning_team]

        if td_plays or big_plays:
            off_mvp = {
                "name": f"{winning_team} Starting Quarterback",
                "team": winning_team,
                "stat_line": f"{len(td_plays)} TDs, {len(big_plays)} Big Plays over 20+ Yards",
                "impact_summary": f"Orchestrated the winning drives with elite pocket presence, pinpoint accuracy, and calm execution.",
            }
        else:
            off_mvp = {
                "name": f"{winning_team} Offensive Line & Backfield",
                "team": winning_team,
                "stat_line": f"Controlled possession and tempo throughout 4 quarters",
                "impact_summary": f"Pounded the line of scrimmage to sustain drives and secure the victory.",
            }

        # Defensive MVP
        to_plays = [p for p in plays if p.get("is_turnover", False)]
        sack_plays = [p for p in plays if p.get("is_sack", False)]

        def_team = winning_team
        def_mvp = {
            "name": f"{def_team} Defensive Front / Linebacker Unit",
            "team": def_team,
            "stat_line": f"{len(sack_plays)} Sacks, {len(to_plays)} Turnovers Forced",
            "impact_summary": f"Generated persistent backfield pressure and forced high-leverage stops to seal the matchup.",
        }

        return off_mvp, def_mvp
