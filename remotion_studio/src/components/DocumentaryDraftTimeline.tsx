import React, {useMemo} from 'react';
import {
  AbsoluteFill,
  Img,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import {DRAFT_TIMELINE_DATA} from '../draft_timeline_data';
import {
  ChapterRulerBlock,
  DraftTimelineClip,
  PlayerFootPoint,
} from '../draft_timeline_types';
import {FONTS, PALETTE} from '../theme';
import {HeadToHeadPlate} from './HeadToHeadPlate';
import {WinProbMiraclePlate} from './WinProbMiraclePlate';
import {HistoricalAutopsyPlate} from './HistoricalAutopsyPlate';
import {PlayerSpotlightPlate} from './PlayerSpotlightPlate';

export type BackdropAssetKey =
  | 'action/action_edelman.jpg'
  | 'action/action_overtime.jpg'
  | 'action/action_28_3.jpg'
  | 'action/action_stripsack.jpg'
  | 'editorial/nrg_stadium.png';

interface GroundedCleatAnchor {
  px: number; // Source 1920x1080 X coordinate at cleats
  py: number; // Source 1920x1080 Y coordinate at cleats
  team: 'NE' | 'ATL';
  tiltDeg: number;
  vectorDx: number;
  vectorDy: number;
  fallbackLabel: string;
}

/**
 * Neural Faster-RCNN verified cleat/ankle contact points on each 1920x1080
 * stadium backdrop image so perspective-flattened foot rings lock directly
 * underneath real visible players' cleats & ankles (never floating on empty turf).
 */
const BACKDROP_CLEAT_ANCHORS: Record<BackdropAssetKey, GroundedCleatAnchor[]> = {
  'action/action_edelman.jpg': [
    {
      px: 1232,
      py: 508,
      team: 'NE',
      tiltDeg: 3.8,
      vectorDx: -116,
      vectorDy: 54,
      fallbackLabel: '#54 D. HIGHTOWER',
    },
    {
      px: 1401,
      py: 450,
      team: 'NE',
      tiltDeg: 3.6,
      vectorDx: -96,
      vectorDy: 44,
      fallbackLabel: '#12 T. BRADY',
    },
    {
      px: 898,
      py: 472,
      team: 'ATL',
      tiltDeg: 3.8,
      vectorDx: 92,
      vectorDy: 34,
      fallbackLabel: '#93 D. FREENEY',
    },
    {
      px: 755,
      py: 782,
      team: 'ATL',
      tiltDeg: 4.0,
      vectorDx: 108,
      vectorDy: -52,
      fallbackLabel: '#23 R. ALFORD',
    },
  ],
  'action/action_overtime.jpg': [
    {
      px: 1000,
      py: 560,
      team: 'NE',
      tiltDeg: -3.4,
      vectorDx: -148,
      vectorDy: 24,
      fallbackLabel: '#28 J. WHITE',
    },
    {
      px: 1779,
      py: 418,
      team: 'NE',
      tiltDeg: -3.2,
      vectorDx: -135,
      vectorDy: 38,
      fallbackLabel: '#11 J. EDELMAN',
    },
    {
      px: 827,
      py: 597,
      team: 'ATL',
      tiltDeg: -3.4,
      vectorDx: 122,
      vectorDy: -28,
      fallbackLabel: '#45 D. JONES',
    },
    {
      px: 541,
      py: 601,
      team: 'ATL',
      tiltDeg: -3.6,
      vectorDx: 132,
      vectorDy: -22,
      fallbackLabel: '#22 K. NEAL',
    },
  ],
  'action/action_28_3.jpg': [
    {
      px: 559,
      py: 467,
      team: 'ATL',
      tiltDeg: -2.8,
      vectorDx: 142,
      vectorDy: 46,
      fallbackLabel: '#23 R. ALFORD',
    },
    {
      px: 1174,
      py: 862,
      team: 'NE',
      tiltDeg: -2.6,
      vectorDx: -128,
      vectorDy: -54,
      fallbackLabel: '#12 T. BRADY',
    },
    {
      px: 1422,
      py: 842,
      team: 'NE',
      tiltDeg: -2.6,
      vectorDx: -118,
      vectorDy: -48,
      fallbackLabel: '#28 J. WHITE',
    },
  ],
  'action/action_stripsack.jpg': [
    {
      px: 894,
      py: 562,
      team: 'ATL',
      tiltDeg: 2.2,
      vectorDx: -146,
      vectorDy: 34,
      fallbackLabel: '#11 J. JONES',
    },
  ],
  'editorial/nrg_stadium.png': [],
};

export function formatMmSs(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

export function selectBackdropForScene(
  chapterIndex: number,
  cueId?: string,
  hasActiveFootHalo?: boolean
): BackdropAssetKey {
  if (chapterIndex <= 2 && !hasActiveFootHalo) {
    return cueId === 'act1_ch01_cue001' || cueId === 'act1_ch01_cue002'
      ? 'action/action_28_3.jpg'
      : 'editorial/nrg_stadium.png';
  }
  if (chapterIndex === 3) return 'action/action_overtime.jpg';
  if (chapterIndex >= 4 && chapterIndex <= 6) return 'action/action_28_3.jpg';
  if (chapterIndex === 8) return 'action/action_stripsack.jpg';
  if (chapterIndex === 7 || chapterIndex === 9 || chapterIndex === 11) {
    return 'action/action_edelman.jpg';
  }
  return 'action/action_overtime.jpg';
}

function findActiveClip(
  clips: DraftTimelineClip[],
  timeSec: number
): DraftTimelineClip | undefined {
  for (let i = 0; i < clips.length; i++) {
    const c = clips[i];
    if (timeSec >= c.startSec && timeSec < c.endSec) {
      return c;
    }
  }
  return undefined;
}

function isSuppressedFootHalo(clip: DraftTimelineClip): boolean {
  if (clip.label.includes('SUPPRESSED')) return true;
  if (clip.detailText && clip.detailText.includes('Gate=SUPPRESSED')) {
    return true;
  }
  const eligible = (clip.footPlayers || []).filter((p) => p.turfEligible);
  return eligible.length === 0;
}

function cleanCueTitle(rawLabel?: string): string {
  if (!rawLabel) return 'Pro Action';
  return rawLabel
    .replace(/^\[(PRE_GAME|IN_GAME|POST_GAME)\]\s*/i, '')
    .replace(/^The Catastrophe:\s*/i, '')
    .replace(/^The Edelman Miracle:\s*/i, 'Edelman ')
    .replace(/^The Walk-Off Touchdown:\s*/i, 'Walk-Off: ')
    .replace(/^The Strip-Sack:\s*/i, 'Strip-Sack: ')
    .replace(/^Drive Chart:\s*/i, 'Drive: ')
    .trim();
}

function formatChapterSeqName(ch: ChapterRulerBlock): string {
  const shortVi = ch.titleVi.split('—')[0].trim();
  const chStr = String(ch.chapterIndex).padStart(2, '0');
  return `🎬 Ch${chStr} • ${shortVi} • ${ch.scorebug}`;
}

function formatFootHaloSeqName(
  v3: DraftTimelineClip,
  txtClip?: DraftTimelineClip
): string {
  const actorMatch = v3.label.match(/#(\d+)\s+([A-Z.\s]+?)\s*\(/);
  const jersey = actorMatch ? `#${actorMatch[1]}` : '#54';
  const rawName = actorMatch ? actorMatch[2].trim() : 'Pro Target';
  const lastName = rawName.includes(' ')
    ? rawName.split(/\s+/).slice(-1)[0]
    : rawName;
  const niceLast =
    lastName.charAt(0).toUpperCase() + lastName.slice(1).toLowerCase();
  const cueTitle = cleanCueTitle(txtClip?.label);
  const shortTitle =
    cueTitle.length > 26 ? `${cueTitle.slice(0, 25).trim()}…` : cueTitle;
  return `🎯 ${jersey} ${niceLast} • ${shortTitle} • RIFE 0.55x`;
}

function formatV2PlateSeqName(
  v2: DraftTimelineClip,
  txtClip?: DraftTimelineClip
): string {
  const pid = v2.remotionPlateId || '';
  if (pid === 'win_prob_miracle_998') return '🧊 3D WinProb 99.8%';
  if (pid === 'historical_autopsy_93snaps') return '🧊 3D Autopsy 93 Snaps';
  if (pid === 'head_to_head_pre_game') return '🧊 3D H2H Pre-Game';
  if (pid === 'head_to_head_in_game') return '🧊 3D H2H Live Momentum';
  if (pid === 'head_to_head_post_game') return '🧊 3D H2H Post-Game 34-28';
  const subject = cleanCueTitle(txtClip?.label);
  const shortSub =
    subject.length > 24 ? `${subject.slice(0, 23).trim()}…` : subject;
  return `🧊 3D Spotlight • ${shortSub}`;
}

function formatPlateShortBadge(plateId?: string): string {
  if (plateId === 'win_prob_miracle_998') return '3D WinProb 99.8%';
  if (plateId === 'historical_autopsy_93snaps') return '3D Autopsy 93 Snaps';
  if (plateId === 'head_to_head_pre_game') return '3D H2H Pre-Game';
  if (plateId === 'head_to_head_in_game') return '3D H2H In-Game';
  if (plateId === 'head_to_head_post_game') return '3D H2H Post-Game';
  return '3D Player Spotlight';
}

function extractActiveSubtitleClause(
  narrationVi: string,
  progress: number
): string {
  const cleaned = narrationVi.replace(/\s+/g, ' ').trim();
  if (!cleaned) return '';
  const sentences = cleaned
    .split(/(?<=[.!?…])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);

  if (sentences.length === 0) return cleaned;

  const chunks: string[] = [];
  for (const sent of sentences) {
    if (sent.length <= 108) {
      chunks.push(sent);
    } else {
      const clauses = sent
        .split(/(?<=,|;|—)\s+/)
        .map((c) => c.trim())
        .filter(Boolean);
      let buf = '';
      for (const cl of clauses) {
        if (!buf) {
          buf = cl;
        } else if ((buf + ' ' + cl).length <= 104) {
          buf = `${buf} ${cl}`;
        } else {
          chunks.push(buf);
          buf = cl;
        }
      }
      if (buf) chunks.push(buf);
    }
  }

  const totalChars = chunks.reduce((acc, c) => acc + c.length, 0) || 1;
  const targetChar = Math.max(0, Math.min(0.999, progress)) * totalChars;
  let running = 0;
  for (let i = 0; i < chunks.length; i++) {
    running += chunks[i].length;
    if (targetChar <= running || i === chunks.length - 1) {
      return chunks[i];
    }
  }
  return chunks[0];
}

function parseScorebugScores(scorebugStr: string): {ne: number; atl: number} {
  const m = scorebugStr.match(/NE\s+(\d+)\s*-\s*ATL\s+(\d+)/i);
  if (!m) return {ne: 0, atl: 0};
  return {ne: parseInt(m[1], 10), atl: parseInt(m[2], 10)};
}

function resolveAccurateNeWinProbPct(
  scorebugStr: string,
  gameClock: string | undefined,
  rawWinProbNe: number | undefined,
  telemetryTier: string
): number {
  const {ne, atl} = parseScorebugScores(scorebugStr);
  const clk = (gameClock || '').toUpperCase();
  if (telemetryTier === 'post_game' && (clk.includes('FINAL') || ne > atl)) {
    return 100.0;
  }
  if (telemetryTier === 'pre_game' && ne === 0 && atl === 0 && !clk.includes('COLD')) {
    return 50.0;
  }
  const wp = typeof rawWinProbNe === 'number' ? rawWinProbNe : 0.5;
  // In several trailing Q4 cues, telemetry stored ATL's leading win probability (e.g. 0.82 at 12-28)
  if (ne < atl && wp > 0.52) {
    return Math.max(0.2, Math.min(99.8, (1.0 - wp) * 100));
  }
  return Math.max(0.2, Math.min(99.8, wp * 100));
}

function sanitizePlayerTag(
  pt: PlayerFootPoint,
  fallbackLabel: string
): string {
  const raw = (pt.playerName || '').trim();
  if (!raw || /^TRK\s*#/i.test(raw)) {
    return fallbackLabel;
  }
  return `#${pt.jersey} ${raw}`;
}

export const CapCutFootRingOverlay: React.FC<{
  backdrop: BackdropAssetKey;
  players: PlayerFootPoint[];
  imgScale: number;
  imgOffsetX: number;
  imgOffsetY: number;
  progress: number;
  stageWidth: number;
  stageHeight: number;
}> = ({
  backdrop,
  players,
  imgScale,
  imgOffsetX,
  imgOffsetY,
  progress,
  stageWidth,
  stageHeight,
}) => {
  const eligible = players.filter((p) => p.turfEligible);
  const anchors = BACKDROP_CLEAT_ANCHORS[backdrop] || [];
  if (eligible.length === 0 || anchors.length === 0) return null;

  const usedAnchorIndices = new Set<number>();
  const matched = eligible.slice(0, Math.min(3, anchors.length)).map((pt, idx) => {
    // Prefer team-matched grounded cleat anchor first so ring color matches jersey color
    let chosenIdx = anchors.findIndex(
      (a, aIdx) => !usedAnchorIndices.has(aIdx) && a.team === pt.team
    );
    if (chosenIdx === -1) {
      chosenIdx = anchors.findIndex((_, aIdx) => !usedAnchorIndices.has(aIdx));
    }
    if (chosenIdx === -1) chosenIdx = idx % anchors.length;
    usedAnchorIndices.add(chosenIdx);
    const anchor = anchors[chosenIdx];

    const cx = anchor.px * imgScale + imgOffsetX;
    const cy = anchor.py * imgScale + imgOffsetY;
    const isPrimary = idx === 0 || pt.isBallCarrier;
    const rx = isPrimary ? 50 : 38;
    const ry = Math.round(rx * 0.34); // Strict perspective-flattened 0.34 aspect ratio
    const strokeColor = isPrimary
      ? '#FBBF24'
      : anchor.team === 'NE'
      ? '#38BDF8'
      : '#FB7185';

    return {
      pt,
      anchor,
      cx,
      cy,
      rx,
      ry,
      isPrimary,
      strokeColor,
      cleanLabel: sanitizePlayerTag(pt, anchor.fallbackLabel),
    };
  });

  const primary = matched[0];
  const rotSweep = (progress * 240) % 360;

  return (
    <svg
      width={stageWidth}
      height={stageHeight}
      viewBox={`0 0 ${stageWidth} ${stageHeight}`}
      style={{position: 'absolute', inset: 0, pointerEvents: 'none'}}
    >
      <defs>
        <radialGradient id="capcutTurfGold" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#FBBF24" stopOpacity="0.30" />
          <stop offset="68%" stopColor="#10B981" stopOpacity="0.10" />
          <stop offset="100%" stopColor="#10B981" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="capcutTurfSub" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.22" />
          <stop offset="100%" stopColor="#38BDF8" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* Subtle Under-Leg Tactical Leverage Curve (Primary Target Only) */}
      {primary && (
        <g>
          {(() => {
            const reveal = interpolate(progress, [0, 0.28], [0.35, 1], {
              extrapolateLeft: 'clamp',
              extrapolateRight: 'clamp',
            });
            // Start slightly outside the ankle occlusion column so vector emerges cleanly from under cleats
            const signX = primary.anchor.vectorDx >= 0 ? 1 : -1;
            const x0 = primary.cx + signX * 16;
            const y0 = primary.cy - 2;
            const x2 = primary.cx + primary.anchor.vectorDx * reveal;
            const y2 = primary.cy + primary.anchor.vectorDy * reveal;
            const ctrlX = (x0 + x2) * 0.5 + signX * 14;
            const ctrlY = Math.min(y0, y2) - 22;
            const d = `M ${x0.toFixed(1)} ${y0.toFixed(1)} Q ${ctrlX.toFixed(
              1
            )} ${ctrlY.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
            const angleRad = Math.atan2(y2 - ctrlY, x2 - ctrlX);
            const ah = 9;
            const ax1 = x2 - ah * Math.cos(angleRad - 0.48);
            const ay1 = y2 - ah * Math.sin(angleRad - 0.48);
            const ax2 = x2 - ah * Math.cos(angleRad + 0.48);
            const ay2 = y2 - ah * Math.sin(angleRad + 0.48);

            return (
              <>
                <path
                  d={d}
                  fill="none"
                  stroke="rgba(5, 14, 11, 0.72)"
                  strokeWidth={6}
                  strokeLinecap="round"
                />
                <path
                  d={d}
                  fill="none"
                  stroke="#FBBF24"
                  strokeWidth={2.8}
                  strokeDasharray="9 5"
                  strokeLinecap="round"
                />
                <polygon
                  points={`${x2.toFixed(1)},${y2.toFixed(1)} ${ax1.toFixed(
                    1
                  )},${ay1.toFixed(1)} ${ax2.toFixed(1)},${ay2.toFixed(1)}`}
                  fill="#FBBF24"
                />
              </>
            );
          })()}
        </g>
      )}

      {/* Perspective-Flattened Player Foot Rings (ry = 0.34 * rx) with SAM2 Ankle Occlusion */}
      {matched.map((item, idx) => {
        const {cx, cy, rx, ry, isPrimary, strokeColor, cleanLabel, anchor} =
          item;
        // Compute back-arc ankle occlusion shoulders at +-26 deg..154 deg so center behind ankles is occluded
        const gapHalfW = rx * 0.44;
        const shoulderY =
          cy - ry * Math.sqrt(Math.max(0, 1 - (gapHalfW / rx) ** 2));
        const pillW = Math.max(122, cleanLabel.length * 7.8 + 20);

        return (
          <g key={`${cleanLabel}-${idx}`}>
            <g transform={`rotate(${anchor.tiltDeg} ${cx} ${cy})`}>
              {/* 1. Ground turf ambient glow */}
              <ellipse
                cx={cx}
                cy={cy + 2}
                rx={rx + 8}
                ry={ry + 4}
                fill={
                  isPrimary ? 'url(#capcutTurfGold)' : 'url(#capcutTurfSub)'
                }
              />

              {/* 2. Occluded Back-Arc (passes BEHIND player ankles with explicit leg gap) */}
              <path
                d={`M ${(cx - rx).toFixed(1)} ${cy.toFixed(
                  1
                )} A ${rx} ${ry} 0 0 1 ${(cx - gapHalfW).toFixed(
                  1
                )} ${shoulderY.toFixed(1)}`}
                fill="none"
                stroke={strokeColor}
                strokeWidth={2.0}
                strokeOpacity={0.34}
                strokeDasharray="5 4"
                strokeLinecap="round"
              />
              <path
                d={`M ${(cx + gapHalfW).toFixed(1)} ${shoulderY.toFixed(
                  1
                )} A ${rx} ${ry} 0 0 1 ${(cx + rx).toFixed(1)} ${cy.toFixed(
                  1
                )}`}
                fill="none"
                stroke={strokeColor}
                strokeWidth={2.0}
                strokeOpacity={0.34}
                strokeDasharray="5 4"
                strokeLinecap="round"
              />

              {/* 3. Crisp Solid Front-Arc (sweeps IN FRONT of cleats on the grass) */}
              <path
                d={`M ${(cx - rx).toFixed(1)} ${cy.toFixed(
                  1
                )} A ${rx} ${ry} 0 0 0 ${(cx + rx).toFixed(1)} ${cy.toFixed(
                  1
                )}`}
                fill="none"
                stroke="rgba(5, 14, 11, 0.78)"
                strokeWidth={isPrimary ? 6.4 : 4.8}
                strokeLinecap="round"
              />
              <path
                d={`M ${(cx - rx).toFixed(1)} ${cy.toFixed(
                  1
                )} A ${rx} ${ry} 0 0 0 ${(cx + rx).toFixed(1)} ${cy.toFixed(
                  1
                )}`}
                fill="none"
                stroke={strokeColor}
                strokeWidth={isPrimary ? 4.0 : 2.8}
                strokeLinecap="round"
              />

              {/* 4. Inner front telemetry rim */}
              <path
                d={`M ${(cx - rx * 0.72).toFixed(1)} ${(cy + 1).toFixed(
                  1
                )} A ${(rx * 0.72).toFixed(1)} ${(ry * 0.72).toFixed(
                  1
                )} 0 0 0 ${(cx + rx * 0.72).toFixed(1)} ${(cy + 1).toFixed(1)}`}
                fill="none"
                stroke="#FFFFFF"
                strokeOpacity={isPrimary ? 0.85 : 0.55}
                strokeWidth={1.5}
                strokeDasharray="14 10"
                strokeDashoffset={-rotSweep * 0.15}
              />
            </g>

            {/* 5. Minimalist Under-Boot Player Pill (kept strictly horizontal & legible) */}
            <rect
              x={cx - pillW / 2}
              y={cy + ry + 7}
              width={pillW}
              height={22}
              rx={11}
              fill="rgba(6, 15, 12, 0.88)"
              stroke={strokeColor}
              strokeOpacity={0.85}
              strokeWidth={1.2}
            />
            <text
              x={cx}
              y={cy + ry + 22}
              textAnchor="middle"
              fill="#F8FAFC"
              fontSize={12}
              fontWeight={700}
              fontFamily={FONTS.mono}
            >
              {cleanLabel}
            </text>
          </g>
        );
      })}
    </svg>
  );
};

export const CleanVoronoiPitchOverlay: React.FC<{
  formationName: string;
  progress: number;
  stageWidth: number;
  stageHeight: number;
}> = ({formationName, progress, stageWidth, stageHeight}) => {
  // Strictly confined inside y = 182..862 on 1920x1080 canvas -> stageY = 92..772
  const boxLeft = 140;
  const boxTop = 94;
  const boxW = stageWidth - 280;
  const boxH = 674;
  const moveT = Math.min(1, progress * 1.25);

  const offenseNodes = [
    {x: 0.44, y: 0.22, dx: 0.14, dy: -0.04},
    {x: 0.45, y: 0.36, dx: 0.09, dy: 0.06},
    {x: 0.46, y: 0.46, dx: -0.03, dy: -0.01},
    {x: 0.46, y: 0.50, dx: -0.02, dy: 0.0},
    {x: 0.46, y: 0.54, dx: -0.03, dy: 0.01},
    {x: 0.46, y: 0.58, dx: -0.04, dy: 0.02},
    {x: 0.46, y: 0.62, dx: -0.03, dy: -0.02},
    {x: 0.38, y: 0.50, dx: -0.04, dy: 0.01},
    {x: 0.36, y: 0.58, dx: 0.11, dy: 0.14},
    {x: 0.44, y: 0.74, dx: 0.16, dy: -0.08},
    {x: 0.43, y: 0.84, dx: 0.18, dy: 0.02},
  ];

  const defenseNodes = [
    {x: 0.51, y: 0.43, dx: -0.05, dy: 0.03},
    {x: 0.51, y: 0.48, dx: -0.04, dy: 0.01},
    {x: 0.51, y: 0.53, dx: -0.05, dy: -0.01},
    {x: 0.51, y: 0.58, dx: -0.06, dy: -0.03},
    {x: 0.56, y: 0.38, dx: 0.03, dy: -0.02},
    {x: 0.57, y: 0.50, dx: -0.07, dy: 0.0},
    {x: 0.56, y: 0.63, dx: 0.04, dy: 0.05},
    {x: 0.54, y: 0.22, dx: 0.11, dy: -0.03},
    {x: 0.54, y: 0.83, dx: 0.13, dy: 0.02},
    {x: 0.68, y: 0.34, dx: 0.06, dy: -0.03},
    {x: 0.68, y: 0.68, dx: 0.06, dy: 0.04},
  ];

  return (
    <svg
      width={stageWidth}
      height={stageHeight}
      viewBox={`0 0 ${stageWidth} ${stageHeight}`}
      style={{position: 'absolute', inset: 0, pointerEvents: 'none'}}
    >
      <rect
        x={boxLeft}
        y={boxTop}
        width={boxW}
        height={boxH}
        rx={18}
        fill="rgba(5, 18, 14, 0.58)"
        stroke="rgba(20, 184, 166, 0.38)"
        strokeWidth={1.5}
      />

      {/* Clean Yardline Ticks */}
      {[0.2, 0.35, 0.5, 0.65, 0.8].map((frac) => {
        const lx = boxLeft + boxW * frac;
        return (
          <line
            key={frac}
            x1={lx}
            y1={boxTop + 16}
            x2={lx}
            y2={boxTop + boxH - 16}
            stroke="rgba(255, 255, 255, 0.16)"
            strokeWidth={1.5}
            strokeDasharray={frac === 0.5 ? '8 6' : undefined}
          />
        );
      })}

      {/* Dynamic Pitch-Control Polygons */}
      <polygon
        points={`${boxLeft + 180},${boxTop + 70} ${
          boxLeft + 740 + moveT * 65
        },${boxTop + 55} ${boxLeft + 810 + moveT * 80},${boxTop + 335} ${
          boxLeft + 720 + moveT * 55
        },${boxTop + 615} ${boxLeft + 180},${boxTop + 600}`}
        fill="rgba(14, 116, 144, 0.24)"
        stroke="rgba(56, 189, 248, 0.65)"
        strokeWidth={1.6}
      />
      <polygon
        points={`${boxLeft + 810 + moveT * 80},${boxTop + 55} ${
          boxLeft + boxW - 150
        },${boxTop + 75} ${boxLeft + boxW - 150},${boxTop + 600} ${
          boxLeft + 720 + moveT * 55
        },${boxTop + 615} ${boxLeft + 810 + moveT * 80},${boxTop + 335}`}
        fill="rgba(190, 18, 60, 0.22)"
        stroke="rgba(251, 113, 133, 0.65)"
        strokeWidth={1.6}
      />

      {/* 22 Moving All-22 Nodes */}
      {offenseNodes.map((n, idx) => {
        const x0 = boxLeft + n.x * boxW;
        const y0 = boxTop + n.y * boxH;
        const x1 = boxLeft + (n.x + n.dx * moveT) * boxW;
        const y1 = boxTop + (n.y + n.dy * moveT) * boxH;
        return (
          <g key={`off-${idx}`}>
            <line
              x1={x0}
              y1={y0}
              x2={x1}
              y2={y1}
              stroke="rgba(251, 191, 36, 0.65)"
              strokeWidth={2}
              strokeDasharray="5 4"
            />
            <circle
              cx={x1}
              cy={y1}
              r={9.5}
              fill="#002244"
              stroke="#FBBF24"
              strokeWidth={2.2}
            />
          </g>
        );
      })}
      {defenseNodes.map((n, idx) => {
        const x0 = boxLeft + n.x * boxW;
        const y0 = boxTop + n.y * boxH;
        const x1 = boxLeft + (n.x + n.dx * moveT) * boxW;
        const y1 = boxTop + (n.y + n.dy * moveT) * boxH;
        return (
          <g key={`def-${idx}`}>
            <line
              x1={x0}
              y1={y0}
              x2={x1}
              y2={y1}
              stroke="rgba(251, 113, 133, 0.55)"
              strokeWidth={1.8}
            />
            <circle
              cx={x1}
              cy={y1}
              r={9}
              fill="#A71930"
              stroke="#F8FAFC"
              strokeWidth={2}
            />
          </g>
        );
      })}

      {/* Minimal Corner Formation Pill */}
      <rect
        x={boxLeft + 20}
        y={boxTop + 18}
        width={320}
        height={30}
        rx={15}
        fill="rgba(5, 14, 11, 0.85)"
        stroke="rgba(20, 184, 166, 0.55)"
      />
      <text
        x={boxLeft + 36}
        y={boxTop + 38}
        fill="#A7F3D0"
        fontSize={12.5}
        fontWeight={700}
        fontFamily={FONTS.mono}
      >
        ALL-22 VORONOI • {formationName.toUpperCase()}
      </text>
    </svg>
  );
};

const LiveRemotion3DPlateRenderer: React.FC<{plateId?: string}> = ({
  plateId,
}) => {
  if (plateId === 'head_to_head_pre_game') {
    return <HeadToHeadPlate tier="pre_game" />;
  }
  if (plateId === 'head_to_head_in_game') {
    return <HeadToHeadPlate tier="in_game" />;
  }
  if (plateId === 'head_to_head_post_game') {
    return <HeadToHeadPlate tier="post_game" />;
  }
  if (plateId === 'win_prob_miracle_998') {
    return <WinProbMiraclePlate />;
  }
  if (plateId === 'historical_autopsy_93snaps') {
    return <HistoricalAutopsyPlate />;
  }
  return <PlayerSpotlightPlate />;
};

export const DocumentaryDraftTimeline: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const timeSec = frame / fps;

  // Map cueId -> TXT clip once for fast O(1) CapCut sequence naming
  const txtByCueId = useMemo(() => {
    const map: Record<string, DraftTimelineClip> = {};
    for (const t of DRAFT_TIMELINE_DATA.tracks.TXT) {
      map[t.cueId] = t;
    }
    return map;
  }, []);

  // Filtered Pro-Edit Highlight Sequences ONLY (37 Active Foot-Halo + 24 3D Plates)
  const activeFootHaloSequences = useMemo(
    () =>
      DRAFT_TIMELINE_DATA.tracks.V3.filter(
        (v3) => v3.subType === 'foot_halo_replay' && !isSuppressedFootHalo(v3)
      ),
    []
  );

  const activeChapter = useMemo(() => {
    return (
      DRAFT_TIMELINE_DATA.chapters.find(
        (ch) => timeSec >= ch.startSec && timeSec < ch.endSec
      ) || DRAFT_TIMELINE_DATA.chapters[0]
    );
  }, [timeSec]);

  const activeV3 = useMemo(
    () => findActiveClip(DRAFT_TIMELINE_DATA.tracks.V3, timeSec),
    [timeSec]
  );
  const activeV2 = useMemo(
    () => findActiveClip(DRAFT_TIMELINE_DATA.tracks.V2, timeSec),
    [timeSec]
  );
  const activeTxt = useMemo(
    () => findActiveClip(DRAFT_TIMELINE_DATA.tracks.TXT, timeSec),
    [timeSec]
  );
  const activeA1 = useMemo(
    () => findActiveClip(DRAFT_TIMELINE_DATA.tracks.A1, timeSec),
    [timeSec]
  );

  const isFootHaloPlaying = Boolean(
    activeV3 &&
      activeV3.subType === 'foot_halo_replay' &&
      !isSuppressedFootHalo(activeV3)
  );
  const isVoronoiPlaying = Boolean(
    activeV3 && activeV3.subType === 'voronoi_chalkboard' && !activeV2
  );
  const is3DPlatePlaying = Boolean(activeV2);

  const cueProgress = activeTxt
    ? Math.max(
        0,
        Math.min(
          1,
          (timeSec - activeTxt.startSec) / Math.max(1, activeTxt.durationSec)
        )
      )
    : 0.5;

  const v3Progress = activeV3
    ? Math.max(
        0,
        Math.min(
          1,
          (timeSec - activeV3.startSec) / Math.max(0.5, activeV3.durationSec)
        )
      )
    : 0;

  // Subtle broadcast Ken Burns zoom with 15.4% top-crop (-178px) so raw FOX bugs never bleed
  const imgScale = interpolate(cueProgress, [0, 1], [1.072, 1.104]);
  const imgOffsetX = -((1920 * imgScale - 1920) / 2);
  const imgOffsetY = -178;

  const backdropAsset = selectBackdropForScene(
    activeChapter.chapterIndex,
    activeTxt?.cueId,
    isFootHaloPlaying
  );

  // Determine Pro-Edit Callout Pill slide-in animation (ONLY visible during active Pro-Edits!)
  const activeProClip = isFootHaloPlaying
    ? activeV3
    : is3DPlatePlaying
    ? activeV2
    : isVoronoiPlaying
    ? activeV3
    : undefined;

  let proPillSlideX = 32;
  let proPillOpacity = 0;
  let proPillText = '';

  if (activeProClip) {
    const localF = Math.max(0, frame - activeProClip.startFrame);
    const durF = Math.max(18, activeProClip.durationInFrames);
    const enterT = interpolate(localF, [0, 8], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
    const exitT = interpolate(localF, [durF - 8, durF], [1, 0], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
    const vis = Math.min(enterT, exitT);
    proPillOpacity = vis;
    proPillSlideX = (1 - vis) * 28;

    const hasJCut = Boolean(activeA1?.badgeText?.includes('J '));
    const jCutTag = hasJCut ? ' • ✂️ J-Cut' : '';

    if (isFootHaloPlaying) {
      proPillText = `🎯 Foot-Halo + SAM2 Occlusion • 🐢 RIFE 0.55x${jCutTag}`;
    } else if (is3DPlatePlaying) {
      proPillText = `🧊 ${formatPlateShortBadge(
        activeV2?.remotionPlateId
      )}${jCutTag}`;
    } else if (isVoronoiPlaying) {
      proPillText = `📐 All-22 Voronoi Pitch Control • 22 Routes${jCutTag}`;
    }
  }

  const scorebugText = activeTxt?.scorebug || activeChapter.scorebug;
  const {ne: neScore, atl: atlScore} = parseScorebugScores(scorebugText);
  const gameClockText = activeTxt?.gameClock || 'LIVE';
  const neWpPct = resolveAccurateNeWinProbPct(
    scorebugText,
    gameClockText,
    activeTxt?.winProbNe,
    activeChapter.telemetryTier
  );
  const subtitleClause = extractActiveSubtitleClause(
    activeTxt?.narrationVi || activeChapter.titleVi,
    cueProgress
  );

  return (
    <AbsoluteFill
      style={{
        backgroundColor: PALETTE.bgObsidian,
        fontFamily: FONTS.body,
        color: PALETTE.textWhite,
      }}
    >
      {/* =====================================================================
          DECLUTTERED CAPCUT-STYLE REMOTION STUDIO SEQUENCE TREE (~74 ROWS)
          1) 13 Chapter Master Sequences (🎬 Ch01..Ch13)
          2) 37 Active Pro-Edit Foot-Halo + RIFE Sequences (🎯)
          3) 24 Remotion 3D Motion Plate Sequences (🧊)
          (Zero redundant V1 / A2 / FIX / Voronoi clutter wrappers!)
         ===================================================================== */}
      {DRAFT_TIMELINE_DATA.chapters.map((ch) => (
        <Sequence
          key={`capcut-ch-${ch.chapterIndex}`}
          name={formatChapterSeqName(ch)}
          from={ch.startFrame}
          durationInFrames={ch.durationInFrames}
          layout="none"
        >
          <React.Fragment />
        </Sequence>
      ))}

      {activeFootHaloSequences.map((v3) => (
        <Sequence
          key={`capcut-fh-${v3.id}`}
          name={formatFootHaloSeqName(v3, txtByCueId[v3.cueId])}
          from={v3.startFrame}
          durationInFrames={v3.durationInFrames}
          layout="none"
        >
          <React.Fragment />
        </Sequence>
      ))}

      {/* =====================================================================
          1. FULL-BLEED UNOBSTRUCTED 16:9 STADIUM STAGE (x = 0..1920, y = 90..940)
         ===================================================================== */}
      <div
        style={{
          position: 'absolute',
          left: 0,
          top: 90,
          width: 1920,
          height: 850,
          overflow: 'hidden',
          backgroundColor: '#040C09',
          zIndex: 5,
        }}
      >
        <Img
          src={staticFile(backdropAsset)}
          style={{
            position: 'absolute',
            left: 0,
            top: 0,
            width: 1920,
            height: 1080,
            transformOrigin: '0 0',
            transform: `translate(${imgOffsetX.toFixed(
              2
            )}px, ${imgOffsetY}px) scale(${imgScale.toFixed(4)})`,
            filter: isVoronoiPlaying
              ? 'brightness(0.46) contrast(1.08) saturate(0.92)'
              : 'brightness(0.92) contrast(1.06)',
          }}
        />

        {/* Subtle cinema top & bottom feather gradients inside y = 90..940 */}
        <div
          style={{
            position: 'absolute',
            left: 0,
            right: 0,
            top: 0,
            height: 44,
            background:
              'linear-gradient(180deg, rgba(5, 14, 11, 0.72) 0%, rgba(5, 14, 11, 0) 100%)',
            pointerEvents: 'none',
          }}
        />
        <div
          style={{
            position: 'absolute',
            left: 0,
            right: 0,
            bottom: 0,
            height: 78,
            background:
              'linear-gradient(0deg, rgba(5, 14, 11, 0.84) 0%, rgba(5, 14, 11, 0) 100%)',
            pointerEvents: 'none',
          }}
        />

        {/* All-22 Voronoi Pitch Control (only during tactical chalkboard cues) */}
        {isVoronoiPlaying && activeV3 && (
          <CleanVoronoiPitchOverlay
            formationName={activeV3.formation || 'spread_2x2'}
            progress={v3Progress}
            stageWidth={1920}
            stageHeight={850}
          />
        )}

        {/* Perspective-Flattened Under-Boot Foot Rings (ONLY during active Foot-Halo edits!) */}
        {isFootHaloPlaying && activeV3?.footPlayers && (
          <CapCutFootRingOverlay
            backdrop={backdropAsset}
            players={activeV3.footPlayers}
            imgScale={imgScale}
            imgOffsetX={imgOffsetX}
            imgOffsetY={imgOffsetY}
            progress={v3Progress}
            stageWidth={1920}
            stageHeight={850}
          />
        )}
      </div>

      {/* =====================================================================
          2. LIVE REMOTION 3D MOTION PLATES (24 Sequences in y = 104..850)
         ===================================================================== */}
      {DRAFT_TIMELINE_DATA.tracks.V2.map((v2) => (
        <Sequence
          key={`capcut-v2-${v2.id}`}
          name={formatV2PlateSeqName(v2, txtByCueId[v2.cueId])}
          from={v2.startFrame}
          durationInFrames={v2.durationInFrames}
          layout="none"
        >
          <div
            style={{
              position: 'absolute',
              inset: 0,
              zIndex: 12,
              pointerEvents: 'none',
            }}
          >
            <LiveRemotion3DPlateRenderer plateId={v2.remotionPlateId} />
          </div>
        </Sequence>
      ))}

      {/* =====================================================================
          3. SLEEK MINIMAL CAPCUT TOP PILLS (y = 26..66, strictly < y=90)
         ===================================================================== */}
      {/* Top-Left Minimal Draft Pill */}
      <div
        style={{
          position: 'absolute',
          left: 36,
          top: 26,
          height: 40,
          borderRadius: 999,
          backgroundColor: 'rgba(9, 20, 17, 0.88)',
          border: '1px solid rgba(255, 255, 255, 0.16)',
          padding: '0 16px',
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          boxShadow: '0 6px 18px rgba(0, 0, 0, 0.45)',
          zIndex: 30,
        }}
      >
        <span
          style={{
            width: 8,
            height: 8,
            borderRadius: '50%',
            backgroundColor: '#10B981',
            boxShadow: '0 0 8px #10B981',
          }}
        />
        <span
          style={{
            fontSize: 13.5,
            fontWeight: 700,
            color: '#F8FAFC',
            fontFamily: FONTS.mono,
            letterSpacing: 0.3,
          }}
        >
          ✂️ DRAFT • Ch{String(activeChapter.chapterIndex).padStart(2, '0')} •{' '}
          {formatMmSs(timeSec)}
        </span>
      </div>

      {/* Top-Right Compact Pro-Edit Callout Pill (Slides in ONLY during Pro-Edit points!) */}
      {activeProClip && proPillOpacity > 0.01 && (
        <div
          style={{
            position: 'absolute',
            right: 36,
            top: 26,
            height: 40,
            borderRadius: 999,
            backgroundColor: 'rgba(9, 22, 18, 0.90)',
            border: `1.2px solid ${
              isFootHaloPlaying
                ? 'rgba(251, 191, 36, 0.65)'
                : is3DPlatePlaying
                ? 'rgba(56, 189, 248, 0.65)'
                : 'rgba(20, 184, 166, 0.65)'
            }`,
            padding: '0 18px',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            opacity: proPillOpacity,
            transform: `translateX(${proPillSlideX.toFixed(1)}px)`,
            boxShadow: '0 6px 20px rgba(0, 0, 0, 0.5)',
            zIndex: 30,
          }}
        >
          <span
            style={{
              fontSize: 13.5,
              fontWeight: 700,
              color: '#F8FAFC',
              letterSpacing: 0.2,
            }}
          >
            {proPillText}
          </span>
        </div>
      )}

      {/* =====================================================================
          4. CLEAN VIETNAMESE SUBTITLE (y = 895..950, x = 160..1760)
             Followed by mandatory 15px safe buffer at y = 960..975!
         ===================================================================== */}
      {subtitleClause && (
        <div
          style={{
            position: 'absolute',
            left: 160,
            top: 896,
            width: 1600,
            height: 52,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            pointerEvents: 'none',
            zIndex: 30,
          }}
        >
          <div
            style={{
              backgroundColor: 'rgba(5, 13, 10, 0.86)',
              border: '1px solid rgba(255, 255, 255, 0.14)',
              borderRadius: 10,
              padding: '8px 24px',
              fontSize: 20,
              fontWeight: 600,
              color: '#F8FAFC',
              textShadow: '0 2px 6px rgba(0, 0, 0, 0.95)',
              maxWidth: 1520,
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
            }}
          >
            {subtitleClause}
          </div>
        </div>
      )}

      {/* =====================================================================
          5. CRISP BROADCAST SCOREBUG HUD (y = 975..1045, height = 70)
             Strictly preserves the >= 15px safe buffer at y = 960..975!
         ===================================================================== */}
      <div
        style={{
          position: 'absolute',
          left: 500,
          top: 975,
          width: 920,
          height: 70,
          borderRadius: 12,
          backgroundColor: 'rgba(7, 16, 14, 0.96)',
          border: '1.5px solid rgba(245, 158, 11, 0.55)',
          boxShadow: '0 10px 28px rgba(0, 0, 0, 0.85)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          overflow: 'hidden',
          boxSizing: 'border-box',
          zIndex: 30,
        }}
      >
        {/* Left Team Scores: NE vs ATL */}
        <div style={{display: 'flex', alignItems: 'center', height: '100%'}}>
          <div
            style={{
              height: '100%',
              padding: '0 20px',
              background:
                'linear-gradient(90deg, #002244 0%, rgba(0, 34, 68, 0.82) 100%)',
              borderRight: '1px solid rgba(255, 255, 255, 0.14)',
              display: 'flex',
              alignItems: 'center',
              gap: 12,
            }}
          >
            <span
              style={{
                fontSize: 15,
                fontWeight: 800,
                color: '#CBD5E1',
                letterSpacing: 0.8,
              }}
            >
              NE
            </span>
            <span
              style={{
                fontSize: 25,
                fontWeight: 900,
                color: '#FFFFFF',
                fontFamily: FONTS.mono,
              }}
            >
              {neScore}
            </span>
          </div>

          <div
            style={{
              height: '100%',
              padding: '0 20px',
              background:
                'linear-gradient(90deg, #A71930 0%, rgba(167, 25, 48, 0.82) 100%)',
              borderRight: '1px solid rgba(255, 255, 255, 0.14)',
              display: 'flex',
              alignItems: 'center',
              gap: 12,
            }}
          >
            <span
              style={{
                fontSize: 15,
                fontWeight: 800,
                color: '#FECDD3',
                letterSpacing: 0.8,
              }}
            >
              ATL
            </span>
            <span
              style={{
                fontSize: 25,
                fontWeight: 900,
                color: '#FFFFFF',
                fontFamily: FONTS.mono,
              }}
            >
              {atlScore}
            </span>
          </div>
        </div>

        {/* Center Clock & Championship Context */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 16,
            padding: '0 16px',
          }}
        >
          <span
            style={{
              backgroundColor: 'rgba(251, 191, 36, 0.14)',
              border: '1px solid rgba(251, 191, 36, 0.45)',
              color: PALETTE.goldBright,
              fontSize: 14.5,
              fontWeight: 800,
              padding: '4px 12px',
              borderRadius: 6,
              fontFamily: FONTS.mono,
            }}
          >
            {gameClockText}
          </span>
          <span
            style={{
              fontSize: 13.5,
              fontWeight: 700,
              color: '#CBD5E1',
              letterSpacing: 0.8,
            }}
          >
            SUPER BOWL LI • HOUSTON
          </span>
        </div>

        {/* Right Progressive Anti-Spoiler Win Probability */}
        <div
          style={{
            paddingRight: 20,
            display: 'flex',
            alignItems: 'center',
          }}
        >
          <span
            style={{
              backgroundColor: 'rgba(16, 185, 129, 0.14)',
              border: '1px solid rgba(20, 184, 166, 0.5)',
              borderRadius: 8,
              padding: '5px 12px',
              fontSize: 13.5,
              fontWeight: 800,
              color: neWpPct >= 50 ? '#6EE7B7' : '#FDE68A',
              fontFamily: FONTS.mono,
            }}
          >
            {neWpPct >= 50
              ? `NE WP ${neWpPct.toFixed(1)}%`
              : `ATL WP ${(100 - neWpPct).toFixed(1)}%`}
          </span>
        </div>
      </div>
    </AbsoluteFill>
  );
};
