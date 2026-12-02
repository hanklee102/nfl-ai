import React from 'react';
import {
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import {BroadcastSafeStage16x9, FONTS, PALETTE} from '../theme';

interface WpNode {
  xNorm: number; // 0..1 across game timeline
  atlWp: number; // 0..100 (100 = ATL 100%, 0 = NE 100%)
  clockLabel: string;
  eventTitle?: string;
  eventSub?: string;
  pillPos?: {dx: number; dy: number};
  accent?: string;
  portrait?: string;
}

const WP_DATA: WpNode[] = [
  {xNorm: 0.0, atlWp: 50.0, clockLabel: 'Q1 15:00'},
  {xNorm: 0.14, atlWp: 52.0, clockLabel: 'Q1 0:00'},
  {xNorm: 0.24, atlWp: 74.2, clockLabel: 'Q2 12:15'},
  {xNorm: 0.34, atlWp: 84.8, clockLabel: 'Q2 8:48'},
  {
    xNorm: 0.42,
    atlWp: 93.6,
    clockLabel: 'Q2 2:21',
    eventTitle: 'ALFORD 82-YD PICK-SIX',
    eventSub: 'ATL 21 - 0 • 93.6% WP',
    pillPos: {dx: -275, dy: 28},
    accent: PALETTE.falconsBrightRed,
  },
  {xNorm: 0.48, atlWp: 91.2, clockLabel: 'HALFTIME (21-3)'},
  {
    xNorm: 0.58,
    atlWp: 99.8,
    clockLabel: 'Q3 8:31',
    eventTitle: 'PEAK CRISIS: 28 - 3',
    eventSub: 'FALCONS 99.8% WIN PROB',
    pillPos: {dx: -185, dy: 22},
    accent: PALETTE.goldBright,
    portrait: 'headshots/matt_ryan.png',
  },
  {xNorm: 0.66, atlWp: 98.4, clockLabel: 'Q3 2:06 (28-9)'},
  {
    xNorm: 0.75,
    atlWp: 89.4,
    clockLabel: 'Q4 8:31',
    eventTitle: 'HIGHTOWER STRIP-SACK',
    eventSub: 'B-GAP BLITZ TURNING POINT',
    pillPos: {dx: -335, dy: 102},
    accent: PALETTE.emerald,
    portrait: 'headshots/donta_hightower.png',
  },
  {xNorm: 0.81, atlWp: 78.5, clockLabel: 'Q4 5:56 (28-20)'},
  {
    xNorm: 0.87,
    atlWp: 64.0,
    clockLabel: 'Q4 2:28',
    eventTitle: 'EDELMAN MIRACLE CATCH',
    eventSub: 'MILLIMETERS OFF TURF',
    pillPos: {dx: -38, dy: -62},
    accent: PALETTE.teal,
    portrait: 'headshots/julian_edelman.png',
  },
  {xNorm: 0.92, atlWp: 50.0, clockLabel: 'Q4 0:57 (28-28 TIE)'},
  {xNorm: 0.96, atlWp: 26.0, clockLabel: 'OT COIN TOSS'},
  {
    xNorm: 1.0,
    atlWp: 0.0,
    clockLabel: 'OT 11:02',
    eventTitle: 'PATRIOTS 34 - 28 OT',
    eventSub: 'NE 100.0% • WHITE WALK-OFF',
    pillPos: {dx: -320, dy: -102},
    accent: PALETTE.goldBright,
    portrait: 'headshots/james_white.png',
  },
];

export const WinProbMiraclePlate: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const chartLeft = 118;
  const chartTop = 108;
  const chartW = 1450;
  const chartH = 515;

  // Sweep curve in first 175 frames, then live beacon + radar scanline for frames 175..240
  const revealProgress = interpolate(frame, [6, 172], [0.04, 1.0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const toScreen = (xNorm: number, atlWp: number) => {
    const x = chartLeft + xNorm * chartW;
    // Top of chart = ATL 100% (atlWp=100), Middle = 50%, Bottom = NE 100% (atlWp=0)
    const y = chartTop + ((100 - atlWp) / 100) * chartH;
    return {x, y};
  };

  // Build smooth SVG polyline + interpolated tip at revealProgress
  const visiblePts: Array<{x: number; y: number; atlWp: number}> = [];
  for (let i = 0; i < WP_DATA.length; i++) {
    const cur = WP_DATA[i];
    if (cur.xNorm <= revealProgress) {
      const p = toScreen(cur.xNorm, cur.atlWp);
      visiblePts.push({...p, atlWp: cur.atlWp});
    } else if (i > 0) {
      const prev = WP_DATA[i - 1];
      const segT = (revealProgress - prev.xNorm) / Math.max(0.0001, cur.xNorm - prev.xNorm);
      const interpWp = prev.atlWp + segT * (cur.atlWp - prev.atlWp);
      const p = toScreen(revealProgress, interpWp);
      visiblePts.push({...p, atlWp: interpWp});
      break;
    }
  }

  const tip = visiblePts[visiblePts.length - 1] ?? {
    ...toScreen(0, 50),
    atlWp: 50,
  };
  const midY = chartTop + chartH * 0.5;

  const linePath = visiblePts
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(' ');

  const areaPath =
    visiblePts.length >= 2
      ? `${linePath} L ${tip.x.toFixed(1)} ${midY.toFixed(1)} L ${visiblePts[0].x.toFixed(
          1
        )} ${midY.toFixed(1)} Z`
      : '';

  const neWinProb = Math.max(0, Math.min(100, 100 - tip.atlWp));
  const scanX = chartLeft + ((frame * 9.5) % chartW);

  return (
    <BroadcastSafeStage16x9
      accentLeft={PALETTE.falconsRed}
      accentRight={PALETTE.emerald}
    >
      {/* Header Row */}
      <div
        style={{
          height: 68,
          padding: '12px 32px 0 32px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div style={{display: 'flex', alignItems: 'center', gap: 14}}>
          <div
            style={{
              padding: '6px 15px',
              borderRadius: 999,
              background: `linear-gradient(90deg, ${PALETTE.goldBright}, ${PALETTE.emerald})`,
              color: '#04120E',
              fontSize: 13.5,
              fontWeight: 900,
              letterSpacing: 1.2,
            }}
          >
            STATISTICAL MIRACLE • 99.8% IMPROBABILITY
          </div>
          <div
            style={{
              fontSize: 23,
              fontWeight: 900,
              fontFamily: FONTS.display,
              letterSpacing: 0.6,
            }}
          >
            SUPER BOWL LI WIN PROBABILITY CURVE (28-3 DEFICIT TO OT WALK-OFF)
          </div>
        </div>

        {/* Live Telemetry Readout Pill */}
        <div
          style={{
            padding: '7px 18px',
            borderRadius: 999,
            backgroundColor: 'rgba(5, 14, 11, 0.88)',
            border: `1.5px solid ${neWinProb >= 50 ? PALETTE.emerald : PALETTE.falconsBrightRed}`,
            fontSize: 15,
            fontWeight: 900,
            fontFamily: FONTS.mono,
            color: neWinProb >= 50 ? '#6EE7B7' : '#FDA4AF',
          }}
        >
          {neWinProb >= 50
            ? `NE WIN PROB: ${neWinProb.toFixed(1)}%`
            : `ATL WIN PROB: ${tip.atlWp.toFixed(1)}%`}
        </div>
      </div>

      {/* SVG Analytical Chart Canvas */}
      <svg
        width={1680}
        height={575}
        style={{position: 'absolute', left: 0, top: 68, overflow: 'visible'}}
      >
        <defs>
          <linearGradient id="wpAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={PALETTE.falconsBrightRed} stopOpacity={0.44} />
            <stop offset="50%" stopColor="#0C211B" stopOpacity={0.08} />
            <stop offset="100%" stopColor={PALETTE.emerald} stopOpacity={0.48} />
          </linearGradient>
          <linearGradient id="wpStrokeGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#94A3B8" />
            <stop offset="45%" stopColor={PALETTE.falconsBrightRed} />
            <stop offset="62%" stopColor={PALETTE.goldBright} />
            <stop offset="85%" stopColor={PALETTE.teal} />
            <stop offset="100%" stopColor={PALETTE.emerald} />
          </linearGradient>
          <filter id="neonGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Chart Inner Backdrop */}
        <rect
          x={chartLeft}
          y={chartTop - 68}
          width={chartW}
          height={chartH}
          rx={16}
          fill="rgba(5, 14, 11, 0.72)"
          stroke="rgba(20, 184, 166, 0.28)"
          strokeWidth={1.5}
        />

        {/* Horizontal Probability Gridlines */}
        {[
          {pct: 100, label: 'ATL 100%', col: '#FDA4AF'},
          {pct: 75, label: 'ATL 75%', col: '#94A3B8'},
          {pct: 50, label: '50% EVEN', col: '#FBBF24'},
          {pct: 25, label: 'NE 75%', col: '#94A3B8'},
          {pct: 0, label: 'NE 100%', col: '#6EE7B7'},
        ].map((row) => {
          const gy = chartTop - 68 + ((100 - row.pct) / 100) * chartH;
          return (
            <g key={row.label}>
              <line
                x1={chartLeft}
                y1={gy}
                x2={chartLeft + chartW}
                y2={gy}
                stroke={row.pct === 50 ? 'rgba(251, 191, 36, 0.48)' : 'rgba(148, 163, 184, 0.16)'}
                strokeWidth={row.pct === 50 ? 2 : 1}
                strokeDasharray={row.pct === 50 ? '8 6' : '4 6'}
              />
              <text
                x={chartLeft - 14}
                y={gy + 5}
                textAnchor="end"
                fill={row.col}
                fontSize={13}
                fontWeight={800}
                fontFamily={FONTS.mono}
              >
                {row.label}
              </text>
            </g>
          );
        })}

        {/* Vertical Quarter Markers */}
        {[
          {xNorm: 0.0, q: 'KICKOFF'},
          {xNorm: 0.2, q: 'Q2'},
          {xNorm: 0.48, q: 'HALFTIME'},
          {xNorm: 0.68, q: 'Q4'},
          {xNorm: 0.93, q: 'OVERTIME'},
        ].map((qm) => {
          const qx = chartLeft + qm.xNorm * chartW;
          return (
            <g key={qm.q}>
              <line
                x1={qx}
                y1={chartTop - 68}
                x2={qx}
                y2={chartTop - 68 + chartH}
                stroke="rgba(20, 184, 166, 0.18)"
                strokeWidth={1}
              />
              <text
                x={qx + 6}
                y={chartTop - 68 + chartH - 10}
                fill="#94A3B8"
                fontSize={12.5}
                fontWeight={800}
                fontFamily={FONTS.body}
              >
                {qm.q}
              </text>
            </g>
          );
        })}

        {/* Sweeping Radar Scanline */}
        <line
          x1={scanX}
          y1={chartTop - 68}
          x2={scanX}
          y2={chartTop - 68 + chartH}
          stroke="rgba(20, 184, 166, 0.25)"
          strokeWidth={2}
        />

        {/* Area Fill & Glowing Curve (shifted by -68 since SVG starts at top=68) */}
        <g transform="translate(0, -68)">
          {areaPath && <path d={areaPath} fill="url(#wpAreaGrad)" />}
          {linePath && (
            <path
              d={linePath}
              fill="none"
              stroke="url(#wpStrokeGrad)"
              strokeWidth={5.5}
              strokeLinecap="round"
              strokeLinejoin="round"
              filter="url(#neonGlow)"
            />
          )}

          {/* Active Laser Beacon at Curve Tip */}
          <circle
            cx={tip.x}
            cy={tip.y}
            r={13 + 4 * Math.sin(frame / 6)}
            fill="none"
            stroke={PALETTE.goldBright}
            strokeWidth={2.5}
            opacity={0.75}
          />
          <circle cx={tip.x} cy={tip.y} r={7} fill="#FFFFFF" />
        </g>
      </svg>

      {/* Spring-Animated Rounded Callout Pills inside Safe Stage */}
      {WP_DATA.filter((n) => n.eventTitle && n.pillPos).map((node) => {
        const triggerFrame = Math.round(6 + node.xNorm * 164);
        if (frame < triggerFrame) return null;

        const pop = spring({
          frame: frame - triggerFrame,
          fps,
          config: {damping: 14, stiffness: 150},
        });
        const pt = toScreen(node.xNorm, node.atlWp);
        const px = Math.max(135, Math.min(1385, pt.x + (node.pillPos?.dx ?? 0)));
        const py = Math.max(118, Math.min(548, pt.y + (node.pillPos?.dy ?? 0)));

        return (
          <div
            key={node.clockLabel}
            style={{
              position: 'absolute',
              left: px,
              top: py,
              width: 268,
              padding: '8px 12px',
              borderRadius: 14,
              backgroundColor: 'rgba(5, 14, 11, 0.93)',
              border: `2px solid ${node.accent ?? PALETTE.emerald}`,
              boxShadow: '0 10px 24px rgba(0,0,0,0.65)',
              display: 'flex',
              alignItems: 'center',
              gap: 10,
              transform: `scale(${pop})`,
              transformOrigin: 'center center',
            }}
          >
            {node.portrait && (
              <Img
                src={staticFile(node.portrait)}
                style={{
                  width: 40,
                  height: 40,
                  borderRadius: '50%',
                  objectFit: 'cover',
                  border: `1.5px solid ${node.accent}`,
                  flexShrink: 0,
                }}
              />
            )}
            <div style={{minWidth: 0}}>
              <div
                style={{
                  fontSize: 11.5,
                  fontWeight: 900,
                  color: node.accent,
                  letterSpacing: 0.7,
                }}
              >
                {node.clockLabel} • {node.eventTitle}
              </div>
              <div
                style={{
                  fontSize: 12.5,
                  fontWeight: 700,
                  color: '#F1F5F9',
                  marginTop: 2,
                }}
              >
                {node.eventSub}
              </div>
            </div>
          </div>
        );
      })}

      {/* Bottom Summary Strip strictly inside y <= 845 */}
      <div
        style={{
          position: 'absolute',
          left: 32,
          right: 32,
          bottom: 18,
          height: 62,
          borderRadius: 14,
          padding: '0 24px',
          backgroundColor: 'rgba(8, 24, 19, 0.9)',
          border: '1px solid rgba(245, 158, 11, 0.45)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          fontSize: 14,
          fontWeight: 800,
        }}
      >
        <span style={{color: '#FDA4AF'}}>
          PEAK DEFICIT: Q3 8:31 • FALCONS 28 - 3 (99.8% WIN PROBABILITY)
        </span>
        <span style={{color: PALETTE.goldBright}}>
          0.2% MIRACLE SURVIVAL THRESHOLD
        </span>
        <span style={{color: '#6EE7B7'}}>
          CLOSING SURGE: PATRIOTS 31 UNANSWERED POINTS • 34-28 OT
        </span>
      </div>
    </BroadcastSafeStage16x9>
  );
};
