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

export type GameTier = 'pre_game' | 'in_game' | 'post_game';

interface StatMetric {
  label: string;
  value: string;
  barPct: number;
  highlight?: boolean;
}

interface TierSpec {
  headerBadge: string;
  headerTitle: string;
  centerTop: string;
  centerMain: string;
  centerSub: string;
  centerFooter: string;
  bradyBadge: string;
  bradyStats: StatMetric[];
  ryanBadge: string;
  ryanStats: StatMetric[];
  bottomTickerLeft: string;
  bottomTickerCenter: string;
  bottomTickerRight: string;
  goldAura?: boolean;
}

const TIER_CONFIGS: Record<GameTier, TierSpec> = {
  // STRICT ANTI-SPOILER PRE-GAME ONLY (Zero mention of 466 YDS, 28-3, 34-28, OT, or 5th ring won)
  pre_game: {
    headerBadge: 'SUPER BOWL LI • PRE-GAME TALE OF THE TAPE',
    headerTitle: '2016 REGULAR SEASON ENTRY TELEMETRY • NRG STADIUM',
    centerTop: 'OPENING ODDS',
    centerMain: 'VS',
    centerSub: '50.0% — 50.0%',
    centerFooter: 'AFC #1 SEED vs NFC #2 SEED',
    bradyBadge: 'SEEKING HISTORIC 5TH SUPER BOWL RING',
    bradyStats: [
      {label: '2016 PASSING YARDS (12 GMS)', value: '3,554 PASS YDS', barPct: 78},
      {label: 'TD / INT RATIO (NFL RECORD)', value: '28 TD • 2 INT', barPct: 95, highlight: true},
      {label: '2016 PASSER RATING', value: '112.2 RTG', barPct: 90},
      {label: 'CHAMPIONSHIP PEDIGREE', value: '4X SB CHAMP • 3X MVP', barPct: 92},
    ],
    ryanBadge: '2016 NFL REGULAR SEASON MVP & ALL-PRO',
    ryanStats: [
      {label: '2016 PASSING YARDS (16 GMS)', value: '4,944 PASS YDS', barPct: 96, highlight: true},
      {label: 'TOUCHDOWNS / INTERCEPTIONS', value: '38 TD • 7 INT', barPct: 91},
      {label: 'NFL-LEADING PASSER RATING', value: '117.1 RTG • 9.3 Y/A', barPct: 95, highlight: true},
      {label: 'SCORING OFFENSE RANK', value: '33.8 PTS/G (#1 NFL)', barPct: 94},
    ],
    bottomTickerLeft: 'PATRIOTS #1 SCORING DEFENSE (15.6 PPG ALLOWED)',
    bottomTickerCenter: 'KICKOFF MATCHUP • ZERO MARGIN FOR ERROR',
    bottomTickerRight: 'FALCONS #1 SCORING OFFENSE (540 TOTAL POINTS)',
    goldAura: false,
  },

  // STRICT ANTI-SPOILER IN-GAME ONLY (Zero 34-28, Zero FINAL)
  in_game: {
    headerBadge: 'IN-GAME TELEMETRY • DEFICIT PRESSURE',
    headerTitle: 'LIVE MOMENTUM & SNAP VOLUME CLASH • CRUNCH TIME',
    centerTop: 'LEVERAGE INDEX',
    centerMain: 'LIVE',
    centerSub: 'HIGH PRESSURE',
    centerFooter: 'HURRY-UP TEMPO vs PASS RUSH',
    bradyBadge: 'NO-HUDDLE HURRY-UP • EMPTY BACKFIELD SURGE',
    bradyStats: [
      {label: 'LIVE PASSING LINE', value: '26/41 • 246 YDS', barPct: 74},
      {label: 'OFFENSIVE TEMPO METER', value: 'NO-HUDDLE OVERDRIVE', barPct: 94, highlight: true},
      {label: 'HIGH-VOLUME SNAP PRESSURE', value: 'RELENTLESS SNAP PACE', barPct: 91, highlight: true},
      {label: 'PRIMARY TACTICAL TARGETS', value: 'WHITE • EDELMAN • AMENDOLA', barPct: 86},
    ],
    ryanBadge: 'EXPLOSIVE PLAY-ACTION • POCKET COLLAPSE ALERT',
    ryanStats: [
      {label: 'LIVE EFFICIENCY LINE', value: '17/23 • 284 YDS • 2 TD', barPct: 90, highlight: true},
      {label: 'LIVE PASSER RATING', value: '144.1 PASSER RTG', barPct: 95},
      {label: 'INTERIOR POCKET HEAT', value: 'B-GAP BLITZ DANGER', barPct: 84, highlight: true},
      {label: 'DEFENSIVE FATIGUE EXPOSURE', value: 'TIME-ON-FIELD RISING', barPct: 88},
    ],
    bottomTickerLeft: 'NE ADJUSTMENT: SPREAD 5-WIDE & SLOT OPTION ROUTES',
    bottomTickerCenter: 'IN-GAME TELEMETRY • DEFICIT PRESSURE ACTIVE',
    bottomTickerRight: 'ATL CHALLENGE: CONTAIN INTERIOR RUSH & CLOCK',
    goldAura: false,
  },

  // POST-GAME HISTORIC CHAMPIONSHIP AUTOPSY (Act 7)
  post_game: {
    headerBadge: 'HISTORIC CHAMPIONSHIP AUTOPSY • FINAL OT',
    headerTitle: 'PATRIOTS 34 - 28 FALCONS (OT) • RECORD-SHATTERING FINALE',
    centerTop: 'FINAL SCORE',
    centerMain: '34 - 28',
    centerSub: 'OVERTIME',
    centerFooter: 'GREATEST COMEBACK (+25 PTS)',
    bradyBadge: '5X SUPER BOWL CHAMPION • 4X SUPER BOWL MVP',
    bradyStats: [
      {label: 'ALL-TIME SUPER BOWL RECORD', value: '43/62 • 466 PASS YDS', barPct: 100, highlight: true},
      {label: 'OFFENSIVE WORKLOAD RECORD', value: '93 OFFENSIVE SNAPS', barPct: 98, highlight: true},
      {label: 'UNANSWERED SCORING SURGE', value: '31 - 0 CLOSING RUN', barPct: 97},
      {label: 'OVERTIME WALK-OFF MARCH', value: '75 YDS • 8 PLAYS • TD', barPct: 96},
    ],
    ryanBadge: 'HIGHEST PASSER RATING IN SUPER BOWL LOSS',
    ryanStats: [
      {label: 'FINAL PASSING EFFICIENCY', value: '17/23 • 284 YDS • 2 TD', barPct: 88},
      {label: 'HISTORIC PASSER RATING', value: '144.1 RTG • 0 INT', barPct: 93, highlight: true},
      {label: 'OFFENSIVE SNAP DEFICIT', value: '46 OFFENSIVE SNAPS', barPct: 49},
      {label: 'FOURTH-QUARTER COLLAPSE', value: '5 SACKS • 1 STRIP-SACK', barPct: 76},
    ],
    bottomTickerLeft: 'TOM BRADY: 5TH LOMBARDI TROPHY • 4TH SB MVP',
    bottomTickerCenter: 'SUPER BOWL LI • FIRST OVERTIME IN SB HISTORY',
    bottomTickerRight: 'JAMES WHITE: 14 REC • 139 YDS • 20 PTS (SB RECORD)',
    goldAura: true,
  },
};

export const HeadToHeadPlate: React.FC<{tier: GameTier}> = ({tier}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const spec = TIER_CONFIGS[tier];

  const introSpring = spring({
    frame,
    fps,
    config: {damping: 16, stiffness: 120, mass: 0.9},
  });

  const floatAngle = Math.sin(frame / 22) * 1.8;
  const floatY = Math.cos(frame / 19) * 4.5;
  const sheenPos = ((frame * 1.9) % 260) - 60;
  const pulseGlow = 0.55 + 0.45 * Math.sin(frame / 12);

  const renderPlayerCard = (
    side: 'left' | 'right',
    name: string,
    teamLabel: string,
    jersey: string,
    portraitPath: string,
    badge: string,
    stats: StatMetric[],
    primaryColor: string,
    accentColor: string,
    isChampion: boolean
  ) => {
    const isLeft = side === 'left';
    const baseRotY = isLeft ? 8.5 + floatAngle : -8.5 + floatAngle;
    const slideX = interpolate(introSpring, [0, 1], [isLeft ? -90 : 90, 0]);

    return (
      <div
        style={{
          width: 650,
          height: 552,
          perspective: 1200,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        <div
          style={{
            width: '100%',
            height: '100%',
            borderRadius: 22,
            padding: '20px 24px',
            boxSizing: 'border-box',
            position: 'relative',
            overflow: 'hidden',
            transform: `translateX(${slideX}px) translateY(${isLeft ? floatY : -floatY}px) rotateY(${baseRotY}deg)`,
            transformStyle: 'preserve-3d',
            background: isChampion
              ? `linear-gradient(145deg, rgba(0, 34, 68, 0.92) 0%, rgba(12, 33, 27, 0.95) 58%, rgba(245, 158, 11, 0.25) 100%)`
              : `linear-gradient(145deg, ${primaryColor}E6 0%, rgba(9, 24, 20, 0.95) 72%, ${accentColor}33 100%)`,
            border: isChampion
              ? `2.5px solid rgba(251, 191, 36, ${0.65 + 0.35 * pulseGlow})`
              : `2px solid ${accentColor}`,
            boxShadow: isChampion
              ? `0 18px 42px rgba(0,0,0,0.65), 0 0 34px rgba(245, 158, 11, ${0.28 + 0.2 * pulseGlow})`
              : `0 18px 42px rgba(0,0,0,0.65), 0 0 26px ${accentColor}44`,
          }}
        >
          {/* Moving Broadcast Glass Specular Sheen */}
          <div
            style={{
              position: 'absolute',
              top: -80,
              left: `${sheenPos}%`,
              width: 140,
              height: 760,
              background:
                'linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.09) 50%, transparent 100%)',
              transform: 'rotate(24deg)',
              pointerEvents: 'none',
            }}
          />

          {/* Giant Jersey Watermark */}
          <div
            style={{
              position: 'absolute',
              right: 18,
              top: 6,
              fontSize: 118,
              fontWeight: 900,
              fontFamily: FONTS.display,
              color: 'rgba(255,255,255,0.06)',
              lineHeight: 1,
              letterSpacing: -4,
              pointerEvents: 'none',
            }}
          >
            #{jersey}
          </div>

          {/* Top Hero Row: Portrait + Name/Team */}
          <div style={{display: 'flex', alignItems: 'center', gap: 20, marginBottom: 14}}>
            <div
              style={{
                width: 124,
                height: 124,
                borderRadius: '50%',
                padding: 4,
                background: isChampion
                  ? `linear-gradient(135deg, ${PALETTE.goldBright}, ${PALETTE.emerald})`
                  : `linear-gradient(135deg, ${accentColor}, #FFFFFF88)`,
                boxShadow: `0 0 22px ${isChampion ? PALETTE.gold : accentColor}88`,
                flexShrink: 0,
              }}
            >
              <Img
                src={staticFile(portraitPath)}
                style={{
                  width: '100%',
                  height: '100%',
                  borderRadius: '50%',
                  objectFit: 'cover',
                  backgroundColor: '#0A1612',
                }}
              />
            </div>

            <div style={{flex: 1, minWidth: 0}}>
              <div
                style={{
                  display: 'inline-block',
                  padding: '3px 11px',
                  borderRadius: 999,
                  backgroundColor: isChampion ? PALETTE.gold : accentColor,
                  color: isChampion ? '#050E0B' : '#FFFFFF',
                  fontSize: 12.5,
                  fontWeight: 800,
                  letterSpacing: 1.1,
                  marginBottom: 6,
                }}
              >
                {teamLabel} • QB #{jersey}
              </div>
              <div
                style={{
                  fontSize: 38,
                  fontWeight: 900,
                  fontFamily: FONTS.display,
                  letterSpacing: 0.6,
                  lineHeight: 1.05,
                  color: '#FFFFFF',
                  textShadow: '0 3px 12px rgba(0,0,0,0.75)',
                }}
              >
                {name}
              </div>
              <div
                style={{
                  marginTop: 7,
                  fontSize: 13.5,
                  fontWeight: 700,
                  color: isChampion ? PALETTE.goldBright : '#6EE7B7',
                  letterSpacing: 0.5,
                }}
              >
                {badge}
              </div>
            </div>
          </div>

          {/* 4 Animated Telemetry Bars */}
          <div style={{display: 'flex', flexDirection: 'column', gap: 11, marginTop: 8}}>
            {stats.map((st, idx) => {
              const rowSpring = spring({
                frame: Math.max(0, frame - 8 - idx * 5),
                fps,
                config: {damping: 18, stiffness: 110},
              });
              const liveWave = 1.2 * Math.sin((frame + idx * 14) / 15);
              const widthPct = Math.min(100, Math.max(8, st.barPct * rowSpring + liveWave));

              return (
                <div
                  key={st.label}
                  style={{
                    backgroundColor: 'rgba(5, 14, 11, 0.68)',
                    borderRadius: 12,
                    padding: '10px 14px',
                    border: st.highlight
                      ? `1px solid ${isChampion ? PALETTE.gold : PALETTE.emerald}88`
                      : '1px solid rgba(255,255,255,0.1)',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'baseline',
                      marginBottom: 6,
                    }}
                  >
                    <span
                      style={{
                        fontSize: 12.5,
                        fontWeight: 700,
                        color: PALETTE.textSilver,
                        letterSpacing: 0.7,
                      }}
                    >
                      {st.label}
                    </span>
                    <span
                      style={{
                        fontSize: 18.5,
                        fontWeight: 900,
                        fontFamily: FONTS.display,
                        color: st.highlight ? PALETTE.goldBright : '#FFFFFF',
                        letterSpacing: 0.4,
                      }}
                    >
                      {st.value}
                    </span>
                  </div>
                  <div
                    style={{
                      width: '100%',
                      height: 8,
                      borderRadius: 999,
                      backgroundColor: 'rgba(255,255,255,0.09)',
                      overflow: 'hidden',
                    }}
                  >
                    <div
                      style={{
                        width: `${widthPct}%`,
                        height: '100%',
                        borderRadius: 999,
                        background: st.highlight
                          ? `linear-gradient(90deg, ${PALETTE.emerald}, ${PALETTE.goldBright})`
                          : `linear-gradient(90deg, ${accentColor}, ${PALETTE.teal})`,
                        boxShadow: `0 0 10px ${st.highlight ? PALETTE.gold : accentColor}`,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  };

  return (
    <BroadcastSafeStage16x9
      accentLeft={PALETTE.patriotsBlueGlow}
      accentRight={PALETTE.falconsBrightRed}
    >
      {/* Golden Confetti Shimmer strictly for Post-Game */}
      {spec.goldAura &&
        Array.from({length: 18}).map((_, idx) => {
          const x = ((idx * 97 + frame * (1.2 + (idx % 3) * 0.4)) % 1620) + 30;
          const y = ((idx * 61 + frame * (2.1 + (idx % 4) * 0.5)) % 690) + 25;
          return (
            <div
              key={idx}
              style={{
                position: 'absolute',
                left: x,
                top: y,
                width: 8,
                height: 5,
                borderRadius: 2,
                backgroundColor: idx % 2 === 0 ? PALETTE.goldBright : PALETTE.emerald,
                opacity: 0.45,
                transform: `rotate(${frame * 5 + idx * 25}deg)`,
              }}
            />
          );
        })}

      {/* Top Header Strip inside Safe Stage */}
      <div
        style={{
          height: 64,
          padding: '10px 28px 0 28px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <div
          style={{
            padding: '6px 16px',
            borderRadius: 999,
            background: `linear-gradient(90deg, ${PALETTE.emerald}, ${PALETTE.teal})`,
            color: '#04120E',
            fontWeight: 900,
            fontSize: 13.5,
            letterSpacing: 1.2,
          }}
        >
          {spec.headerBadge}
        </div>
        <div
          style={{
            fontSize: 16,
            fontWeight: 800,
            letterSpacing: 1.3,
            color: spec.goldAura ? PALETTE.goldBright : '#E2E8F0',
          }}
        >
          {spec.headerTitle}
        </div>
      </div>

      {/* Main 3D Perspective Clash Stage */}
      <div
        style={{
          height: 586,
          padding: '0 26px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        {renderPlayerCard(
          'left',
          'TOM BRADY',
          'NEW ENGLAND PATRIOTS',
          '12',
          'headshots/tom_brady.png',
          spec.bradyBadge,
          spec.bradyStats,
          PALETTE.patriotsNavy,
          PALETTE.patriotsRed,
          Boolean(spec.goldAura)
        )}

        {/* Center Broadcast Clash Reactor */}
        <div
          style={{
            width: 278,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            textAlign: 'center',
            transform: `scale(${interpolate(introSpring, [0, 1], [0.7, 1])})`,
          }}
        >
          {spec.goldAura && (
            <Img
              src={staticFile('editorial/vince_lombardi_trophy.png')}
              style={{
                width: 78,
                height: 78,
                objectFit: 'contain',
                marginBottom: 8,
                filter: 'drop-shadow(0 0 16px rgba(251, 191, 36, 0.75))',
              }}
            />
          )}
          <div
            style={{
              fontSize: 12.5,
              fontWeight: 800,
              letterSpacing: 1.8,
              color: PALETTE.teal,
              marginBottom: 8,
            }}
          >
            {spec.centerTop}
          </div>

          <div
            style={{
              width: 176,
              height: 176,
              borderRadius: '50%',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              background:
                'radial-gradient(circle, rgba(12, 33, 27, 0.96) 0%, rgba(5, 14, 11, 0.98) 100%)',
              border: `3px solid ${spec.goldAura ? PALETTE.goldBright : PALETTE.emerald}`,
              boxShadow: `0 0 36px ${
                spec.goldAura ? 'rgba(245, 158, 11, 0.48)' : 'rgba(16, 185, 129, 0.42)'
              }`,
              position: 'relative',
            }}
          >
            {/* Rotating Outer Ring */}
            <div
              style={{
                position: 'absolute',
                inset: -11,
                borderRadius: '50%',
                border: '2px dashed rgba(245, 158, 11, 0.5)',
                transform: `rotate(${frame * 1.4}deg)`,
              }}
            />
            <div
              style={{
                fontSize: spec.centerMain.length > 4 ? 34 : 50,
                fontWeight: 900,
                fontFamily: FONTS.display,
                color: spec.goldAura ? PALETTE.goldBright : '#FFFFFF',
                letterSpacing: 1,
                lineHeight: 1.05,
              }}
            >
              {spec.centerMain}
            </div>
            <div
              style={{
                marginTop: 6,
                fontSize: 13.5,
                fontWeight: 800,
                color: '#A7F3D0',
                letterSpacing: 1,
              }}
            >
              {spec.centerSub}
            </div>
          </div>

          <div
            style={{
              marginTop: 16,
              padding: '7px 14px',
              borderRadius: 12,
              backgroundColor: 'rgba(12, 33, 27, 0.85)',
              border: '1px solid rgba(20, 184, 166, 0.4)',
              fontSize: 12.5,
              fontWeight: 800,
              color: '#F1F5F9',
              letterSpacing: 0.7,
            }}
          >
            {spec.centerFooter}
          </div>
        </div>

        {renderPlayerCard(
          'right',
          'MATT RYAN',
          'ATLANTA FALCONS',
          '2',
          'headshots/matt_ryan.png',
          spec.ryanBadge,
          spec.ryanStats,
          PALETTE.falconsRed,
          PALETTE.falconsBrightRed,
          false
        )}
      </div>

      {/* Bottom Analytical Strip strictly inside y <= 845 */}
      <div
        style={{
          height: 64,
          margin: '4px 26px 0 26px',
          padding: '0 22px',
          borderRadius: 14,
          backgroundColor: 'rgba(5, 14, 11, 0.86)',
          border: '1px solid rgba(20, 184, 166, 0.32)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          fontSize: 13.5,
          fontWeight: 800,
          letterSpacing: 0.7,
        }}
      >
        <span style={{color: '#93C5FD'}}>{spec.bottomTickerLeft}</span>
        <span
          style={{
            padding: '4px 14px',
            borderRadius: 999,
            backgroundColor: 'rgba(245, 158, 11, 0.18)',
            border: '1px solid rgba(245, 158, 11, 0.55)',
            color: PALETTE.goldBright,
          }}
        >
          {spec.bottomTickerCenter}
        </span>
        <span style={{color: '#FDA4AF'}}>{spec.bottomTickerRight}</span>
      </div>
    </BroadcastSafeStage16x9>
  );
};
