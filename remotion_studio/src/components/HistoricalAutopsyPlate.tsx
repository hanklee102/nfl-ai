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

export const HistoricalAutopsyPlate: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();

  const mainSpring = spring({
    frame,
    fps,
    config: {damping: 16, stiffness: 105},
  });

  const countProgress = interpolate(frame, [4, 78], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  const neSnaps = Math.round(93 * countProgress);
  const atlSnaps = Math.round(46 * countProgress);
  const neFirstDowns = Math.round(37 * countProgress);
  const atlFirstDowns = Math.round(17 * countProgress);
  const neYards = Math.round(546 * countProgress);
  const atlYards = Math.round(344 * countProgress);

  // SVG Donut math for Time of Possession (67.5% NE vs 32.5% ATL)
  const radius = 84;
  const circumference = 2 * Math.PI * radius;
  const neTopShare = 0.675 * mainSpring;
  const dashOffset = circumference * (1 - neTopShare);
  const floatTilt = Math.sin(frame / 24) * 1.4;

  return (
    <BroadcastSafeStage16x9
      accentLeft={PALETTE.patriotsBlueGlow}
      accentRight={PALETTE.gold}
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
              background: `linear-gradient(90deg, ${PALETTE.emerald}, ${PALETTE.goldBright})`,
              color: '#04120E',
              fontSize: 13.5,
              fontWeight: 900,
              letterSpacing: 1.2,
            }}
          >
            HISTORICAL AUTOPSY • DEFENSIVE EXHAUSTION
          </div>
          <div
            style={{
              fontSize: 23,
              fontWeight: 900,
              fontFamily: FONTS.display,
              letterSpacing: 0.6,
            }}
          >
            THE 93-SNAP AVALANCHE & TIME-OF-POSSESSION ASYMMETRY
          </div>
        </div>

        <div
          style={{
            padding: '6px 16px',
            borderRadius: 999,
            backgroundColor: 'rgba(245, 158, 11, 0.18)',
            border: '1.5px solid rgba(245, 158, 11, 0.65)',
            color: PALETTE.goldBright,
            fontSize: 14,
            fontWeight: 800,
          }}
        >
          FINAL: NE 34 - 28 ATL (OT)
        </div>
      </div>

      {/* Upper 2-Column 3D Perspective Telemetry Cards */}
      <div
        style={{
          display: 'flex',
          gap: 26,
          padding: '10px 32px 0 32px',
          height: 432,
          perspective: 1200,
        }}
      >
        {/* Left Panel: 93 Snaps vs 46 Snaps */}
        <div
          style={{
            flex: 1.15,
            borderRadius: 20,
            padding: '22px 26px',
            background:
              'linear-gradient(145deg, rgba(0, 34, 68, 0.72) 0%, rgba(7, 20, 16, 0.94) 70%)',
            border: '2px solid rgba(16, 185, 129, 0.48)',
            boxShadow: '0 16px 36px rgba(0,0,0,0.55)',
            transform: `rotateY(${2.5 + floatTilt}deg)`,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
            <div>
              <div
                style={{
                  fontSize: 13,
                  fontWeight: 800,
                  color: '#6EE7B7',
                  letterSpacing: 1.2,
                }}
              >
                TOTAL OFFENSIVE PLAY VOLUME (INCLUDING OVERTIME)
              </div>
              <div
                style={{
                  fontSize: 28,
                  fontWeight: 900,
                  fontFamily: FONTS.display,
                  marginTop: 4,
                }}
              >
                2.02x WORKLOAD RATIO
              </div>
            </div>
            <div style={{display: 'flex', gap: -8}}>
              {['headshots/tom_brady.png', 'headshots/james_white.png', 'headshots/julian_edelman.png'].map(
                (src) => (
                  <Img
                    key={src}
                    src={staticFile(src)}
                    style={{
                      width: 52,
                      height: 52,
                      borderRadius: '50%',
                      objectFit: 'cover',
                      border: `2px solid ${PALETTE.goldBright}`,
                      marginLeft: -8,
                    }}
                  />
                )
              )}
            </div>
          </div>

          {/* NE 93 Snaps Giant Bar */}
          <div>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'baseline',
                marginBottom: 8,
              }}
            >
              <span style={{fontSize: 18, fontWeight: 900, color: '#FFFFFF'}}>
                NEW ENGLAND PATRIOTS OFFENSE
              </span>
              <span
                style={{
                  fontSize: 46,
                  fontWeight: 900,
                  fontFamily: FONTS.display,
                  color: PALETTE.goldBright,
                  lineHeight: 1,
                }}
              >
                {neSnaps} SNAPS
              </span>
            </div>
            <div
              style={{
                height: 26,
                borderRadius: 999,
                backgroundColor: 'rgba(255,255,255,0.08)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${100 * mainSpring}%`,
                  height: '100%',
                  borderRadius: 999,
                  background: `linear-gradient(90deg, ${PALETTE.patriotsRed}, ${PALETTE.goldBright}, ${PALETTE.emerald})`,
                  boxShadow: '0 0 18px rgba(251, 191, 36, 0.65)',
                }}
              />
            </div>
          </div>

          {/* ATL 46 Snaps Comparison Bar */}
          <div>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'baseline',
                marginBottom: 8,
              }}
            >
              <span style={{fontSize: 18, fontWeight: 800, color: '#CBD5E1'}}>
                ATLANTA FALCONS OFFENSE
              </span>
              <span
                style={{
                  fontSize: 38,
                  fontWeight: 900,
                  fontFamily: FONTS.display,
                  color: '#FDA4AF',
                  lineHeight: 1,
                }}
              >
                {atlSnaps} SNAPS
              </span>
            </div>
            <div
              style={{
                height: 22,
                borderRadius: 999,
                backgroundColor: 'rgba(255,255,255,0.08)',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${(46 / 93) * 100 * mainSpring}%`,
                  height: '100%',
                  borderRadius: 999,
                  background: `linear-gradient(90deg, ${PALETTE.falconsRed}, ${PALETTE.falconsBrightRed})`,
                }}
              />
            </div>
          </div>

          <div
            style={{
              fontSize: 13.5,
              fontWeight: 700,
              color: '#A7F3D0',
              backgroundColor: 'rgba(5, 14, 11, 0.65)',
              padding: '9px 14px',
              borderRadius: 10,
              border: '1px solid rgba(16, 185, 129, 0.3)',
            }}
          >
            ATLANTA DEFENSE PLAYED +47 EXTRA SNAPS — EQUIVALENT TO AN ENTIRE SECOND NFL GAME
          </div>
        </div>

        {/* Right Panel: Time of Possession 40:31 (67.5%) vs 19:29 (32.5%) */}
        <div
          style={{
            flex: 0.85,
            borderRadius: 20,
            padding: '22px 26px',
            background:
              'linear-gradient(145deg, rgba(12, 33, 27, 0.92) 0%, rgba(5, 14, 11, 0.96) 100%)',
            border: '2px solid rgba(245, 158, 11, 0.48)',
            boxShadow: '0 16px 36px rgba(0,0,0,0.55)',
            transform: `rotateY(${-2.5 + floatTilt}deg)`,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <div
              style={{
                fontSize: 13,
                fontWeight: 800,
                color: PALETTE.goldBright,
                letterSpacing: 1.2,
              }}
            >
              TIME OF POSSESSION DOMINANCE
            </div>
            <div
              style={{
                fontSize: 26,
                fontWeight: 900,
                fontFamily: FONTS.display,
                marginTop: 4,
              }}
            >
              40:31 vs 19:29 CLOCK CONTROL
            </div>
          </div>

          <div style={{display: 'flex', alignItems: 'center', gap: 24}}>
            {/* Animated SVG Ring */}
            <div style={{position: 'relative', width: 204, height: 204, flexShrink: 0}}>
              <svg width={204} height={204}>
                <circle
                  cx={102}
                  cy={102}
                  r={radius}
                  fill="none"
                  stroke={PALETTE.falconsBrightRed}
                  strokeWidth={22}
                  opacity={0.75}
                />
                <circle
                  cx={102}
                  cy={102}
                  r={radius}
                  fill="none"
                  stroke={PALETTE.emerald}
                  strokeWidth={22}
                  strokeDasharray={circumference}
                  strokeDashoffset={dashOffset}
                  strokeLinecap="round"
                  transform="rotate(-90 102 102)"
                />
              </svg>
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <span
                  style={{
                    fontSize: 32,
                    fontWeight: 900,
                    fontFamily: FONTS.display,
                    color: '#6EE7B7',
                  }}
                >
                  {(67.5 * countProgress).toFixed(1)}%
                </span>
                <span style={{fontSize: 12, fontWeight: 800, color: '#CBD5E1'}}>
                  NE SHARE
                </span>
              </div>
            </div>

            <div style={{display: 'flex', flexDirection: 'column', gap: 16, flex: 1}}>
              <div
                style={{
                  padding: '12px 14px',
                  borderRadius: 12,
                  backgroundColor: 'rgba(16, 185, 129, 0.14)',
                  border: '1px solid rgba(16, 185, 129, 0.5)',
                }}
              >
                <div style={{fontSize: 12.5, fontWeight: 800, color: '#6EE7B7'}}>
                  PATRIOTS POSSESSION
                </div>
                <div
                  style={{
                    fontSize: 28,
                    fontWeight: 900,
                    fontFamily: FONTS.display,
                    color: '#FFFFFF',
                  }}
                >
                  40:31 (67.5%)
                </div>
              </div>

              <div
                style={{
                  padding: '12px 14px',
                  borderRadius: 12,
                  backgroundColor: 'rgba(225, 29, 72, 0.14)',
                  border: '1px solid rgba(225, 29, 72, 0.45)',
                }}
              >
                <div style={{fontSize: 12.5, fontWeight: 800, color: '#FDA4AF'}}>
                  FALCONS POSSESSION
                </div>
                <div
                  style={{
                    fontSize: 26,
                    fontWeight: 900,
                    fontFamily: FONTS.display,
                    color: '#F1F5F9',
                  }}
                >
                  19:29 (32.5%)
                </div>
              </div>
            </div>
          </div>

          <div style={{fontSize: 13, fontWeight: 700, color: '#CBD5E1'}}>
            PASS RUSH FATIGUE IN Q4 & OT: ZERO FALCONS DEFENSIVE STOPS ON FINAL 5 DRIVES
          </div>
        </div>
      </div>

      {/* Bottom 3-Card Record Strip strictly inside y <= 845 */}
      <div
        style={{
          display: 'flex',
          gap: 22,
          padding: '18px 32px 0 32px',
          height: 196,
        }}
      >
        {[
          {
            badge: 'ALL-TIME SUPER BOWL RECORD',
            title: 'FIRST DOWNS GAINED',
            main: `NE ${neFirstDowns}  vs  ATL ${atlFirstDowns}`,
            sub: '26 PASSING FIRST DOWNS BY TOM BRADY',
            accent: PALETTE.emerald,
          },
          {
            badge: 'OFFENSIVE YARDAGE GAP',
            title: 'TOTAL NET YARDS',
            main: `${neYards} YDS  vs  ${atlYards} YDS`,
            sub: '+202 NET YARD ADVANTAGE FOR NEW ENGLAND',
            accent: PALETTE.goldBright,
          },
          {
            badge: 'HISTORIC CLOSING AVALANCHE',
            title: 'UNANSWERED POINTS',
            main: '31 - 0 SURGE',
            sub: 'FROM Q3 2:06 (28-3) TO OVERTIME WALK-OFF TD',
            accent: PALETTE.teal,
          },
        ].map((card, idx) => {
          const cardPop = spring({
            frame: Math.max(0, frame - 14 - idx * 6),
            fps,
            config: {damping: 16, stiffness: 120},
          });
          return (
            <div
              key={card.title}
              style={{
                flex: 1,
                borderRadius: 18,
                padding: '16px 22px',
                backgroundColor: 'rgba(5, 14, 11, 0.88)',
                border: `1.5px solid ${card.accent}88`,
                transform: `scale(${interpolate(cardPop, [0, 1], [0.9, 1])})`,
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
              }}
            >
              <div
                style={{
                  fontSize: 12,
                  fontWeight: 900,
                  color: card.accent,
                  letterSpacing: 1.1,
                }}
              >
                {card.badge}
              </div>
              <div style={{fontSize: 15, fontWeight: 800, color: '#CBD5E1'}}>
                {card.title}
              </div>
              <div
                style={{
                  fontSize: 32,
                  fontWeight: 900,
                  fontFamily: FONTS.display,
                  color: '#FFFFFF',
                }}
              >
                {card.main}
              </div>
              <div style={{fontSize: 12.5, fontWeight: 700, color: '#94A3B8'}}>
                {card.sub}
              </div>
            </div>
          );
        })}
      </div>
    </BroadcastSafeStage16x9>
  );
};
