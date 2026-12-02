import React from 'react';
import {
  AbsoluteFill,
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import {FONTS, PALETTE} from '../theme';

interface ShortCaption {
  startSec: number;
  endSec: number;
  badge: string;
  line1: string;
  line2: string;
}

const SHORT_CAPTIONS: ShortCaption[] = [
  {
    startSec: 0.0,
    endSec: 3.1,
    badge: 'KHOẢNH KHẮC ĐỊNH MỆNH • HIỆP 3',
    line1: 'Sân vận động NRG, Houston — Giữa hiệp 3,',
    line2: 'bảng điện tử khổng lồ điểm con số 28 - 3!',
  },
  {
    startSec: 3.1,
    endSec: 6.0,
    badge: 'XÁC SUẤT THẮNG 99.8%',
    line1: 'Atlanta Falcons chạm tay vào chức vô địch,',
    line2: 'còn Tom Brady đứng trước vực thẳm 99.8% tuyệt vọng!',
  },
  {
    startSec: 6.0,
    endSec: 10.0,
    badge: 'SA BÀN ALL-22 • BƯỚC NGOẶT B-GAP',
    line1: "Pha đột kích Strip-Sack của Dont'a Hightower (#54)",
    line2: 'đánh sập túi bảo vệ và xoay chuyển toàn bộ cục diện!',
  },
  {
    startSec: 10.0,
    endSec: 14.0,
    badge: 'SIÊU PHẨM KHÔNG TƯỞNG',
    line1: 'Giữa 3 hậu vệ Falcons, Julian Edelman (#11)',
    line2: 'khống chế trái bóng chỉ cách mặt cỏ vài milimét!',
  },
  {
    startSec: 14.0,
    endSec: 18.6,
    badge: 'CUỘC LỘI NGƯỢC DÒNG VĨ ĐẠI',
    line1: 'Đường cong 99.8% rơi thẳng đứng về 0% —',
    line2: 'cơn địa chấn xác suất lớn nhất lịch sử NFL!',
  },
  {
    startSec: 18.6,
    endSec: 23.0,
    badge: 'BÀO MÒN THỂ LỰC • 93 PHA BÓNG',
    line1: '93 pha bóng tấn công nghẹt thở kéo trận đấu',
    line2: 'vào hiệp phụ đầu tiên trong lịch sử Super Bowl!',
  },
  {
    startSec: 23.0,
    endSec: 29.0,
    badge: 'PHIM TÀI LIỆU CHIẾN THUẬT 60 PHÚT',
    line1: 'Xem trọn bộ 60 phút phân tích chuyên sâu All-22',
    line2: 'bấm ngay vào video liên kết đầy đủ bên dưới!',
  },
];

export const VerticalTeaserShort: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const tSec = frame / fps;

  // Determine active action backdrop image with continuous Ken Burns zoom/pan
  let bgImage = 'action/action_28_3.jpg';
  if (tSec >= 6.0 && tSec < 10.0) bgImage = 'action/action_stripsack.jpg';
  else if (tSec >= 10.0 && tSec < 14.0) bgImage = 'action/action_edelman.jpg';
  else if (tSec >= 14.0 && tSec < 23.0) bgImage = 'action/action_overtime.jpg';
  else if (tSec >= 23.0) bgImage = 'action/action_kickoff.jpg';

  const kbScale = 1.08 + 0.08 * Math.sin(frame / 42);
  const kbX = 18 * Math.cos(frame / 35);

  const activeCaption = SHORT_CAPTIONS.find(
    (c) => tSec >= c.startSec && tSec < c.endSec
  ) ?? SHORT_CAPTIONS[SHORT_CAPTIONS.length - 1];
  const capLocalFrame = Math.max(0, frame - Math.round(activeCaption.startSec * fps));
  const capPop = spring({
    frame: capLocalFrame,
    fps,
    config: {damping: 15, stiffness: 160},
  });

  // Beat 1: 0..6s (frames 0..180)
  const renderBeat1 = () => {
    const slam = spring({
      frame,
      fps,
      config: {damping: 11, stiffness: 145, mass: 0.85},
    });
    const subSlam = spring({
      frame: Math.max(0, frame - 14),
      fps,
      config: {damping: 13, stiffness: 140},
    });
    const tilt = Math.sin(frame / 16) * 2.5;

    return (
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 54,
          top: 330,
          height: 990,
          perspective: 1100,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        {/* Safe-Cropped Stadium Action Monitor + Brady vs Ryan Split */}
        <div
          style={{
            width: '100%',
            height: 430,
            borderRadius: 28,
            overflow: 'hidden',
            position: 'relative',
            border: '3px solid rgba(245, 158, 11, 0.85)',
            boxShadow: '0 22px 50px rgba(0,0,0,0.75)',
          }}
        >
          <Img
            src={staticFile('action/action_28_3.jpg')}
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              transform: `scale(${1.05 + 0.06 * (frame / 180)})`,
              filter: 'contrast(1.18) brightness(0.68)',
            }}
          />
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background:
                'linear-gradient(90deg, rgba(0,34,68,0.72) 0%, rgba(5,14,11,0.35) 50%, rgba(167,25,48,0.72) 100%)',
            }}
          />

          {/* High-Contrast Brady & Ryan Portraits */}
          <div
            style={{
              position: 'absolute',
              inset: 0,
              padding: '0 34px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <div style={{textAlign: 'center'}}>
              <Img
                src={staticFile('headshots/tom_brady.png')}
                style={{
                  width: 215,
                  height: 215,
                  borderRadius: '50%',
                  objectFit: 'cover',
                  border: `5px solid ${PALETTE.patriotsRed}`,
                  boxShadow: '0 0 32px rgba(15, 76, 129, 0.95)',
                }}
              />
              <div
                style={{
                  marginTop: 12,
                  padding: '6px 16px',
                  borderRadius: 999,
                  backgroundColor: PALETTE.patriotsNavy,
                  border: '2px solid #93C5FD',
                  fontSize: 22,
                  fontWeight: 900,
                }}
              >
                BRADY #12 • NE 3
              </div>
            </div>

            <div
              style={{
                fontSize: 44,
                fontWeight: 900,
                color: PALETTE.goldBright,
                textShadow: '0 4px 18px rgba(0,0,0,0.9)',
              }}
            >
              VS
            </div>

            <div style={{textAlign: 'center'}}>
              <Img
                src={staticFile('headshots/matt_ryan.png')}
                style={{
                  width: 215,
                  height: 215,
                  borderRadius: '50%',
                  objectFit: 'cover',
                  border: `5px solid ${PALETTE.goldBright}`,
                  boxShadow: '0 0 32px rgba(225, 29, 72, 0.95)',
                }}
              />
              <div
                style={{
                  marginTop: 12,
                  padding: '6px 16px',
                  borderRadius: 999,
                  backgroundColor: PALETTE.falconsRed,
                  border: `2px solid ${PALETTE.goldBright}`,
                  fontSize: 22,
                  fontWeight: 900,
                }}
              >
                RYAN #2 • ATL 28
              </div>
            </div>
          </div>
        </div>

        {/* Explosive 3D Spring Slam: "28 - 3" & "99.8% TUYỆT VỌNG" */}
        <div
          style={{
            width: '100%',
            height: 525,
            borderRadius: 30,
            background:
              'radial-gradient(circle at 50% 35%, rgba(167, 25, 48, 0.52) 0%, rgba(7, 20, 16, 0.96) 75%)',
            border: `3px solid ${PALETTE.emerald}`,
            boxShadow: '0 24px 60px rgba(0,0,0,0.8)',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            transform: `scale(${interpolate(slam, [0, 1], [1.65, 1])}) rotateX(${
              (1 - slam) * 26
            }deg) rotateZ(${tilt * 0.4}deg)`,
          }}
        >
          <div
            style={{
              padding: '8px 24px',
              borderRadius: 999,
              backgroundColor: 'rgba(245, 158, 11, 0.2)',
              border: `2px solid ${PALETTE.goldBright}`,
              color: PALETTE.goldBright,
              fontSize: 23,
              fontWeight: 900,
              letterSpacing: 1.5,
            }}
          >
            HIỆP 3 • 8:31 CÒN LẠI
          </div>

          <div
            style={{
              fontSize: 196,
              fontWeight: 900,
              fontFamily: FONTS.display,
              lineHeight: 1.0,
              marginTop: 10,
              background: 'linear-gradient(180deg, #FFFFFF 0%, #FBBF24 65%, #F59E0B 100%)',
              WebkitBackgroundClip: 'text',
              WebkitTextFillColor: 'transparent',
              filter: 'drop-shadow(0 12px 24px rgba(0,0,0,0.85))',
            }}
          >
            28 - 3
          </div>

          <div
            style={{
              marginTop: 16,
              padding: '14px 36px',
              borderRadius: 20,
              background: `linear-gradient(90deg, ${PALETTE.falconsRed}, #BE123C)`,
              border: '2.5px solid #FDA4AF',
              transform: `scale(${subSlam})`,
              boxShadow: '0 0 36px rgba(225, 29, 72, 0.65)',
            }}
          >
            <span
              style={{
                fontSize: 54,
                fontWeight: 900,
                fontFamily: FONTS.display,
                color: '#FFFFFF',
                letterSpacing: 1,
              }}
            >
              99.8% TUYỆT VỌNG
            </span>
          </div>
        </div>
      </div>
    );
  };

  // Beat 2: 6..14s (frames 180..420) — All-22 Tactical Chalkboard (Hightower Strip-Sack & Edelman Miracle)
  const renderBeat2 = () => {
    const isEdelman = tSec >= 10.0;
    const localF = isEdelman ? frame - 300 : frame - 180;
    const prog = interpolate(localF, [0, 95], [0.05, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
    const cardIn = spring({
      frame: localF,
      fps,
      config: {damping: 16, stiffness: 130},
    });

    return (
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 54,
          top: 330,
          height: 990,
          display: 'flex',
          flexDirection: 'column',
          gap: 24,
          transform: `scale(${interpolate(cardIn, [0, 1], [0.94, 1])})`,
        }}
      >
        {/* Top Safe-Cropped Action Feed + Hero Callout */}
        <div
          style={{
            height: 365,
            borderRadius: 26,
            overflow: 'hidden',
            position: 'relative',
            border: `3px solid ${isEdelman ? PALETTE.teal : PALETTE.goldBright}`,
          }}
        >
          <Img
            src={staticFile(
              isEdelman ? 'action/action_edelman.jpg' : 'action/action_stripsack.jpg'
            )}
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
              transform: `scale(${1.04 + 0.08 * prog})`,
              filter: 'contrast(1.15) brightness(0.78)',
            }}
          />
          <div
            style={{
              position: 'absolute',
              left: 22,
              bottom: 20,
              right: 22,
              padding: '12px 18px',
              borderRadius: 18,
              backgroundColor: 'rgba(5, 14, 11, 0.88)',
              border: '1.5px solid rgba(20, 184, 166, 0.65)',
              display: 'flex',
              alignItems: 'center',
              gap: 16,
            }}
          >
            <Img
              src={staticFile(
                isEdelman
                  ? 'headshots/julian_edelman.png'
                  : 'headshots/donta_hightower.png'
              )}
              style={{
                width: 72,
                height: 72,
                borderRadius: '50%',
                objectFit: 'cover',
                border: `3px solid ${PALETTE.goldBright}`,
              }}
            />
            <div>
              <div style={{fontSize: 18, fontWeight: 900, color: PALETTE.goldBright}}>
                {isEdelman
                  ? 'HIỆP 4 • 2:28 • CÚ BẮT BÓNG THẦN KỲ'
                  : 'HIỆP 4 • 8:31 • ĐỘT KÍCH B-GAP'}
              </div>
              <div style={{fontSize: 28, fontWeight: 900, color: '#FFFFFF'}}>
                {isEdelman
                  ? 'EDELMAN #11 MIRACLE CATCH'
                  : 'HIGHTOWER #54 STRIP-SACK'}
              </div>
            </div>
          </div>
        </div>

        {/* Animated SVG All-22 Tactical Chalkboard */}
        <div
          style={{
            flex: 1,
            borderRadius: 28,
            backgroundColor: '#071E16',
            border: `3px solid ${PALETTE.emerald}`,
            boxShadow: 'inset 0 0 60px rgba(0,0,0,0.75), 0 20px 45px rgba(0,0,0,0.75)',
            position: 'relative',
            overflow: 'hidden',
          }}
        >
          <svg width={972} height={600}>
            <defs>
              <filter id="shortVecGlow" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="6" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Yardlines & Hashmarks */}
            {[100, 220, 340, 460, 580, 700, 820].map((x) => (
              <line
                key={x}
                x1={x}
                y1={30}
                x2={x}
                y2={570}
                stroke="rgba(255,255,255,0.14)"
                strokeWidth={2}
              />
            ))}
            {/* Line of Scrimmage */}
            <line
              x1={380}
              y1={30}
              x2={380}
              y2={570}
              stroke="#38BDF8"
              strokeWidth={4}
              strokeDasharray="12 8"
            />

            {!isEdelman ? (
              /* Play 1: Dont'a Hightower #54 B-Gap Strip-Sack */
              <g>
                {/* Blitz Bezier Vector from LB #54 -> QB #2 */}
                <path
                  d="M 465 165 C 405 185, 330 235, 225 295"
                  fill="none"
                  stroke={PALETTE.goldBright}
                  strokeWidth={8}
                  strokeDasharray={420}
                  strokeDashoffset={420 * (1 - prog)}
                  strokeLinecap="round"
                  filter="url(#shortVecGlow)"
                />
                {/* Missed Block Vector RB #24 */}
                <path
                  d="M 195 235 L 275 215"
                  fill="none"
                  stroke="#FDA4AF"
                  strokeWidth={5}
                  strokeDasharray="8 6"
                />

                {/* Falcons OL & QB #2 */}
                {[
                  {x: 350, y: 215, lbl: 'LT'},
                  {x: 350, y: 265, lbl: 'LG'},
                  {x: 350, y: 315, lbl: 'C'},
                  {x: 350, y: 365, lbl: 'RG'},
                  {x: 255, y: 220, lbl: '24'},
                ].map((p) => (
                  <g key={p.lbl}>
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={24}
                      fill={PALETTE.falconsRed}
                      stroke="#FFFFFF"
                      strokeWidth={3}
                    />
                    <text
                      x={p.x}
                      y={p.y + 7}
                      textAnchor="middle"
                      fill="#FFFFFF"
                      fontSize={18}
                      fontWeight={900}
                    >
                      {p.lbl}
                    </text>
                  </g>
                ))}

                {/* Matt Ryan #2 Pocket Target */}
                <circle
                  cx={215}
                  cy={305}
                  r={38 + 8 * Math.sin(frame / 4)}
                  fill="none"
                  stroke={PALETTE.falconsBrightRed}
                  strokeWidth={4}
                />
                <circle
                  cx={215}
                  cy={305}
                  r={28}
                  fill={PALETTE.falconsRed}
                  stroke={PALETTE.goldBright}
                  strokeWidth={4}
                />
                <text
                  x={215}
                  y={313}
                  textAnchor="middle"
                  fill="#FFFFFF"
                  fontSize={22}
                  fontWeight={900}
                >
                  #2
                </text>

                {/* Moving Hightower #54 Ring */}
                {(() => {
                  const hx = interpolate(prog, [0, 1], [465, 248]);
                  const hy = interpolate(prog, [0, 1], [165, 292]);
                  return (
                    <g>
                      <circle
                        cx={hx}
                        cy={hy}
                        r={42}
                        fill="rgba(16, 185, 129, 0.25)"
                        stroke={PALETTE.emerald}
                        strokeWidth={3}
                      />
                      <circle
                        cx={hx}
                        cy={hy}
                        r={29}
                        fill={PALETTE.patriotsNavy}
                        stroke={PALETTE.goldBright}
                        strokeWidth={4}
                      />
                      <text
                        x={hx}
                        y={hy + 8}
                        textAnchor="middle"
                        fill="#FFFFFF"
                        fontSize={20}
                        fontWeight={900}
                      >
                        #54
                      </text>
                    </g>
                  );
                })()}

                {/* Impact Badge */}
                <rect
                  x={495}
                  y={425}
                  width={435}
                  height={118}
                  rx={18}
                  fill="rgba(5, 14, 11, 0.92)"
                  stroke={PALETTE.goldBright}
                  strokeWidth={3}
                />
                <text
                  x={522}
                  y={470}
                  fill={PALETTE.goldBright}
                  fontSize={22}
                  fontWeight={900}
                >
                  FUMBLE RECOVERY TẠI ATL 25!
                </text>
                <text x={522} y={512} fill="#E2E8F0" fontSize={20} fontWeight={700}>
                  Xác suất thắng NE tăng vọt +24%
                </text>
              </g>
            ) : (
              /* Play 2: Julian Edelman #11 Miracle Catch in Triple Coverage */
              <g>
                {/* Brady #12 Pass Trajectory Bezier */}
                <path
                  d="M 195 310 C 370 190, 560 215, 735 295"
                  fill="none"
                  stroke={PALETTE.teal}
                  strokeWidth={8}
                  strokeDasharray={620}
                  strokeDashoffset={620 * (1 - prog)}
                  strokeLinecap="round"
                  filter="url(#shortVecGlow)"
                />

                {/* QB #12 */}
                <circle
                  cx={195}
                  cy={310}
                  r={28}
                  fill={PALETTE.patriotsNavy}
                  stroke={PALETTE.patriotsRed}
                  strokeWidth={4}
                />
                <text
                  x={195}
                  y={318}
                  textAnchor="middle"
                  fill="#FFFFFF"
                  fontSize={20}
                  fontWeight={900}
                >
                  #12
                </text>

                {/* 3 Falcons DBs (#23 Alford, #37 Allen, #22 Neal) */}
                {[
                  {x: 705, y: 238, lbl: '23'},
                  {x: 775, y: 268, lbl: '37'},
                  {x: 760, y: 355, lbl: '22'},
                ].map((db) => (
                  <g key={db.lbl}>
                    <circle
                      cx={db.x}
                      cy={db.y}
                      r={24}
                      fill={PALETTE.falconsRed}
                      stroke="#FDA4AF"
                      strokeWidth={3}
                    />
                    <text
                      x={db.x}
                      y={db.y + 7}
                      textAnchor="middle"
                      fill="#FFFFFF"
                      fontSize={18}
                      fontWeight={900}
                    >
                      {db.lbl}
                    </text>
                  </g>
                ))}

                {/* Edelman #11 Converging */}
                {(() => {
                  const ex = interpolate(prog, [0, 1], [410, 730]);
                  const ey = interpolate(prog, [0, 1], [410, 298]);
                  return (
                    <g>
                      <circle
                        cx={ex}
                        cy={ey}
                        r={46 + 6 * Math.sin(frame / 4)}
                        fill="rgba(251, 191, 36, 0.22)"
                        stroke={PALETTE.goldBright}
                        strokeWidth={3}
                      />
                      <circle
                        cx={ex}
                        cy={ey}
                        r={29}
                        fill={PALETTE.patriotsNavy}
                        stroke={PALETTE.emerald}
                        strokeWidth={4}
                      />
                      <text
                        x={ex}
                        y={ey + 8}
                        textAnchor="middle"
                        fill="#FFFFFF"
                        fontSize={20}
                        fontWeight={900}
                      >
                        #11
                      </text>
                    </g>
                  );
                })()}

                <rect
                  x={72}
                  y={435}
                  width={540}
                  height={118}
                  rx={18}
                  fill="rgba(5, 14, 11, 0.92)"
                  stroke={PALETTE.emerald}
                  strokeWidth={3}
                />
                <text x={100} y={480} fill="#6EE7B7" fontSize={22} fontWeight={900}>
                  +23 YARDS • GIỮ TRỌN ĐÀ TẤN CÔNG!
                </text>
                <text x={100} y={520} fill="#E2E8F0" fontSize={20} fontWeight={700}>
                  Chấm dứt hy vọng cản phá của 3 DB Falcons
                </text>
              </g>
            )}
          </svg>
        </div>
      </div>
    );
  };

  // Beat 3: 14..23s (frames 420..690) — 99.8% -> 0% Cliff Dive + Rolling 93 PHA BÓNG Counter
  const renderBeat3 = () => {
    const localF = frame - 420;
    const diveProg = interpolate(localF, [6, 175], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });

    const atlWpLive = 99.8 * Math.pow(1 - diveProg, 1.85);
    const snapCount = Math.round(interpolate(diveProg, [0, 1], [38, 93]));

    // Build cliff-dive SVG curve
    const pts: string[] = [];
    const steps = Math.max(2, Math.round(diveProg * 44));
    let lastX = 70;
    let lastY = 85;
    for (let i = 0; i <= steps; i++) {
      const u = (i / 44);
      const x = 70 + u * 820;
      const wp = 99.8 * Math.pow(1 - u, 1.85);
      const y = 85 + ((99.8 - wp) / 99.8) * 340;
      pts.push(`${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`);
      lastX = x;
      lastY = y;
    }

    return (
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 54,
          top: 330,
          height: 990,
          display: 'flex',
          flexDirection: 'column',
          gap: 24,
        }}
      >
        {/* Cliff-Dive Win Probability Panel */}
        <div
          style={{
            height: 545,
            borderRadius: 28,
            padding: '24px 28px',
            backgroundColor: 'rgba(6, 20, 16, 0.94)',
            border: `3px solid ${PALETTE.goldBright}`,
            boxShadow: '0 22px 50px rgba(0,0,0,0.8)',
            position: 'relative',
          }}
        >
          <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
            <div>
              <div style={{fontSize: 19, fontWeight: 900, color: PALETTE.goldBright}}>
                XÁC SUẤT VÔ ĐỊCH CỦA FALCONS SỤP ĐỔ
              </div>
              <div style={{fontSize: 32, fontWeight: 900, color: '#FFFFFF', marginTop: 4}}>
                99.8% RƠI THẲNG ĐỨNG VỀ 0.0%
              </div>
            </div>
            <div
              style={{
                padding: '10px 20px',
                borderRadius: 16,
                backgroundColor: 'rgba(225, 29, 72, 0.22)',
                border: '2px solid #FDA4AF',
                fontSize: 34,
                fontWeight: 900,
                fontFamily: FONTS.mono,
                color: '#FDA4AF',
              }}
            >
              {atlWpLive.toFixed(1)}%
            </div>
          </div>

          <svg width={916} height={430} style={{marginTop: 10}}>
            {[85, 198, 312, 425].map((gy, idx) => (
              <line
                key={idx}
                x1={70}
                y1={gy}
                x2={890}
                y2={gy}
                stroke="rgba(255,255,255,0.14)"
                strokeDasharray="6 6"
              />
            ))}
            <text x={10} y={92} fill="#FDA4AF" fontSize={18} fontWeight={800}>
              99.8%
            </text>
            <text x={10} y={258} fill="#FBBF24" fontSize={18} fontWeight={800}>
              50.0%
            </text>
            <text x={16} y={430} fill="#6EE7B7" fontSize={18} fontWeight={800}>
              0.0%
            </text>

            <path
              d={pts.join(' ')}
              fill="none"
              stroke={PALETTE.goldBright}
              strokeWidth={9}
              strokeLinecap="round"
            />
            <circle cx={lastX} cy={lastY} r={16} fill={PALETTE.emerald} stroke="#FFFFFF" strokeWidth={4} />
          </svg>
        </div>

        {/* Rolling 93 PHA BÓNG Counter Card */}
        <div
          style={{
            flex: 1,
            borderRadius: 28,
            padding: '26px 34px',
            background:
              'linear-gradient(135deg, rgba(0, 34, 68, 0.92) 0%, rgba(12, 33, 27, 0.96) 100%)',
            border: `3px solid ${PALETTE.emerald}`,
            boxShadow: '0 22px 50px rgba(0,0,0,0.8)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <div
              style={{
                fontSize: 22,
                fontWeight: 900,
                color: '#6EE7B7',
                letterSpacing: 1.2,
              }}
            >
              KỶ LỤC CÀY ẢI LỊCH SỬ SUPER BOWL
            </div>
            <div
              style={{
                fontSize: 112,
                fontWeight: 900,
                fontFamily: FONTS.display,
                color: PALETTE.goldBright,
                lineHeight: 1.05,
                marginTop: 6,
              }}
            >
              {snapCount} PHA BÓNG
            </div>
            <div style={{fontSize: 25, fontWeight: 800, color: '#F1F5F9', marginTop: 8}}>
              40 PHÚT 31 GIÂY KIỂM SOÁT • HIỆP PHỤ LỊCH SỬ
            </div>
          </div>

          <Img
            src={staticFile('headshots/james_white.png')}
            style={{
              width: 185,
              height: 185,
              borderRadius: '50%',
              objectFit: 'cover',
              border: `5px solid ${PALETTE.goldBright}`,
              boxShadow: '0 0 32px rgba(251, 191, 36, 0.65)',
            }}
          />
        </div>
      </div>
    );
  };

  // Beat 4: 23..29s (frames 690..870) — Full-Episode CTA End-Card
  const renderBeat4 = () => {
    const localF = frame - 690;
    const ctaSpring = spring({
      frame: localF,
      fps,
      config: {damping: 14, stiffness: 130},
    });
    const bounceY = Math.sin(frame / 5.5) * 10;

    return (
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 54,
          top: 325,
          height: 1000,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'space-between',
          transform: `scale(${interpolate(ctaSpring, [0, 1], [0.88, 1])})`,
        }}
      >
        {/* 16:9 Master Documentary Thumbnail Preview */}
        <div
          style={{
            width: '100%',
            height: 540,
            borderRadius: 28,
            overflow: 'hidden',
            border: `4px solid ${PALETTE.goldBright}`,
            boxShadow: '0 24px 60px rgba(0,0,0,0.85), 0 0 40px rgba(245, 158, 11, 0.4)',
            position: 'relative',
          }}
        >
          <Img
            src={staticFile('editorial/thumbnail_16x9.jpg')}
            style={{width: '100%', height: '100%', objectFit: 'cover'}}
          />
          <div
            style={{
              position: 'absolute',
              right: 20,
              bottom: 18,
              padding: '8px 18px',
              borderRadius: 12,
              backgroundColor: 'rgba(0,0,0,0.88)',
              border: '1.5px solid #FFFFFF',
              fontSize: 24,
              fontWeight: 900,
              fontFamily: FONTS.mono,
            }}
          >
            1:00:00 • FULL HD 1080P
          </div>
        </div>

        {/* CTAHeadline Box */}
        <div
          style={{
            width: '100%',
            borderRadius: 28,
            padding: '28px 32px',
            backgroundColor: 'rgba(6, 22, 17, 0.96)',
            border: `3px solid ${PALETTE.emerald}`,
            boxShadow: '0 20px 50px rgba(0,0,0,0.8)',
            textAlign: 'center',
          }}
        >
          <div
            style={{
              fontSize: 38,
              fontWeight: 900,
              fontFamily: FONTS.display,
              color: '#FFFFFF',
              lineHeight: 1.2,
            }}
          >
            XEM TRỌN BỘ 60 PHÚT • PHÂN TÍCH ALL-22
          </div>
          <div
            style={{
              fontSize: 24,
              fontWeight: 700,
              color: '#A7F3D0',
              marginTop: 14,
            }}
          >
            13 Chương Không Spoiler • Đồ Họa 3D & Telestrator • Chuẩn -16 LUFS
          </div>

          <div
            style={{
              marginTop: 24,
              padding: '18px 28px',
              borderRadius: 999,
              background: `linear-gradient(90deg, ${PALETTE.goldBright}, ${PALETTE.gold})`,
              color: '#050E0B',
              fontSize: 30,
              fontWeight: 900,
              transform: `translateY(${bounceY}px)`,
              boxShadow: '0 10px 30px rgba(245, 158, 11, 0.6)',
            }}
          >
            BẤM VÀO VIDEO ĐẦY ĐỦ BÊN DƯỚI ▼
          </div>
        </div>
      </div>
    );
  };

  return (
    <AbsoluteFill
      style={{
        backgroundColor: PALETTE.bgObsidian,
        fontFamily: FONTS.body,
        color: '#FFFFFF',
        overflow: 'hidden',
      }}
    >
      {/* Ambient Blurred Safe-Cropped Stadium Action Backdrop */}
      <Img
        src={staticFile(bgImage)}
        style={{
          position: 'absolute',
          width: '100%',
          height: '100%',
          objectFit: 'cover',
          transform: `scale(${kbScale}) translateX(${kbX}px)`,
          filter: 'blur(18px) brightness(0.32) saturate(1.3)',
        }}
      />

      {/* Top Broadcast Header (Safe below YouTube Shorts Top Bar) */}
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 54,
          top: 96,
          height: 204,
          borderRadius: 26,
          padding: '20px 28px',
          backgroundColor: 'rgba(6, 20, 16, 0.92)',
          border: `2.5px solid ${PALETTE.emerald}`,
          boxShadow: '0 14px 36px rgba(0,0,0,0.7)',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
        }}
      >
        <div style={{display: 'flex', alignItems: 'center', gap: 14}}>
          <span
            style={{
              padding: '5px 16px',
              borderRadius: 999,
              backgroundColor: PALETTE.emerald,
              color: '#04120E',
              fontSize: 19,
              fontWeight: 900,
              letterSpacing: 1,
            }}
          >
            NFL AI BROADCAST • 9:16 SHORT
          </span>
          <span style={{fontSize: 19, fontWeight: 800, color: PALETTE.goldBright}}>
            SUPER BOWL LI • HOUSTON
          </span>
        </div>
        <div
          style={{
            fontSize: 42,
            fontWeight: 900,
            fontFamily: FONTS.display,
            marginTop: 10,
            color: '#FFFFFF',
            letterSpacing: 0.5,
          }}
        >
          GIẢI PHẪU CUỘC LỘI NGƯỢC DÒNG 28 - 3
        </div>
      </div>

      {/* Active Beat Stage */}
      {tSec < 6.0
        ? renderBeat1()
        : tSec < 14.0
        ? renderBeat2()
        : tSec < 23.0
        ? renderBeat3()
        : renderBeat4()}

      {/* Kinetic Synchronized Vietnamese UTF-8 Caption Pill (y = 1355..1595) */}
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 110,
          top: 1358,
          minHeight: 224,
          borderRadius: 26,
          padding: '20px 28px',
          backgroundColor: 'rgba(5, 14, 11, 0.93)',
          border: `3px solid ${PALETTE.teal}`,
          boxShadow: '0 18px 40px rgba(0,0,0,0.85)',
          transform: `scale(${interpolate(capPop, [0, 1], [0.92, 1])})`,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
        }}
      >
        <div
          style={{
            alignSelf: 'flex-start',
            padding: '5px 16px',
            borderRadius: 10,
            backgroundColor: PALETTE.goldBright,
            color: '#050E0B',
            fontSize: 19,
            fontWeight: 900,
            marginBottom: 12,
          }}
        >
          {activeCaption.badge}
        </div>
        <div
          style={{
            fontSize: 31,
            fontWeight: 900,
            color: '#FFFFFF',
            lineHeight: 1.28,
            textShadow: '0 3px 8px rgba(0,0,0,0.95)',
          }}
        >
          {activeCaption.line1}
        </div>
        <div
          style={{
            fontSize: 31,
            fontWeight: 900,
            color: '#6EE7B7',
            lineHeight: 1.28,
            marginTop: 4,
            textShadow: '0 3px 8px rgba(0,0,0,0.95)',
          }}
        >
          {activeCaption.line2}
        </div>
      </div>

      {/* Bottom Funnel Bar (Safe above YouTube Shorts Bottom UI) */}
      <div
        style={{
          position: 'absolute',
          left: 54,
          right: 110,
          top: 1618,
          height: 118,
          borderRadius: 22,
          padding: '0 26px',
          backgroundColor: 'rgba(10, 28, 23, 0.94)',
          border: `2.5px solid ${PALETTE.goldBright}`,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
        }}
      >
        <div style={{fontSize: 25, fontWeight: 900, color: PALETTE.goldBright}}>
          ▶ XEM TRỌN BỘ 60 PHÚT • PHÂN TÍCH ALL-22 (1080P30)
        </div>
        <div style={{fontSize: 20, fontWeight: 700, color: '#D1FAE5', marginTop: 4}}>
          13 Chương Chiến Thuật • Thuyết Minh Tiếng Việt Chuẩn EBU R128
        </div>
      </div>
    </AbsoluteFill>
  );
};
