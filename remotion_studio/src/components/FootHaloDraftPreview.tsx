import React from 'react';
import {
  AbsoluteFill,
  Img,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';
import {PlayerFootPoint} from '../draft_timeline_types';
import {FONTS, PALETTE} from '../theme';
import {
  BackdropAssetKey,
  CapCutFootRingOverlay,
  CleanVoronoiPitchOverlay,
} from './DocumentaryDraftTimeline';

interface HighlightMomentSpec {
  seqName: string;
  chapterStr: string;
  timecodeStr: string;
  backdrop: BackdropAssetKey;
  mode: 'foot_halo' | 'voronoi';
  proCallout: string;
  subtitleVi: string;
  neScore: number;
  atlScore: number;
  clockStr: string;
  wpBadge: string;
  wpHighlightGreen: boolean;
  formation?: string;
  players: PlayerFootPoint[];
}

const SHOWCASE_MOMENTS: HighlightMomentSpec[] = [
  {
    seqName: '🎯 #54 Hightower Strip-Sack • RIFE 0.55x',
    chapterStr: 'Ch09',
    timecodeStr: '38:20',
    backdrop: 'action/action_edelman.jpg',
    mode: 'foot_halo',
    proCallout: '🎯 Foot-Halo + SAM2 Occlusion • 🐢 RIFE 0.55x • ✂️ J-Cut',
    subtitleVi:
      'Cánh tay phải của Hightower giáng thẳng vào quả bóng ngay khi Matt Ryan chuẩn bị vung tay ném.',
    neScore: 12,
    atlScore: 28,
    clockStr: 'Q4 8:20',
    wpBadge: 'ATL WP 82.0%',
    wpHighlightGreen: false,
    players: [
      {
        playerName: 'D. HIGHTOWER',
        jersey: '54',
        team: 'NE',
        isBallCarrier: true,
        cxNorm: 0.65,
        cyNorm: 0.49,
        rxPx: 50,
        ryPx: 17,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.96,
      },
      {
        playerName: 'M. RYAN',
        jersey: '2',
        team: 'ATL',
        isBallCarrier: false,
        cxNorm: 0.52,
        cyNorm: 0.46,
        rxPx: 38,
        ryPx: 13,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.92,
      },
      {
        playerName: 'A. BRANCH',
        jersey: '97',
        team: 'NE',
        isBallCarrier: false,
        cxNorm: 0.73,
        cyNorm: 0.42,
        rxPx: 38,
        ryPx: 13,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.91,
      },
    ],
  },
  {
    seqName: '🎯 #11 Edelman Miracle Catch • RIFE 0.55x',
    chapterStr: 'Ch11',
    timecodeStr: '46:14',
    backdrop: 'action/action_edelman.jpg',
    mode: 'foot_halo',
    proCallout: '🎯 Foot-Halo + SAM2 Occlusion • 🐢 RIFE 0.55x • ✂️ L-Cut',
    subtitleVi:
      'Julian Edelman lao người kẹp chặt trái bóng chỉ cách thảm cỏ xanh đúng vài milimét không tưởng!',
    neScore: 20,
    atlScore: 28,
    clockStr: 'Q4 2:28',
    wpBadge: 'ATL WP 64.0%',
    wpHighlightGreen: false,
    players: [
      {
        playerName: 'J. EDELMAN',
        jersey: '11',
        team: 'NE',
        isBallCarrier: true,
        cxNorm: 0.65,
        cyNorm: 0.49,
        rxPx: 50,
        ryPx: 17,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.97,
      },
      {
        playerName: 'R. ALFORD',
        jersey: '23',
        team: 'ATL',
        isBallCarrier: false,
        cxNorm: 0.39,
        cyNorm: 0.74,
        rxPx: 38,
        ryPx: 13,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.94,
      },
    ],
  },
  {
    seqName: '📐 Ch02 • Q1 All-22 Voronoi Pitch Control',
    chapterStr: 'Ch02',
    timecodeStr: '03:20',
    backdrop: 'action/action_overtime.jpg',
    mode: 'voronoi',
    proCallout: '📐 All-22 Voronoi Pitch Control • 22 Routes • 🛡️ Anti-Spoiler',
    subtitleVi:
      'Thế trận giằng co nghẹt thở đầu hiệp một khi hai hàng thủ khóa chặt từng khoảng trống chiến thuật.',
    neScore: 0,
    atlScore: 0,
    clockStr: 'Q1 13:45',
    wpBadge: 'NE WP 50.0%',
    wpHighlightGreen: true,
    formation: 'singleback_stretch',
    players: [],
  },
  {
    seqName: '🎯 #28 James White OT Walk-Off • RIFE 0.55x',
    chapterStr: 'Ch12',
    timecodeStr: '53:27',
    backdrop: 'action/action_overtime.jpg',
    mode: 'foot_halo',
    proCallout: '🎯 Foot-Halo + SAM2 Occlusion • 🐢 RIFE 0.55x • 🏆 OT Climax',
    subtitleVi:
      'James White nhận cú tung bóng bên cánh phải, càn lướt qua vạch vôi ghi điểm ấn định cuộc lội ngược dòng vĩ đại!',
    neScore: 34,
    atlScore: 28,
    clockStr: 'OT 11:02',
    wpBadge: 'NE WP 100.0%',
    wpHighlightGreen: true,
    players: [
      {
        playerName: 'J. WHITE',
        jersey: '28',
        team: 'NE',
        isBallCarrier: true,
        cxNorm: 0.52,
        cyNorm: 0.52,
        rxPx: 50,
        ryPx: 17,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.98,
      },
      {
        playerName: 'D. JONES',
        jersey: '45',
        team: 'ATL',
        isBallCarrier: false,
        cxNorm: 0.43,
        cyNorm: 0.55,
        rxPx: 38,
        ryPx: 13,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.93,
      },
      {
        playerName: 'J. EDELMAN',
        jersey: '11',
        team: 'NE',
        isBallCarrier: false,
        cxNorm: 0.92,
        cyNorm: 0.39,
        rxPx: 38,
        ryPx: 13,
        turfEligible: true,
        underBootOcclusion: true,
        confidence: 0.91,
      },
    ],
  },
];

export const FootHaloDraftPreview: React.FC = () => {
  const frame = useCurrentFrame();
  const {width} = useVideoConfig();

  const segIdx = Math.min(3, Math.floor(frame / 90));
  const segFrame = frame % 90;
  const segProg = segFrame / 89;
  const spec = SHOWCASE_MOMENTS[segIdx];

  const enterT = interpolate(segFrame, [0, 8], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const exitT = interpolate(segFrame, [81, 89], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const pillVis = Math.min(enterT, exitT);
  const pillSlideX = (1 - pillVis) * 28;

  const imgScale = interpolate(segProg, [0, 1], [1.072, 1.104]);
  const imgOffsetX = -((1920 * imgScale - 1920) / 2);
  const imgOffsetY = -178;
  const stageScale = width / 1920;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: PALETTE.bgObsidian,
        fontFamily: FONTS.body,
        color: PALETTE.textWhite,
      }}
    >
      {/* Clean 4-Highlight Sequence Bars in Remotion Studio */}
      {SHOWCASE_MOMENTS.map((m, idx) => (
        <Sequence
          key={m.seqName}
          name={m.seqName}
          from={idx * 90}
          durationInFrames={90}
          layout="none"
        >
          <React.Fragment />
        </Sequence>
      ))}

      <div
        style={{
          width: 1920,
          height: 1080,
          position: 'relative',
          transformOrigin: '0 0',
          transform: stageScale !== 1 ? `scale(${stageScale})` : undefined,
        }}
      >
        {/* 1. Full-Bleed Unobstructed 16:9 Stadium Stage (y = 90..940) */}
        <div
          style={{
            position: 'absolute',
            left: 0,
            top: 90,
            width: 1920,
            height: 850,
            overflow: 'hidden',
            backgroundColor: '#040C09',
          }}
        >
          <Img
            src={staticFile(spec.backdrop)}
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
              filter:
                spec.mode === 'voronoi'
                  ? 'brightness(0.46) contrast(1.08)'
                  : 'brightness(0.92) contrast(1.06)',
            }}
          />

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

          {spec.mode === 'voronoi' ? (
            <CleanVoronoiPitchOverlay
              formationName={spec.formation || 'singleback_stretch'}
              progress={segProg}
              stageWidth={1920}
              stageHeight={850}
            />
          ) : (
            <CapCutFootRingOverlay
              backdrop={spec.backdrop}
              players={spec.players}
              imgScale={imgScale}
              imgOffsetX={imgOffsetX}
              imgOffsetY={imgOffsetY}
              progress={segProg}
              stageWidth={1920}
              stageHeight={850}
            />
          )}
        </div>

        {/* 2. Sleek Top-Left Draft Pill & Top-Right Pro-Edit Callout Pill (y = 26..66) */}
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
            }}
          >
            ✂️ DRAFT • {spec.chapterStr} • {spec.timecodeStr}
          </span>
        </div>

        <div
          style={{
            position: 'absolute',
            right: 36,
            top: 26,
            height: 40,
            borderRadius: 999,
            backgroundColor: 'rgba(9, 22, 18, 0.90)',
            border: `1.2px solid ${
              spec.mode === 'foot_halo'
                ? 'rgba(251, 191, 36, 0.65)'
                : 'rgba(20, 184, 166, 0.65)'
            }`,
            padding: '0 18px',
            display: 'flex',
            alignItems: 'center',
            opacity: pillVis,
            transform: `translateX(${pillSlideX.toFixed(1)}px)`,
            boxShadow: '0 6px 20px rgba(0, 0, 0, 0.5)',
          }}
        >
          <span style={{fontSize: 13.5, fontWeight: 700, color: '#F8FAFC'}}>
            {spec.proCallout}
          </span>
        </div>

        {/* 3. Clean Vietnamese Subtitle (y = 895..950) */}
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
            {spec.subtitleVi}
          </div>
        </div>

        {/* 4. Crisp Broadcast Scorebug (y = 975..1045, >= 15px buffer at y = 960..975) */}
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
          }}
        >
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
                {spec.neScore}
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
                {spec.atlScore}
              </span>
            </div>
          </div>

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
              {spec.clockStr}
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

          <div style={{paddingRight: 20, display: 'flex', alignItems: 'center'}}>
            <span
              style={{
                backgroundColor: 'rgba(16, 185, 129, 0.14)',
                border: '1px solid rgba(20, 184, 166, 0.5)',
                borderRadius: 8,
                padding: '5px 12px',
                fontSize: 13.5,
                fontWeight: 800,
                color: spec.wpHighlightGreen ? '#6EE7B7' : '#FDE68A',
                fontFamily: FONTS.mono,
              }}
            >
              {spec.wpBadge}
            </span>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
