import React from 'react';
import {useCurrentFrame} from 'remotion';
import {BroadcastSafeStage16x9, PALETTE} from '../theme';

/**
 * Dynamic 3D Broadcast Glassmorphic Stage Backdrop (1920x1080 @ 30fps, 240 frames)
 * Blended behind single-player dossier cards in Modality 3 (`player_spotlight_loop.mp4`).
 * Zero competing foreground text; rich 3D perspective gridiron floor, sweeping stadium
 * floodlight cones, radar rings, and subtle bokeh dust strictly inside y = 104..850.
 */
export const PlayerSpotlightPlate: React.FC = () => {
  const frame = useCurrentFrame();
  const phase = (frame / 240) * Math.PI * 2;
  const beamAngleLeft = -22 + 9 * Math.sin(phase);
  const beamAngleRight = 22 - 9 * Math.cos(phase);
  const gridScroll = (frame * 1.5) % 80;

  return (
    <BroadcastSafeStage16x9
      accentLeft={PALETTE.patriotsBlueGlow}
      accentRight={PALETTE.gold}
    >
      {/* Volumetric Left & Right Stadium Spotlight Cones */}
      <div
        style={{
          position: 'absolute',
          left: 160,
          top: -120,
          width: 420,
          height: 920,
          background:
            'linear-gradient(180deg, rgba(20, 184, 166, 0.26) 0%, rgba(16, 185, 129, 0.05) 65%, transparent 100%)',
          transform: `rotate(${beamAngleLeft}deg)`,
          transformOrigin: 'top center',
          filter: 'blur(18px)',
        }}
      />
      <div
        style={{
          position: 'absolute',
          right: 160,
          top: -120,
          width: 420,
          height: 920,
          background:
            'linear-gradient(180deg, rgba(245, 158, 11, 0.24) 0%, rgba(15, 76, 129, 0.06) 65%, transparent 100%)',
          transform: `rotate(${beamAngleRight}deg)`,
          transformOrigin: 'top center',
          filter: 'blur(18px)',
        }}
      />

      {/* Center Rotating Tactical Radar Rings */}
      <div
        style={{
          position: 'absolute',
          left: '50%',
          top: '48%',
          width: 540,
          height: 540,
          marginLeft: -270,
          marginTop: -270,
          borderRadius: '50%',
          border: '1.5px dashed rgba(20, 184, 166, 0.28)',
          transform: `rotate(${(frame * 1.5) % 360}deg)`,
        }}
      />
      <div
        style={{
          position: 'absolute',
          left: '50%',
          top: '48%',
          width: 390,
          height: 390,
          marginLeft: -195,
          marginTop: -195,
          borderRadius: '50%',
          border: '2px solid rgba(245, 158, 11, 0.22)',
          boxShadow: '0 0 60px rgba(16, 185, 129, 0.18)',
          transform: `rotate(${-(frame * 1.5) % 360}deg)`,
        }}
      />

      {/* 3D Perspective Gridiron Stage Floor */}
      <div
        style={{
          position: 'absolute',
          left: -120,
          right: -120,
          bottom: -140,
          height: 420,
          perspective: 750,
          pointerEvents: 'none',
        }}
      >
        <div
          style={{
            width: '100%',
            height: '100%',
            transform: 'rotateX(66deg)',
            transformOrigin: 'center top',
            backgroundImage:
              'linear-gradient(to right, rgba(16, 185, 129, 0.22) 1.5px, transparent 1.5px), linear-gradient(to bottom, rgba(245, 158, 11, 0.18) 1.5px, transparent 1.5px)',
            backgroundSize: '80px 80px',
            backgroundPosition: `0px ${gridScroll}px`,
            maskImage: 'linear-gradient(180deg, transparent 0%, black 35%, black 100%)',
            WebkitMaskImage:
              'linear-gradient(180deg, transparent 0%, black 35%, black 100%)',
          }}
        />
      </div>

      {/* Subtle Floating Stadium Bokeh Particles (Seamless 240-frame loop) */}
      {Array.from({length: 24}).map((_, idx) => {
        const loopT = ((frame + idx * 10) % 240) / 240;
        const angle = loopT * Math.PI * 2;
        const baseX = 90 + ((idx * 137) % 1500);
        const baseY = 80 + ((idx * 89) % 580);
        const x = baseX + Math.sin(angle + idx) * 28;
        const y = baseY + Math.cos(angle + idx * 0.7) * 22;
        const size = 4 + (idx % 4) * 2;

        return (
          <div
            key={idx}
            style={{
              position: 'absolute',
              left: x,
              top: y,
              width: size,
              height: size,
              borderRadius: '50%',
              backgroundColor: idx % 3 === 0 ? PALETTE.goldBright : PALETTE.teal,
              opacity: 0.25 + 0.25 * Math.sin(angle * 2),
              boxShadow: `0 0 10px ${idx % 3 === 0 ? PALETTE.gold : PALETTE.emerald}`,
            }}
          />
        );
      })}

      {/* Sleek Outer Glassmorphic Broadcast Corner Brackets */}
      {[
        {left: 22, top: 22, borderTop: '3px solid #14B8A6', borderLeft: '3px solid #14B8A6'},
        {right: 22, top: 22, borderTop: '3px solid #F59E0B', borderRight: '3px solid #F59E0B'},
        {left: 22, bottom: 22, borderBottom: '3px solid #F59E0B', borderLeft: '3px solid #F59E0B'},
        {right: 22, bottom: 22, borderBottom: '3px solid #14B8A6', borderRight: '3px solid #14B8A6'},
      ].map((st, i) => (
        <div
          key={i}
          style={{
            position: 'absolute',
            width: 44,
            height: 44,
            ...st,
            opacity: 0.75,
          }}
        />
      ))}
    </BroadcastSafeStage16x9>
  );
};
