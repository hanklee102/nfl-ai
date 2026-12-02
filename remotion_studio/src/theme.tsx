import React from 'react';
import {AbsoluteFill, useCurrentFrame} from 'remotion';

export const PALETTE = {
  bgObsidian: '#050E0B',
  bgEmeraldDark: '#0C211B',
  bgSlate: '#091814',
  emerald: '#10B981',
  teal: '#14B8A6',
  gold: '#F59E0B',
  goldBright: '#FBBF24',
  patriotsNavy: '#002244',
  patriotsBlueGlow: '#0F4C81',
  patriotsRed: '#C60C30',
  falconsRed: '#A71930',
  falconsBrightRed: '#E11D48',
  falconsBlack: '#141414',
  textWhite: '#F8FAFC',
  textMuted: '#94A3B8',
  textSilver: '#CBD5E1',
} as const;

export const FONTS = {
  display: "'Segoe UI', 'Arial Black', 'Tahoma', sans-serif",
  body: "'Segoe UI', 'Tahoma', 'Arial', sans-serif",
  mono: "'Consolas', 'Segoe UI', monospace",
} as const;

/**
 * Authoritative 1920x1080 Y-Band Safe Zone Wrapper:
 * Strictly locks all foreground cards, titles, charts, and 3D elements inside
 * x = 120..1800, y = 104..850 (well within x = 120..1800, y = 100..855).
 * Leaves y = 0..100 (Top Banner) and y = 855..1080 (VN Subtitles + Scorebug)
 * clean dark stadium obsidian (#050E0B).
 */
export const BroadcastSafeStage16x9: React.FC<{
  children: React.ReactNode;
  accentLeft?: string;
  accentRight?: string;
  showSubtleFrame?: boolean;
}> = ({
  children,
  accentLeft = PALETTE.patriotsBlueGlow,
  accentRight = PALETTE.falconsRed,
  showSubtleFrame = true,
}) => {
  const frame = useCurrentFrame();
  const pulse = 0.5 + 0.5 * Math.sin(frame / 18);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: PALETTE.bgObsidian,
        fontFamily: FONTS.body,
        color: PALETTE.textWhite,
      }}
    >
      {/* Clean ambient background strictly confined inside safe Y-band */}
      <div
        style={{
          position: 'absolute',
          left: 120,
          top: 104,
          width: 1680,
          height: 746,
          borderRadius: 24,
          overflow: 'hidden',
          background: `radial-gradient(circle at 20% 35%, ${accentLeft}38 0%, transparent 55%), radial-gradient(circle at 80% 35%, ${accentRight}38 0%, transparent 55%), linear-gradient(180deg, #091B16 0%, #050E0B 100%)`,
          border: showSubtleFrame
            ? `1.5px solid rgba(20, 184, 166, ${0.24 + 0.12 * pulse})`
            : 'none',
          boxShadow: 'inset 0 0 80px rgba(5, 14, 11, 0.85)',
          boxSizing: 'border-box',
        }}
      >
        {/* Subtle broadcast gridlines inside safe box */}
        <div
          style={{
            position: 'absolute',
            inset: 0,
            backgroundImage:
              'linear-gradient(to right, rgba(20, 184, 166, 0.055) 1px, transparent 1px), linear-gradient(to bottom, rgba(20, 184, 166, 0.055) 1px, transparent 1px)',
            backgroundSize: '60px 60px',
            transform: `translateX(${(frame * 0.45) % 60}px)`,
            pointerEvents: 'none',
          }}
        />
        {children}
      </div>
    </AbsoluteFill>
  );
};
