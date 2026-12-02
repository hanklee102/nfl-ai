import React from 'react';
import {Composition} from 'remotion';
import {HeadToHeadPlate} from './components/HeadToHeadPlate';
import {WinProbMiraclePlate} from './components/WinProbMiraclePlate';
import {HistoricalAutopsyPlate} from './components/HistoricalAutopsyPlate';
import {PlayerSpotlightPlate} from './components/PlayerSpotlightPlate';
import {VerticalTeaserShort} from './components/VerticalTeaserShort';
import {DocumentaryDraftTimeline} from './components/DocumentaryDraftTimeline';
import {FootHaloDraftPreview} from './components/FootHaloDraftPreview';

export const RemotionRoot: React.FC = () => {
  return (
    <>
      {/* 1. Anti-Spoiler Pre-Game Head-to-Head (2016 Regular Season Entry Stats Only) */}
      <Composition
        id="HeadToHeadPreGame"
        component={() => <HeadToHeadPlate tier="pre_game" />}
        durationInFrames={240}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 2. Anti-Spoiler Mid-Game Live Momentum & Deficit Pressure */}
      <Composition
        id="HeadToHeadInGame"
        component={() => <HeadToHeadPlate tier="in_game" />}
        durationInFrames={240}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 3. Post-Game Championship Autopsy (34-28 OT, 466 YDS, 93 Snaps) */}
      <Composition
        id="HeadToHeadPostGame"
        component={() => <HeadToHeadPlate tier="post_game" />}
        durationInFrames={240}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 4. Animated Win Probability Miracle Curve (99.8% -> OT Walk-Off) */}
      <Composition
        id="WinProbMiracle998"
        component={WinProbMiraclePlate}
        durationInFrames={240}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 5. Post-Game Historical Autopsy (93 Snaps vs 46, 40:31 TOP, 37 First Downs) */}
      <Composition
        id="HistoricalAutopsy93Snaps"
        component={HistoricalAutopsyPlate}
        durationInFrames={240}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 6. Dynamic 3D Broadcast Glassmorphic Stage Backdrop for Player Dossiers */}
      <Composition
        id="PlayerSpotlightLoop"
        component={PlayerSpotlightPlate}
        durationInFrames={240}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 7. 9:16 Vertical YouTube Short Teaser (1080x1920 @ 30fps, 29.0s = 870 frames) */}
      <Composition
        id="VerticalTeaserShort"
        component={VerticalTeaserShort}
        durationInFrames={870}
        fps={30}
        width={1080}
        height={1920}
      />

      {/* 8. CapCut-Clean 60:00 (108,000 Frames) Draft Monitor (~74 Highlight Sequences — Instant Scrubbing Only) */}
      <Composition
        id="DocumentaryDraftTimeline"
        component={DocumentaryDraftTimeline}
        durationInFrames={108000}
        fps={30}
        width={1920}
        height={1080}
      />

      {/* 9. CapCut-Clean 12.0s (360 Frames) Pro-Edit Highlight Reel Monitor (1920x1080 @ 30fps) */}
      <Composition
        id="FootHaloDraftPreview"
        component={FootHaloDraftPreview}
        durationInFrames={360}
        fps={30}
        width={1920}
        height={1080}
      />
    </>
  );
};
