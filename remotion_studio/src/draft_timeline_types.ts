export type TrackId = 'V3' | 'V2' | 'V1' | 'TXT' | 'A1' | 'A2' | 'A3' | 'FIX';

export type TelemetryTier = 'pre_game' | 'in_game' | 'post_game';

export interface PlayerFootPoint {
  playerName: string;
  jersey: string;
  team: 'NE' | 'ATL';
  isBallCarrier: boolean;
  cxNorm: number; // 0..1 inside 1536x844 viewport
  cyNorm: number; // 0..1 inside 1536x844 viewport
  rxPx: number;
  ryPx: number;
  turfEligible: boolean;
  underBootOcclusion: boolean;
  confidence: number;
}

export interface DraftTimelineClip {
  id: string;
  track: TrackId;
  subType: string;
  label: string;
  sequenceName: string;
  cueId: string;
  actIndex: number;
  chapterIndex: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  startFrame: number;
  durationInFrames: number;
  colorHex: string;
  badgeText: string;
  detailText: string;
  sourceFile?: string;
  sourceInSec?: number;
  actionScore?: number;
  telemetryTier?: TelemetryTier;
  scorebug?: string;
  gameClock?: string;
  winProbNe?: number;
  narrationVi?: string;
  speaker?: string;
  formation?: string;
  remotionPlateId?: string;
  footPlayers?: PlayerFootPoint[];
  fatalId?: string;
  severity?: 'CRITICAL' | 'HIGH' | 'MEDIUM';
  remediationSpec?: string;
}

export interface ChapterRulerBlock {
  chapterIndex: number;
  actIndex: number;
  titleEn: string;
  titleVi: string;
  startSec: number;
  endSec: number;
  startFrame: number;
  durationInFrames: number;
  scorebug: string;
  bgmMood: string;
  resolveColor: string;
  telemetryTier: TelemetryTier;
}

export interface FatalShowcaseItem {
  id: string;
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM';
  category: string;
  titleVi: string;
  timestampSec: number;
  cueId: string;
  chapterIndex: number;
  rootCause: string;
  symptomObserved: string;
  remediationSpec: string;
  beforeAsset: string;
  afterAsset: string;
  footPlayers: PlayerFootPoint[];
}

export interface DraftTimelineDataset {
  generatedAtIso: string;
  totalDurationSec: number;
  totalFrames30fps: number;
  awaitingUserApproval: boolean;
  zeroBlindRenderVerified: boolean;
  counts: {
    scenes: number;
    chapters: number;
    acts: number;
    v3FootHaloReplays: number;
    v3VoronoiChalkboards: number;
    v2RemotionPlates: number;
    v1SmartCutWindows: number;
    txtSubtitles: number;
    a1VoiceoverCues: number;
    a2BgmSegments: number;
    a3SfxTriggers: number;
    fixPatches: number;
  };
  chapters: ChapterRulerBlock[];
  tracks: Record<TrackId, DraftTimelineClip[]>;
  showcaseItems: FatalShowcaseItem[];
}
