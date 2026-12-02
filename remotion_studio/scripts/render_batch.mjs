import path from 'node:path';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';
import {bundle} from '@remotion/bundler';
import {openBrowser, selectComposition, renderMedia} from '@remotion/renderer';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const STUDIO_ROOT = path.resolve(__dirname, '..');
const PROJECT_ROOT = path.resolve(STUDIO_ROOT, '..');

const CHROME_EXEC = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const TMP_ROOT = path.join(PROJECT_ROOT, 'cache', 'remotion_tmp');
const PLATES_DIR = path.join(PROJECT_ROOT, 'cache', 'remotion_plates');
const BUNDLE_DIR = path.join(TMP_ROOT, 'webpack_bundle');
const CHROME_CACHE_DIR = path.join(TMP_ROOT, 'chrome_cache');

fs.mkdirSync(TMP_ROOT, {recursive: true});
fs.mkdirSync(PLATES_DIR, {recursive: true});
fs.mkdirSync(CHROME_CACHE_DIR, {recursive: true});

process.env.TEMP = TMP_ROOT;
process.env.TMP = TMP_ROOT;
process.env.TMPDIR = TMP_ROOT;

const TARGETS = [
  {
    id: 'HeadToHeadPreGame',
    outPath: path.join(PLATES_DIR, 'head_to_head_pre_game.mp4'),
    crf: 18,
  },
  {
    id: 'HeadToHeadInGame',
    outPath: path.join(PLATES_DIR, 'head_to_head_in_game.mp4'),
    crf: 18,
  },
  {
    id: 'HeadToHeadPostGame',
    outPath: path.join(PLATES_DIR, 'head_to_head_post_game.mp4'),
    crf: 18,
  },
  {
    id: 'WinProbMiracle998',
    outPath: path.join(PLATES_DIR, 'win_prob_miracle_998.mp4'),
    crf: 18,
  },
  {
    id: 'HistoricalAutopsy93Snaps',
    outPath: path.join(PLATES_DIR, 'historical_autopsy_93snaps.mp4'),
    crf: 18,
  },
  {
    id: 'PlayerSpotlightLoop',
    outPath: path.join(PLATES_DIR, 'player_spotlight_loop.mp4'),
    crf: 18,
  },
  {
    id: 'VerticalTeaserShort',
    outPath: path.join(TMP_ROOT, 'short_remotion_video_silent.mp4'),
    crf: 18,
  },
];

async function main() {
  const startAll = Date.now();
  console.log(`[RemotionStudio] Bundling entry src/index.ts -> ${BUNDLE_DIR}`);

  const serveUrl = await bundle({
    entryPoint: path.join(STUDIO_ROOT, 'src', 'index.ts'),
    outDir: BUNDLE_DIR,
    publicDir: path.join(STUDIO_ROOT, 'public'),
    enableCaching: false,
  });

  const chromiumOptions = {
    headless: true,
    flags: {
      'disk-cache-dir': CHROME_CACHE_DIR,
    },
  };

  console.log(`[RemotionStudio] Opening local Chrome: ${CHROME_EXEC}`);
  const browser = await openBrowser('chrome', {
    browserExecutable: CHROME_EXEC,
    chromiumOptions,
  });

  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const onlyId = onlyArg ? onlyArg.split('=')[1] : null;
  const activeTargets = onlyId ? TARGETS.filter((t) => t.id === onlyId) : TARGETS;

  const results = [];
  try {
    for (const target of activeTargets) {
      const t0 = Date.now();
      console.log(`[RemotionStudio] Selecting & rendering ${target.id} -> ${target.outPath}`);
      const composition = await selectComposition({
        serveUrl,
        id: target.id,
        browserExecutable: CHROME_EXEC,
        puppeteerInstance: browser,
        chromiumOptions,
      });

      await renderMedia({
        composition,
        serveUrl,
        codec: 'h264',
        outputLocation: target.outPath,
        browserExecutable: CHROME_EXEC,
        puppeteerInstance: browser,
        chromiumOptions,
        imageFormat: 'jpeg',
        jpegQuality: 94,
        pixelFormat: 'yuv420p',
        colorSpace: 'bt709',
        crf: target.crf,
        concurrency: 4,
        overwrite: true,
        muted: true,
      });

      const elapsedSec = ((Date.now() - t0) / 1000).toFixed(2);
      const stat = fs.statSync(target.outPath);
      console.log(
        `[RemotionStudio] DONE ${target.id} in ${elapsedSec}s (${(stat.size / 1024).toFixed(1)} KB)`
      );
      results.push({
        id: target.id,
        outPath: target.outPath,
        bytes: stat.size,
        renderSec: Number(elapsedSec),
      });
    }
  } finally {
    await browser.close({silent: true});
  }

  const totalSec = ((Date.now() - startAll) / 1000).toFixed(2);
  console.log(`[RemotionStudio] ALL 7 COMPOSITIONS RENDERED IN ${totalSec}s`);
}

main().catch((err) => {
  console.error('[RemotionStudio] FATAL RENDER ERROR:', err);
  process.exit(1);
});
