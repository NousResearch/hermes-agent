#!/usr/bin/env node
/**
 * p5.js Skill — Headless Frame Export
 *
 * Captures frames from a p5.js sketch using Puppeteer (headless Chrome).
 * Uses noLoop() + redraw() for DETERMINISTIC frame-by-frame control.
 *
 * IMPORTANT: Your sketch must call noLoop() in setup() and set
 * window._p5Ready = true when initialized. This script calls redraw()
 * for each frame capture, ensuring exact 1:1 correspondence between
 * frameCount and captured frames.
 *
 * If the sketch does NOT set window._p5Ready, the script falls back to
 * a timed capture mode (less precise, may drop/duplicate frames).
 *
 * Usage:
 *   node export-frames.js sketch.html [options]
 *
 * Options:
 *   --output <dir>    Output directory (default: ./frames)
 *   --width <px>      Canvas width (default: 1920)
 *   --height <px>     Canvas height (default: 1080)
 *   --frames <n>      Number of frames to capture (default: 1)
 *   --fps <n>         Target FPS for timed fallback mode (default: 30)
 *   --wait <ms>       Wait before first capture (default: 2000)
 *   --selector <sel>  Canvas CSS selector (default: canvas)
 *
 * Examples:
 *   node export-frames.js sketch.html --frames 1                     # single PNG
 *   node export-frames.js sketch.html --frames 300 --fps 30          # 10s at 30fps
 *   node export-frames.js sketch.html --width 3840 --height 2160     # 4K still
 *
 * Sketch template for deterministic capture:
 *   function setup() {
 *     createCanvas(1920, 1080);
 *     pixelDensity(1);
 *     noLoop();                    // REQUIRED for deterministic capture
 *     window._p5Ready = true;      // REQUIRED to signal readiness
 *   }
 *   function draw() { ... }
 */

const path = require('path');
const fs = require('fs');
const { once } = require('node:events');
const { constants } = require('node:os');
const { setTimeout: delay } = require('node:timers/promises');

// The sketch is served from this synthetic origin through request interception instead of file://,
// so Chrome keeps web security on and no --allow-file-access-from-files is needed: the page (and any
// CDN script it pulls in) can read only files under the sketch's own directory.
const SKETCH_ORIGIN = 'http://p5-sketch.localhost';

const MIME_TYPES = {
  '.html': 'text/html', '.htm': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.webp': 'image/webp', '.svg': 'image/svg+xml',
  '.ttf': 'font/ttf', '.otf': 'font/otf', '.woff': 'font/woff', '.woff2': 'font/woff2',
  '.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.ogg': 'audio/ogg', '.mp4': 'video/mp4',
  '.txt': 'text/plain', '.csv': 'text/csv', '.glsl': 'text/plain', '.frag': 'text/plain',
  '.vert': 'text/plain', '.obj': 'text/plain',
  '.wasm': 'application/wasm',  // WebAssembly.instantiateStreaming rejects any other type
};

function apparmorRestrictsUserns() {
  try {
    return fs.readFileSync('/proc/sys/kernel/apparmor_restrict_unprivileged_userns', 'utf8').trim() === '1';
  } catch {
    return false;
  }
}

function runningInDocker() {
  if (fs.existsSync('/.dockerenv')) return true;
  try {
    return fs.readFileSync('/proc/1/cgroup', 'utf8').includes('docker');
  } catch {
    return false;
  }
}

// Same host policy as Hermes' own browser (browser/launcher.py needs_chromium_sandbox_bypass):
// Chrome's sandbox stays on unless the host cannot run it.
function sandboxBypassReason(facts = {}) {
  const isRoot = facts.isRoot ?? (typeof process.getuid === 'function' && process.geteuid() === 0);
  if (isRoot) return 'running as root';
  if (facts.inDocker ?? runningInDocker()) return 'running in a container';
  if (facts.apparmorUserns ?? apparmorRestrictsUserns()) return 'AppArmor restricts unprivileged user namespaces';
  return null;
}

function chromeArgs(facts = {}) {
  const args = ['--disable-gpu'];
  const reason = sandboxBypassReason(facts);
  if (reason) {
    console.error(`Chrome sandbox disabled: ${reason}`);
    args.push('--no-sandbox', '--disable-dev-shm-usage');
  }
  return args;
}

// Map a request URL on SKETCH_ORIGIN to a file inside sketchDir, or null when it falls outside it.
function resolveLocalFile(sketchDir, requestUrl) {
  let url;
  try {
    url = new URL(requestUrl);
  } catch {
    return null;
  }
  if (url.origin !== SKETCH_ORIGIN) return null;
  let rel;
  try {
    rel = decodeURIComponent(url.pathname);
  } catch {
    return null;
  }
  if (rel.includes('\0')) return null;
  const root = fs.realpathSync(sketchDir);
  let file;
  try {
    file = fs.realpathSync(path.join(root, rel));
  } catch {
    return null;
  }
  // path.join keeps a filesystem root (`/`, `C:\`) from duplicating the trailing separator, which matches nothing.
  if (file !== root && !file.startsWith(path.join(root, path.sep))) return null;
  return fs.statSync(file).isFile() ? file : null;
}

// Request-interception listener: serve SKETCH_ORIGIN from sketchDir, let every other origin through.
// A file that cannot be read (permissions, >2 GiB) fails only its own request, as it did under file://;
// a throw here would escape main()'s catch and end the export.
function sketchRequestHandler(sketchDir) {
  return (req) => {
    if (!req.url().startsWith(SKETCH_ORIGIN + '/')) {
      req.continue();
      return;
    }
    const file = resolveLocalFile(sketchDir, req.url());
    let body = null;
    try {
      body = file && fs.readFileSync(file);
    } catch {
      body = null;
    }
    if (!body) {
      req.respond({ status: 404, contentType: 'text/plain', body: 'Not found' });
      return;
    }
    const contentType = MIME_TYPES[path.extname(file).toLowerCase()] || 'application/octet-stream';
    req.respond({ status: 200, contentType, body });
  };
}

// Parse CLI arguments
function parseArgs() {
  const args = process.argv.slice(2);
  const opts = {
    input: null,
    output: './frames',
    width: 1920,
    height: 1080,
    frames: 1,
    fps: 30,
    wait: 2000,
    selector: 'canvas',
  };

  for (let i = 0; i < args.length; i++) {
    if (args[i].startsWith('--')) {
      const key = args[i].slice(2);
      const val = args[i + 1];
      if (key in opts && val !== undefined) {
        opts[key] = isNaN(Number(val)) ? val : Number(val);
        i++;
      }
    } else if (!opts.input) {
      opts.input = args[i];
    }
  }

  if (!opts.input) {
    console.error('Usage: node export-frames.js <sketch.html> [options]');
    process.exit(1);
  }

  return opts;
}

async function main() {
  const opts = parseArgs();
  const inputPath = path.resolve(opts.input);

  if (!fs.existsSync(inputPath)) {
    console.error(`File not found: ${inputPath}`);
    process.exit(1);
  }

  // Create output directory
  fs.mkdirSync(opts.output, { recursive: true });

  console.log(`Capturing ${opts.frames} frame(s) from ${opts.input}`);
  console.log(`Resolution: ${opts.width}x${opts.height}`);
  console.log(`Output: ${opts.output}/`);

  const puppeteer = require('puppeteer');
  // Own shutdown so an interrupt follows the same browser.close() path as a capture error.
  const stop = new AbortController();
  const signals = ['SIGINT', 'SIGTERM', 'SIGHUP'];
  const interrupt = name => {
    process.exitCode = 128 + constants.signals[name];
    stop.abort();
  };
  for (const name of signals) process.on(name, interrupt);

  let browser;
  try {
    browser = await puppeteer.launch({
      headless: 'new',
      args: chromeArgs(),
      handleSIGINT: false,
      handleSIGTERM: false,
      handleSIGHUP: false,
    });
    if (stop.signal.aborted) return;
    await Promise.race([
      captureFrames(browser, opts, inputPath, stop.signal),
      once(stop.signal, 'abort'),
    ]);
  } finally {
    await browser?.close();
    for (const name of signals) process.off(name, interrupt);
  }
  if (!stop.signal.aborted) console.log('\n  Capture complete.');
}

async function captureFrames(browser, opts, inputPath, signal) {
  const page = await browser.newPage();

  const sketchDir = path.dirname(inputPath);
  await page.setRequestInterception(true);
  page.on('request', sketchRequestHandler(sketchDir));

  await page.setViewport({
    width: opts.width,
    height: opts.height,
    deviceScaleFactor: 1,
  });

  // Navigate to sketch
  const sketchUrl = `${SKETCH_ORIGIN}/${encodeURIComponent(path.basename(inputPath))}`;
  await page.goto(sketchUrl, { waitUntil: 'networkidle0', timeout: 30000 });

  // Wait for canvas to appear
  await page.waitForSelector(opts.selector, { timeout: 10000 });

  // Detect capture mode: deterministic (noLoop+redraw) vs timed (fallback)
  let deterministic = false;
  try {
    await page.waitForFunction('window._p5Ready === true', { timeout: 5000 });
    deterministic = true;
    console.log(`Mode: deterministic (noLoop + redraw)`);
  } catch {
    if (signal.aborted) return;
    console.log(`Mode: timed fallback (sketch does not set window._p5Ready)`);
    console.log(`  For frame-perfect capture, add noLoop() and window._p5Ready=true to setup()`);
    await delay(opts.wait, undefined, { signal });
  }

  const startTime = Date.now();

  for (let i = 0; i < opts.frames; i++) {
    if (deterministic) {
      // Advance exactly one frame
      await page.evaluate(() => { redraw(); });
      // Brief settle time for render to complete
      await delay(20, undefined, { signal });
    }

    const frameName = `frame-${String(i).padStart(4, '0')}.png`;
    const framePath = path.join(opts.output, frameName);

    // Capture the canvas element
    const canvas = await page.$(opts.selector);
    if (!canvas) {
      throw new Error(`Canvas element not found at frame ${i + 1}/${opts.frames}`);
    }

    await canvas.screenshot({ path: framePath, type: 'png' });

    // Progress
    if (i % 30 === 0 || i === opts.frames - 1) {
      const pct = ((i + 1) / opts.frames * 100).toFixed(1);
      const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
      process.stdout.write(`\r  Frame ${i + 1}/${opts.frames} (${pct}%) — ${elapsed}s`);
    }

    // In timed mode, wait between frames
    if (!deterministic && i < opts.frames - 1) {
      await delay(1000 / opts.fps, undefined, { signal });
    }
  }
}

module.exports = { chromeArgs, resolveLocalFile, sketchRequestHandler, SKETCH_ORIGIN };

if (require.main === module) {
  main().catch(err => {
    console.error('Error:', err.message);
    process.exitCode ||= 1;
  });
}
