#!/usr/bin/env node
/**
 * Render an HTML file (or inline HTML) to PNG/PDF with headless Chrome.
 *
 * Usage:
 *   node render_html.js <file.html> <out.png> [--width 1400] [--height 900]
 *                       [--full-page] [--scale 2]
 *   node render_html.js --html "<h1>hi</h1>" <out.png> ...
 *
 * Used to produce a clean, purpose-built figure when the source figure
 * cannot be redrawn in Mermaid and no suitable free image exists. The
 * HTML is authored by the agent, so the output is original work, not a
 * copy of the book.
 *
 * Environment:
 *   MERMAID_ENV  npm project holding puppeteer-core (same resolver as
 *                mermaid_render.js)
 *   CHROME_PATH  path to chrome.exe / msedge.exe (auto-detected if unset)
 */
const fs = require("fs");
const path = require("path");

function resolveEnv() {
  const candidates = [];
  if (process.env.MERMAID_ENV) candidates.push(process.env.MERMAID_ENV);
  candidates.push(path.join(__dirname, "..", ".mermaid-render"));
  candidates.push(path.join(__dirname, "..", "node_modules"));
  candidates.push(path.join(process.env.HOME || "", ".mermaid-render"));
  if (process.env.LOCALAPPDATA) {
    candidates.push(path.join(process.env.LOCALAPPDATA, "hermes", "tools", "mermaid-render"));
  }
  for (const c of candidates) {
    if (!c) continue;
    const probe = path.join(c, "node_modules", "puppeteer-core", "package.json");
    if (fs.existsSync(probe)) return c;
  }
  return null;
}

function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const cands = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  ];
  for (const c of cands) if (fs.existsSync(c)) return c;
  throw new Error("Chrome/Edge not found; set CHROME_PATH");
}

async function main() {
  const args = process.argv.slice(2);
  let htmlFile = null;
  let inline = null;
  let out = null;
  let width = 1400;
  let height = 900;
  let fullPage = false;
  let scale = 2;

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--html") inline = args[++i];
    else if (a === "--width") width = parseInt(args[++i], 10);
    else if (a === "--height") height = parseInt(args[++i], 10);
    else if (a === "--scale") scale = parseFloat(args[++i]);
    else if (a === "--full-page") fullPage = true;
    else if (!out && !htmlFile) htmlFile = a;
    else if (!out) out = a;
  }
  if (!out) {
    console.error("usage: node render_html.js <file.html|--html '...'> <out.png> [--width N] [--height N] [--full-page] [--scale N]");
    process.exit(1);
  }

  const ENV = resolveEnv();
  if (!ENV) {
    console.error(
      "puppeteer-core not found. Install once:\n" +
      "  npm install puppeteer-core\n" +
      "then set MERMAID_ENV to the folder containing node_modules."
    );
    process.exit(2);
  }
  const puppeteer = require(path.join(ENV, "node_modules", "puppeteer-core"));

  const browser = await puppeteer.launch({
    executablePath: findChrome(),
    headless: "new",
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--font-render-hinting=none"],
  });
  try {
    const page = await browser.newPage();
    await page.setViewport({ width, height, deviceScaleFactor: scale });
    if (inline !== null) {
      await page.setContent(inline, { waitUntil: "networkidle0" });
    } else {
      await page.goto("file:///" + path.resolve(htmlFile).replace(/\\/g, "/"), {
        waitUntil: "networkidle0",
      });
    }
    const target = out.toLowerCase().endsWith(".pdf");
    if (target) {
      await page.pdf({ path: out, width: `${width}px`, height: `${height}px`,
                       printBackground: true, pageRanges: "1" });
    } else {
      await page.screenshot({ path: out, fullPage });
    }
    console.log("SAVED=" + out);
    const size = fs.existsSync(out) ? fs.statSync(out).size : 0;
    console.log("BYTES=" + size);
  } finally {
    await browser.close();
  }
}

main().catch((e) => {
  console.error("ERROR " + (e && e.message ? e.message : e));
  process.exit(1);
});
