#!/usr/bin/env node
/**
 * Render Mermaid diagram sources (.mmd) to SVG and PNG using the local
 * mermaid npm package inside a headless Chrome (puppeteer-core).
 *
 * Usage:
 *   node mermaid_render.js <file.mmd> <outdir> [--png]
 *   node mermaid_render.js --batch <dir-with-mmd> <outdir> [--png]
 *
 * Environment:
 *   MERMAID_ENV  npm project holding mermaid + puppeteer-core
 *                (default: <hermes home>/tools/mermaid-render)
 *   CHROME_PATH  path to chrome.exe / msedge.exe (auto-detected if unset)
 *
 * Exit code 0 = all diagrams rendered, 1 = at least one failed.
 */
const fs = require("fs");
const path = require("path");

// Where the mermaid + puppeteer-core npm packages live. Resolution order:
//   1. MERMAID_ENV (explicit)
//   2. <skill>/.mermaid-render  (the documented local install)
//   3. <skill>/node_modules
//   4. well-known locations
function resolveEnv() {
  const candidates = [];
  if (process.env.MERMAID_ENV) candidates.push(process.env.MERMAID_ENV);
  candidates.push(path.join(__dirname, "..", ".mermaid-render"));
  candidates.push(path.join(__dirname, "..", "node_modules"));
  candidates.push(path.join(__dirname, "..", "..", "..", "node_modules"));
  candidates.push(path.join(process.env.HOME || "", ".mermaid-render"));
  candidates.push(path.join(process.env.APPDATA || "", "npm", "node_modules"));
  if (process.env.LOCALAPPDATA) {
    candidates.push(path.join(process.env.LOCALAPPDATA, "hermes", "tools", "mermaid-render"));
  }
  for (const c of candidates) {
    if (!c) continue;
    const probe = path.join(c, "node_modules", "mermaid", "dist", "mermaid.min.js");
    if (fs.existsSync(probe)) return c;
  }
  return null;
}

const ENV = resolveEnv();

if (!ENV) {
  console.error(
    "Mermaid renderer not found. Install it once:\n" +
    "  npm install mermaid@11 puppeteer-core\n" +
    "  then point MERMAID_ENV at that folder (the folder that contains node_modules).\n" +
    "Searched: MERMAID_ENV, <skill>/.mermaid-render, <skill>/node_modules, ~/.mermaid-render"
  );
  process.exit(2);
}

function findChrome() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const cands = [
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
  const batch = args[0] === "--batch";
  const positional = batch ? args.slice(1) : args;
  const wantPng = args.includes("--png");
  const srcPath = positional[0];
  const outDir = path.resolve(positional[1] || ".");
  fs.mkdirSync(outDir, { recursive: true });

  let files = [];
  if (batch) {
    files = fs.readdirSync(srcPath)
      .filter((f) => f.endsWith(".mmd"))
      .map((f) => path.join(srcPath, f))
      .sort();
  } else {
    files = [path.resolve(srcPath)];
  }
  if (!files.length) {
    console.error("no .mmd files found");
    process.exit(1);
  }

  const puppeteer = require(path.join(ENV, "node_modules", "puppeteer-core"));
  if (!fs.existsSync(path.join(ENV, "node_modules", "puppeteer-core"))) {
    console.error("puppeteer-core missing under " + ENV + " - run: npm install puppeteer-core");
    process.exit(2);
  }
  const mermaidJs = fs.readFileSync(
    path.join(ENV, "node_modules", "mermaid", "dist", "mermaid.min.js"), "utf8"
  );

  const browser = await puppeteer.launch({
    executablePath: findChrome(),
    headless: "new",
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });

  let failed = 0;
  try {
    for (const file of files) {
      const src = fs.readFileSync(file, "utf8");
      const base = path.join(outDir, path.basename(file, ".mmd"));
      const page = await browser.newPage();
      await page.setContent(
        "<!DOCTYPE html><html><head><meta charset='utf-8'>" +
        "<style>body{margin:0;background:#fff;font-family:'Malgun Gothic',sans-serif}</style>" +
        "</head><body><div id='c'></div></body></html>"
      );
      await page.addScriptTag({ content: mermaidJs });

      const result = await page.evaluate(async (code) => {
        try {
          window.mermaid.initialize({ startOnLoad: false, securityLevel: "loose",
            theme: "default", flowchart: { htmlLabels: true, useMaxWidth: true } });
          const { svg } = await window.mermaid.render("g" + Date.now(), code);
          document.getElementById("c").innerHTML = svg;
          const el = document.querySelector("#c svg");
          return { ok: true, svg: el ? el.outerHTML : svg };
        } catch (e) {
          return { ok: false, error: (e && e.message) ? e.message : String(e) };
        }
      }, src);

      if (!result.ok) {
        failed += 1;
        console.error("FAIL " + path.basename(file) + ": " + result.error);
        await page.close();
        continue;
      }
      fs.writeFileSync(base + ".svg", result.svg, "utf8");
      console.log("SVG=" + base + ".svg");
      if (wantPng) {
        const el = await page.$("#c svg");
        if (el) {
          await el.screenshot({ path: base + ".png" });
          console.log("PNG=" + base + ".png");
        }
      }
      await page.close();
    }
  } finally {
    await browser.close();
  }
  process.exit(failed ? 1 : 0);
}

main().catch((e) => {
  console.error("ERROR " + (e && e.message ? e.message : e));
  process.exit(1);
});
