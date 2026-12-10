#!/usr/bin/env node
/**
 * scrollcraft static server.
 *
 * A scrollcraft page cannot be verified from file://. The engine fetches each
 * clip as a Blob, and file:// fetches are blocked by CORS in every browser, so
 * the page silently falls back to posters and looks fine while proving nothing.
 * Serve it.
 *
 *   node serve.mjs --root builds/perkform --port 4500
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const argv = process.argv.slice(2);
const arg = (n, d) => { const i = argv.indexOf(n); return i > -1 && argv[i + 1] ? argv[i + 1] : d; };

const ROOT = path.resolve(arg("--root", "."));
const ROOT_REAL = fs.existsSync(ROOT) ? fs.realpathSync(ROOT) : ROOT;
const PORT = parseInt(arg("--port", "4500"), 10);

// Separator-aware containment prefix (`/` stays `/`, never `//`).
const prefixOf = (root) => (root.endsWith(path.sep) ? root : root + path.sep);
const insideRoot = (candidate, root) => candidate === root || candidate.startsWith(prefixOf(root));

const TYPES = {
  ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8", ".json": "application/json",
  ".mp4": "video/mp4", ".webm": "video/webm",
  ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg",
  ".svg": "image/svg+xml", ".woff2": "font/woff2",
};

http.createServer((req, res) => {
  let url;
  try { url = decodeURIComponent(req.url.split("?")[0]); }
  catch { res.writeHead(400).end("bad request"); return; }
  let file = path.resolve(ROOT, url === "/" ? "index.html" : url.replace(/^\/+/, ""));

  // Refuse to serve outside the root even if the path walks up. The
  // separator in the prefix check matters: a bare startsWith(ROOT) also
  // admits a sibling like `<root>-evil`. Loopback-only dev server serving
  // the operator's own --root. The lexical check is repeated on the
  // realpath below so a symlink inside the root cannot escape it either.
  if (!insideRoot(file, ROOT)) { res.writeHead(403).end("forbidden"); return; }
  // codeql[js/path-injection]
  if (fs.existsSync(file) && fs.statSync(file).isDirectory()) file = path.join(file, "index.html");
  // codeql[js/path-injection]
  if (!fs.existsSync(file)) { res.writeHead(404).end("not found"); return; }
  // codeql[js/path-injection]
  const realFile = fs.realpathSync(file);
  if (!insideRoot(realFile, ROOT_REAL)) { res.writeHead(403).end("forbidden"); return; }

  const ext = path.extname(realFile).toLowerCase();
  // codeql[js/path-injection]
  const stat = fs.statSync(realFile);
  res.writeHead(200, {
    "Content-Type": TYPES[ext] || "application/octet-stream",
    "Content-Length": stat.size,
    // No caching: verification loops re-shoot the same URLs after edits, and a
    // cached clip or stylesheet makes you screenshot the previous build.
    "Cache-Control": "no-store",
    "Accept-Ranges": "bytes",
  });
  // codeql[js/path-injection]
  fs.createReadStream(realFile).pipe(res);
}).listen(PORT, "127.0.0.1", () => {
  console.log(`scrollcraft: ${ROOT}\n  http://127.0.0.1:${PORT}`);
});
