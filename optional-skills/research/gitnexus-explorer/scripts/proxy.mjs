/**
 * GitNexus reverse proxy — serves production web UI + proxies /api/* to backend.
 * Zero dependencies, Node.js built-ins only.
 *
 * Usage: node proxy.mjs <dist-dir> [port]
 *   dist-dir: path to gitnexus-web/dist (production build)
 *   port: listen port (default: 8888)
 *
 * Environment:
 *   API_PORT: GitNexus serve backend port (default: 4747)
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const API_PORT = parseInt(process.env.API_PORT || '4747');
const DIST_DIR = process.argv[2] || './dist';
const PORT = parseInt(process.argv[3] || '8888');

const MIME = {
  '.html': 'text/html',
  '.js': 'application/javascript',
  '.css': 'text/css',
  '.json': 'application/json',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.wasm': 'application/wasm',
  '.ttf': 'font/ttf',
  '.map': 'application/json',
};

// `gitnexus serve` lets any request without an Origin header delete repos and
// index new paths, so only a request made on this machine may reach those
// routes. A tunneled request carries the public host name and the forwarding
// headers of the tunnel; it may read (GET, plus the two read-only POST routes).
const LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]']);
const READ_POSTS = new Set(['/api/query', '/api/search']);

function mayForward(req) {
  const host = (req.headers.host || '').replace(/:\d+$/, '').toLowerCase();
  const local = LOCAL_HOSTS.has(host)
    && req.headers['x-forwarded-for'] === undefined && req.headers['cf-connecting-ip'] === undefined;
  if (local || req.method === 'GET' || req.method === 'HEAD') return true;
  return req.method === 'POST' && READ_POSTS.has(req.url.split('?')[0]);
}

function proxyToApi(req, res) {
  if (!mayForward(req)) {
    req.resume();
    res.writeHead(403, { 'Content-Type': 'application/json' });
    res.end('{"error":"This shared link is read-only"}');
    return;
  }
  const opts = {
    hostname: '127.0.0.1',
    port: API_PORT,
    path: req.url,
    method: req.method,
    headers: { ...req.headers, host: `127.0.0.1:${API_PORT}` },
  };
  const proxy = http.request(opts, (upstream) => {
    res.writeHead(upstream.statusCode, upstream.headers);
    upstream.pipe(res, { end: true });
  });
  proxy.on('error', () => {
    res.writeHead(502, { 'Content-Type': 'text/plain' });
    res.end('GitNexus backend unavailable — is `npx gitnexus serve` running?');
  });
  req.pipe(proxy, { end: true });
}

// Decoded before the containment check in serveStatic; null for a malformed
// escape or a NUL byte.
function requestPath(url) {
  try {
    const decoded = decodeURIComponent(url.split('?')[0]);
    return decoded.includes('\0') ? null : decoded;
  } catch {
    return null;
  }
}

function serveStatic(req, res) {
  const urlPath = requestPath(req.url);
  if (urlPath === null) {
    res.writeHead(400, { 'Content-Type': 'text/plain' });
    res.end('Bad request');
    return;
  }
  const base = path.resolve(DIST_DIR);
  let filePath = path.resolve(base, urlPath === '/' ? 'index.html' : '.' + urlPath);

  // Serve only paths that resolve inside the dist dir.
  if (filePath !== base && !filePath.startsWith(path.join(base, path.sep))) {
    res.writeHead(403, { 'Content-Type': 'text/plain' });
    res.end('Forbidden');
    return;
  }

  // SPA fallback: if file doesn't exist and isn't a static asset, serve index.html
  if (!fs.existsSync(filePath) && !path.extname(filePath)) {
    filePath = path.join(base, 'index.html');
  }

  const ext = path.extname(filePath);
  const mime = MIME[ext] || 'application/octet-stream';

  try {
    const data = fs.readFileSync(filePath);
    res.writeHead(200, {
      'Content-Type': mime,
      'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=86400',
    });
    res.end(data);
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain' });
    res.end('Not found');
  }
}

const server = http.createServer((req, res) => {
  if (req.url.startsWith('/api')) {
    proxyToApi(req, res);
  } else {
    serveStatic(req, res);
  }
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`GitNexus proxy listening on http://127.0.0.1:${PORT}`);
  console.log(`  Web UI: http://127.0.0.1:${PORT}/`);
  console.log(`  API:    http://127.0.0.1:${PORT}/api/repos`);
  console.log(`  Backend: http://127.0.0.1:${API_PORT}`);
});
