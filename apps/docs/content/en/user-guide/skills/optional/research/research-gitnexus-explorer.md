---
title: "Gitnexus Explorer — Serve an interactive codebase knowledge graph web UI"
sidebar_label: "Gitnexus Explorer"
description: "Serve an interactive codebase knowledge graph web UI"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Gitnexus Explorer

Serve an interactive codebase knowledge graph web UI.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/research/gitnexus-explorer` |
| Path | `optional-skills/research/gitnexus-explorer` |
| Version | `1.0.0` |
| Author | Hermes Agent + Teknium |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `gitnexus`, `code-intelligence`, `knowledge-graph`, `visualization` |
| Related skills | [`hermes-agent`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-hermes-agent.md), [`codebase-inspection`](../../bundled/software-development/software-development-codebase-inspection.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# GitNexus Explorer

Index any codebase into a knowledge graph and serve an interactive web UI for exploring
symbols, call chains, clusters, and execution flows. Tunneled via Cloudflare for remote access.

## When to Use

- User wants to visually explore a codebase's architecture
- User asks for a knowledge graph / dependency graph of a repo
- User wants to share an interactive codebase explorer with someone

## Prerequisites

- **Node.js** (v18+) — required for GitNexus and the proxy
- **git** — repo must have a `.git` directory
- **cloudflared** — for tunneling (auto-installed to ~/.local/bin if missing)

## Size Warning

The web UI renders all nodes in the browser. Repos under ~5,000 files work well. Large
repos (30k+ nodes) will be sluggish or crash the browser tab. The CLI/MCP tools work
at any scale — only the web visualization has this limit.

## Steps

### 1. Clone and Build GitNexus (one-time setup)

```bash
GITNEXUS_DIR="${GITNEXUS_DIR:-$HOME/.local/share/gitnexus}"

if [ ! -d "$GITNEXUS_DIR/gitnexus-web/dist" ]; then
  git clone https://github.com/abhigyanpatwari/GitNexus.git "$GITNEXUS_DIR"
  cd "$GITNEXUS_DIR/gitnexus-shared" && npm install && npm run build
  cd "$GITNEXUS_DIR/gitnexus-web" && npm install
fi
```

### 2. Patch the Web UI for Remote Access

The web UI defaults to `localhost:4747` for API calls. Patch it to use same-origin
so it works through a tunnel/proxy:

**File: `$GITNEXUS_DIR/gitnexus-web/src/config/ui-constants.ts`**
Change:
```typescript
export const DEFAULT_BACKEND_URL = 'http://localhost:4747';
```
To:
```typescript
export const DEFAULT_BACKEND_URL = typeof window !== 'undefined' && window.location.hostname !== 'localhost' ? window.location.origin : 'http://localhost:4747';
```

**File: `$GITNEXUS_DIR/gitnexus-web/vite.config.ts`**
Add `allowedHosts: true` inside the `server: { }` block (only needed if running dev
mode instead of production build):
```typescript
server: {
    allowedHosts: true,
    // ... existing config
},
```

Then build the production bundle:
```bash
cd "$GITNEXUS_DIR/gitnexus-web" && npx vite build
```

### 3. Index the Target Repo

```bash
cd /path/to/target-repo
npx gitnexus analyze --skip-agents-md
rm -rf .claude/    # remove Claude Code-specific artifacts
```

Add `--embeddings` for semantic search (slower — minutes instead of seconds).

The index lives in `.gitnexus/` inside the repo (auto-gitignored).

### 4. Create the Proxy Script

Write this to a file (e.g., `$GITNEXUS_DIR/proxy.mjs`). It serves the production
web UI and proxies `/api/*` to the GitNexus backend — same origin, no CORS issues,
no sudo, no nginx.

```javascript
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';

const API_PORT = parseInt(process.env.API_PORT || '4747');
const DIST_DIR = process.argv[2] || './dist';
const PORT = parseInt(process.argv[3] || '8888');

const MIME = {
  '.html': 'text/html', '.js': 'application/javascript', '.css': 'text/css',
  '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.woff': 'font/woff',
  '.wasm': 'application/wasm',
};

// `gitnexus serve` lets any request without an Origin header delete repos and index new
// paths, so only a request made on this machine may reach those routes. A tunneled request
// carries the public host name and the tunnel's forwarding headers; it may only read.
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
    hostname: '127.0.0.1', port: API_PORT,
    path: req.url, method: req.method, headers: req.headers,
  };
  const proxy = http.request(opts, (upstream) => {
    res.writeHead(upstream.statusCode, upstream.headers);
    upstream.pipe(res, { end: true });
  });
  proxy.on('error', () => { res.writeHead(502); res.end('Backend unavailable'); });
  req.pipe(proxy, { end: true });
}

// Decoded before the containment check; null for a malformed escape or a NUL byte.
function requestPath(url) {
  try {
    const decoded = decodeURIComponent(url.split('?')[0]);
    return decoded.includes('\0') ? null : decoded;
  } catch { return null; }
}

function serveStatic(req, res) {
  const urlPath = requestPath(req.url);
  if (urlPath === null) { res.writeHead(400); res.end('Bad request'); return; }
  const base = path.resolve(DIST_DIR);
  let filePath = path.resolve(base, urlPath === '/' ? 'index.html' : '.' + urlPath);
  // Serve only paths that resolve inside the dist dir.
  if (filePath !== base && !filePath.startsWith(path.join(base, path.sep))) {
    res.writeHead(403); res.end('Forbidden'); return;
  }
  if (!fs.existsSync(filePath)) filePath = path.join(base, 'index.html');
  const ext = path.extname(filePath);
  const mime = MIME[ext] || 'application/octet-stream';
  try {
    const data = fs.readFileSync(filePath);
    res.writeHead(200, { 'Content-Type': mime, 'Cache-Control': 'public, max-age=3600' });
    res.end(data);
  } catch { res.writeHead(404); res.end('Not found'); }
}

http.createServer((req, res) => {
  if (req.url.startsWith('/api')) proxyToApi(req, res);
  else serveStatic(req, res);
}).listen(PORT, '127.0.0.1', () => console.log(`GitNexus proxy on http://127.0.0.1:${PORT}`));
```

### 5. Start the Services

```bash
# Terminal 1: GitNexus backend API
npx gitnexus serve &

# Terminal 2: Proxy (web UI + API on one port)
node "$GITNEXUS_DIR/proxy.mjs" "$GITNEXUS_DIR/gitnexus-web/dist" 8888 &
```

Verify: `curl -s http://127.0.0.1:8888/api/repos` should return the indexed repo(s).

### 6. Tunnel with Cloudflare (optional — for remote access)

**Ask the user before starting the tunnel.** It publishes every repo indexed on this machine, not
only the one just analyzed, at a public URL with no authentication. Anyone with the link can read
the full source code of those repos (file contents and text search), not only the graph of file
paths, symbols and call chains. Start it only when the user has asked to share the explorer
remotely, and tell them the URL is public, that it exposes the source code, and which repos it
covers (`curl -s http://127.0.0.1:8888/api/repos`).

The proxy from step 4 answers requests that arrive through this tunnel read-only: they cannot
delete a repo or index new paths. A `proxy.mjs` written from an older copy of this skill forwards
those requests too, so rewrite it from step 4 and restart it before opening the tunnel.

```bash
# Install cloudflared if needed (no sudo): pick the build for this OS and CPU
if ! command -v cloudflared &>/dev/null; then
  mkdir -p ~/.local/bin
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)               asset=cloudflared-linux-amd64 ;;
    Linux-aarch64)              asset=cloudflared-linux-arm64 ;;
    Darwin-x86_64)              asset=cloudflared-darwin-amd64.tgz ;;
    Darwin-arm64)               asset=cloudflared-darwin-arm64.tgz ;;
    MINGW*-x86_64|MSYS*-x86_64) asset=cloudflared-windows-amd64.exe ;;
    *) echo "No cloudflared build for $(uname -sm); install it from" \
            "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/" >&2
       exit 1 ;;
  esac
  url="https://github.com/cloudflare/cloudflared/releases/latest/download/$asset"
  case "$asset" in
    *.tgz) curl -sL "$url" | tar -xz -C ~/.local/bin cloudflared ;;
    *.exe) curl -sL "$url" -o ~/.local/bin/cloudflared.exe ;;
    *)     curl -sL "$url" -o ~/.local/bin/cloudflared ;;
  esac
  chmod +x ~/.local/bin/cloudflared*
  export PATH="$HOME/.local/bin:$PATH"
fi

# Start tunnel (--config /dev/null avoids conflicts with existing named tunnels)
cloudflared tunnel --config /dev/null --url http://127.0.0.1:8888 --no-autoupdate --protocol http2
```

The tunnel URL (e.g., `https://random-words.trycloudflare.com`) is printed to stderr.
Anyone with the link can read the source code of every indexed repo, so share it only with the
people the user names, and stop the tunnel (step 7) when they are done.

### 7. Cleanup

```bash
# Linux and macOS: stop this session's services
pkill -f "gitnexus serve"
pkill -f "proxy.mjs"
pkill -f "cloudflared.*127.0.0.1:8888"
```

Git Bash on Windows has no `pkill`. Look up the PIDs first; these two commands stop nothing:

```bash
# Listeners of the backend (4747) and the proxy (8888); the last column is the PID
netstat -ano | grep -E '^ *TCP +[^ ]+:(4747|8888) +[^ ]+:0 '
# PID and command line of every cloudflared and node process
powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object Name -in cloudflared.exe,node.exe | Format-List ProcessId,CommandLine"
```

Then run `taskkill //F //PID <PID>` once for each process of this session, and for no other:

- the `cloudflared.exe` whose command line contains `--url http://127.0.0.1:8888`. Any other
  `cloudflared.exe` is a different tunnel of the user, so never stop it by image name (`//IM`).
- each PID `netstat` printed, if its command line is `gitnexus` with `serve`, or `proxy.mjs`

```bash
# Remove index from the target repo
cd /path/to/target-repo
npx gitnexus clean
rm -rf .claude/
```

## Pitfalls

- **`--config /dev/null` is required for cloudflared** if the user has an existing
  named tunnel config at `~/.cloudflared/config.yml`. Without it, the catch-all
  ingress rule in the config returns 404 for all quick tunnel requests.

- **Production build is mandatory for tunneling.** The Vite dev server blocks
  non-localhost hosts by default (`allowedHosts`). The production build + Node
  proxy avoids this entirely.

- **The web UI does NOT create `.claude/` or `CLAUDE.md`.** Those are created by
  `npx gitnexus analyze`. Use `--skip-agents-md` to suppress the markdown files,
  then `rm -rf .claude/` for the rest. These are Claude Code integrations that
  hermes-agent users don't need.

- **Browser memory limit.** The web UI loads the entire graph into browser memory.
  Repos with 5k+ files may be sluggish. 30k+ files will likely crash the tab.

- **Embeddings are optional.** `--embeddings` enables semantic search but takes
  minutes on large repos. Skip it for quick exploration; add it if you want
  natural language queries via the AI chat panel.

- **Multiple repos.** `gitnexus serve` serves ALL indexed repos. Index several
  repos, start serve once, and the web UI lets you switch between them.
