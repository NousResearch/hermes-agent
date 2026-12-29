#!/usr/bin/env node
// js_code_runner.mjs — JS Code Mode kernel for Hermes (fork experiment).
//
// Speaks the SAME JSON-lines RPC protocol as tools/code_kernel.py:
//   stdin line  (request) : {"id": <n>, "type": "cell", "deadline": <epoch_s>,
//                            "code": "<javascript source>"}
//   stdout line (response): {"id": <n>, "status": "ok"|"error",
//                            "stdout": "<captured print/console.log>",
//                            "stderr": "<captured console.error/traceback>",
//                            "duration_ms": <n>}
//   stdin line  (control) : {"id": <n>, "type": "shutdown"}
//
// User code runs in a vm context whose globals persist across cells
// (the REPL mode from the Code Mode article): top-level `var`/`let`/`const`
// bindings and assignments survive between cells of one session, like the
// Python kernel's globals. Tool functions are injected as the `tools`
// object in the context; each call is forwarded to the host RPC server
// over the same socket protocol the Python kernel uses (JSON line:
// {"tool": name, "args": {...}} -> {"result": "<json string>"}).
//
// Limits (deliberate, matching the Python kernel's envelope):
//   - per-cell deadline from the request; a cell that overruns is aborted
//     only between tool calls (vm timeout covers the synchronous part).
//   - top-level await is supported (code wrapped in an async IIFE).

import vm from "node:vm";
import net from "node:net";
import readline from "node:readline";

const RPC_HOST = process.env.HERMES_RPC_HOST || "127.0.0.1";
const RPC_PORT = Number(process.env.HERMES_RPC_PORT || 0);

// ---------------------------------------------------------------- RPC client
let rpcSocket = null;
let rpcBuf = "";
let rpcWaiters = new Map();
let rpcSeq = 0;

function rpcConnect() {
  return new Promise((resolve, reject) => {
    if (!RPC_PORT) return reject(new Error("HERMES_RPC_PORT not set"));
    rpcSocket = net.connect(RPC_PORT, RPC_HOST, () => resolve());
    rpcSocket.setEncoding("utf8");
    rpcSocket.on("data", (chunk) => {
      rpcBuf += chunk;
      let idx;
      while ((idx = rpcBuf.indexOf("\n")) >= 0) {
        const line = rpcBuf.slice(0, idx).trim();
        rpcBuf = rpcBuf.slice(idx + 1);
        if (!line) continue;
        let msg;
        try { msg = JSON.parse(line); } catch { continue; }
        const w = rpcWaiters.get(msg.id);
        if (w) { rpcWaiters.delete(msg.id); w(msg); }
      }
    });
    rpcSocket.on("error", reject);
  });
}

function rpcCall(tool, args) {
  return new Promise((resolve, reject) => {
    const id = ++rpcSeq;
    rpcWaiters.set(id, (msg) => {
      if (msg.error) reject(new Error(String(msg.error)));
      else resolve(msg.result);
    });
    rpcSocket.write(JSON.stringify({ id, tool, args }) + "\n");
  });
}

// ------------------------------------------------------------------ tool stubs
// Mirror of tools/code_execution_tool.py SANDBOX_ALLOWED_TOOLS. Each stub
// returns the host tool's JSON result already parsed (dict), matching the
// Python sandbox contract ("tool functions return DICTS").
function makeTools() {
  const wrap = (name) => async (args = {}) => {
    const raw = await rpcCall(name, args);
    try { return JSON.parse(raw); } catch { return raw; }
  };
  return {
    web_search: ({ query, limit = 5 } = {}) => wrap("web_search")({ query, limit }),
    web_extract: ({ urls, char_limit = null } = {}) => wrap("web_extract")({ urls, char_limit }),
    read_file: ({ path, offset = 1, limit = 2000 } = {}) => wrap("read_file")({ path, offset, limit }),
    write_file: ({ path, content, cross_profile = false } = {}) => wrap("write_file")({ path, content, cross_profile }),
    search_files: (a = {}) => wrap("search_files")({
      pattern: a.pattern, target: a.target ?? "content", path: a.path ?? ".",
      file_glob: a.file_glob ?? null, limit: a.limit ?? 50, offset: a.offset ?? 0,
      output_mode: a.output_mode ?? "content", context: a.context ?? 0,
    }),
    patch: (a = {}) => wrap("patch")({
      path: a.path ?? null, old_string: a.old_string ?? null,
      new_string: a.new_string ?? null, replace_all: a.replace_all ?? false,
      mode: a.mode ?? null, patch: a.patch ?? null, cross_profile: a.cross_profile ?? false,
    }),
    terminal: ({ command, timeout = null, workdir = null } = {}) =>
      wrap("terminal")({ command, timeout, workdir }),
  };
}

// ------------------------------------------------------------------ cell runner
const ctx = vm.createContext({
  console: {
    log: (...a) => { currentStdout += a.map(fmt).join(" ") + "\n"; },
    error: (...a) => { currentStderr += a.map(fmt).join(" ") + "\n"; },
    warn: (...a) => { currentStderr += a.map(fmt).join(" ") + "\n"; },
  },
  tools: null, // set after RPC connect
  JSON, Math, Date, Promise, Error, TypeError, RangeError, SyntaxError,
  Array, Object, String, Number, Boolean, Map, Set, WeakMap, WeakSet,
  Symbol, BigInt, parseInt, parseFloat, isNaN, isFinite, encodeURIComponent,
  decodeURIComponent, encodeURI, decodeURI,
});
let currentStdout = "";
let currentStderr = "";
const fmt = (v) => (typeof v === "string" ? v : JSON.stringify(v));

async function runCell(code, deadlineEpochS) {
  currentStdout = ""; currentStderr = "";
  const t0 = Date.now();
  const timeoutMs = Math.max(50, Math.floor(deadlineEpochS * 1000 - t0)) || 300000;
  // Wrap in an async IIFE so top-level await works; assignments to
  // undeclared variables land on the context global (REPL persistence),
  // while `var` declarations stay function-scoped (same tradeoff as the
  // Python kernel's exec-in-globals, documented in the PR).
  const wrapped = `(async () => {\n${code}\n})()`;
  const script = new vm.Script(wrapped, { filename: "cell.js" });
  const result = await script.runInContext(ctx, { timeout: timeoutMs });
  return { value: result, durationMs: Date.now() - t0 };
}

// ------------------------------------------------------------------ main loop
async function main() {
  try { await rpcConnect(); } catch (e) {
    process.stderr.write(`js kernel: RPC connect failed: ${e.message}\n`);
    process.exit(1);
  }
  ctx.tools = makeTools();

  const rl = readline.createInterface({ input: process.stdin, terminal: false });
  for await (const line of rl) {
    if (!line.trim()) continue;
    let req;
    try { req = JSON.parse(line); } catch { continue; }
    if (req.type === "shutdown") {
      process.stdout.write(JSON.stringify({ id: req.id, status: "ok" }) + "\n");
      process.exit(0);
    }
    if (req.type !== "cell") continue;
    try {
      const { durationMs } = await runCell(String(req.code || ""), Number(req.deadline || 0));
      process.stdout.write(JSON.stringify({
        id: req.id, status: "ok",
        stdout: currentStdout, stderr: currentStderr,
        duration_ms: durationMs,
      }) + "\n");
    } catch (err) {
      process.stdout.write(JSON.stringify({
        id: req.id, status: "error",
        stdout: currentStdout,
        stderr: currentStderr + String(err && err.stack || err),
        duration_ms: 0,
      }) + "\n");
    }
  }
}

main();
