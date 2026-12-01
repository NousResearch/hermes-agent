// Ponte HTTP -> stdio para o MCP Shodan (a imagem upstream só fala stdio e usa o SDK 0.7, sem
// transporte HTTP). Implementa o mínimo do Streamable HTTP que o cliente MCP do Hermes usa:
// POST /mcp com JSON-RPC, resposta em application/json; GET /mcp devolve 405 (sem stream SSE).
// Um único processo filho atende todas as requisições; ids são remapeados para não colidir.
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { createInterface } from "node:readline";
import { callLocalTool, isLocalTool, toolDefinitions } from "./shodan-tools.mjs";

const PORT = Number(process.env.BRIDGE_PORT || 8062);
const TIMEOUT_MS = Number(process.env.BRIDGE_TIMEOUT_MS || 120000);

const child = spawn("node", ["/app/build/index.js"], { stdio: ["pipe", "pipe", "inherit"] });
child.on("exit", (code) => { console.error(`shodan-mcp saiu (${code}); encerrando a ponte`); process.exit(1); });

const pending = new Map();
let nextId = 1;

createInterface({ input: child.stdout }).on("line", (line) => {
  let msg;
  try { msg = JSON.parse(line); } catch { return; }
  const entry = msg && msg.id !== undefined ? pending.get(msg.id) : undefined;
  if (!entry) return;  // notificações do servidor (logs/progresso) não têm destino aqui
  pending.delete(msg.id);
  clearTimeout(entry.timer);
  entry.resolve({ ...msg, id: entry.originalId });
});

// tools/list soma as tools do upstream às de shodan-tools.mjs; tools/call das nossas não passa pelo filho.
async function forward(msg) {
  if (msg.method === "tools/call" && isLocalTool(msg.params?.name)) {
    return { jsonrpc: "2.0", id: msg.id, result: await callLocalTool(msg.params.name, msg.params.arguments || {}) };
  }
  const reply = await forwardToChild(msg);
  if (msg.method === "tools/list" && reply?.result?.tools) {
    // As 5 do upstream só leem o índice (host/{ip} e host/search); o SDK 0.7 não anota isso.
    const upstream = reply.result.tools.map((t) => ({ ...t, annotations: { readOnlyHint: true, ...(t.annotations || {}) } }));
    reply.result.tools = [...upstream, ...toolDefinitions()];
  }
  return reply;
}

function forwardToChild(msg) {
  if (msg.id === undefined || msg.id === null) {  // notificação: não espera resposta
    child.stdin.write(JSON.stringify(msg) + "\n");
    return Promise.resolve(null);
  }
  const id = nextId++;
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      resolve({ jsonrpc: "2.0", id: msg.id, error: { code: -32001, message: "timeout no servidor Shodan" } });
    }, TIMEOUT_MS);
    pending.set(id, { resolve, timer, originalId: msg.id });
    child.stdin.write(JSON.stringify({ ...msg, id }) + "\n");
  });
}

function send(res, status, body) {
  res.writeHead(status, body === undefined ? {} : { "Content-Type": "application/json" });
  res.end(body === undefined ? undefined : JSON.stringify(body));
}

createServer((req, res) => {
  const path = req.url.split("?")[0];
  if (path === "/health") return send(res, 200, { ok: true });
  if (path !== "/mcp") return send(res, 404, { error: "not found" });
  if (req.method === "DELETE") return send(res, 200, {});
  if (req.method !== "POST") return send(res, 405, { error: "method not allowed" });
  let raw = "";
  req.setEncoding("utf8");
  req.on("data", (c) => { raw += c; if (raw.length > 1_000_000) req.destroy(); });
  req.on("end", async () => {
    let body;
    try { body = JSON.parse(raw); } catch {
      return send(res, 400, { jsonrpc: "2.0", id: null, error: { code: -32700, message: "parse error" } });
    }
    const batch = Array.isArray(body);
    const replies = (await Promise.all((batch ? body : [body]).map(forward))).filter(Boolean);
    if (replies.length === 0) return send(res, 202);
    send(res, 200, batch ? replies : replies[0]);
  });
}).listen(PORT, "0.0.0.0", () => console.error(`ponte MCP Shodan em :${PORT}/mcp`));
