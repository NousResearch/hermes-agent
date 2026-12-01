// Servidor MCP do Shodan para o TARS, em HTTP (Streamable HTTP mínimo que o cliente MCP do Hermes usa):
// POST /mcp com JSON-RPC, resposta em application/json; GET /mcp devolve 405 (sem stream SSE).
// Todas as ferramentas vêm de shodan-tools.mjs. O servidor stdio da imagem upstream não é mais usado:
// as 5 ferramentas dele viraram search/host/ssl, e os nomes antigos continuam aceitos como apelidos.
import { createServer } from "node:http";
import { callLocalTool, isLocalTool, toolDefinitions } from "./shodan-tools.mjs";

const PORT = Number(process.env.BRIDGE_PORT || 8062);
const PROTOCOL = "2025-03-26";

async function handle(msg) {
  const { id, method, params } = msg || {};
  const reply = (result) => ({ jsonrpc: "2.0", id, result });
  const fail = (code, message) => ({ jsonrpc: "2.0", id, error: { code, message } });
  if (id === undefined || id === null) return null;  // notificações (initialized, cancelled): sem resposta
  switch (method) {
    case "initialize":
      return reply({
        protocolVersion: params?.protocolVersion || PROTOCOL,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: "tars-shodan", version: "2.0.0" },
        instructions: "Shodan: count (quantos, grátis), search (listar hosts), host (um IP), domain (DNS de domínio), cve (uma CVE). Demais grupos: query_*, ssl, dns_*, cve_list, scan_*, alert_*, notifier_*, account_*, trends_*.",
      });
    case "ping":
      return reply({});
    case "tools/list":
      return reply({ tools: toolDefinitions() });
    case "tools/call": {
      const name = params?.name;
      if (!isLocalTool(name)) return fail(-32602, `Ferramenta desconhecida: ${name}`);
      try {
        return reply(await callLocalTool(name, params?.arguments || {}));
      } catch (err) {
        return reply({ content: [{ type: "text", text: `Erro interno na ferramenta ${name}: ${err?.message || err}` }], isError: true });
      }
    }
    case "resources/list":
      return reply({ resources: [] });
    case "prompts/list":
      return reply({ prompts: [] });
    default:
      return fail(-32601, `Método não suportado: ${method}`);
  }
}

function send(res, status, body) {
  res.writeHead(status, body === undefined ? {} : { "Content-Type": "application/json" });
  res.end(body === undefined ? undefined : JSON.stringify(body));
}

createServer((req, res) => {
  const path = req.url.split("?")[0];
  if (path === "/health") return send(res, 200, { ok: true, tools: toolDefinitions().length });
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
    const replies = (await Promise.all((batch ? body : [body]).map(handle))).filter(Boolean);
    if (replies.length === 0) return send(res, 202);
    send(res, 200, batch ? replies : replies[0]);
  });
}).listen(PORT, "0.0.0.0", () => console.error(`MCP Shodan (tars-shodan) em :${PORT}/mcp com ${toolDefinitions().length} ferramentas`));
