// Ferramentas Shodan do TARS, uma por endpoint documentado em developer.shodan.io (REST, OpenAPI,
// Trends) e na CVEDB. Nomes curtos e agrupados por prefixo, porque o Hermes já soma `mcp__shodan__`:
// o modelo vê `mcp__shodan__search`, `mcp__shodan__host`, `mcp__shodan__alert_create`...
//
// Grupos: núcleo (search, count, host, domain, cve: ficam sempre visíveis no Hermes), query_*, ssl,
// dns_*, ports/protocols, cve_*/cpe_list/euvd/ghsa, scan_*, alert_*, notifier_*, saved_*, account_*,
// trends_*, data_*/org_*. Só GET é leitura; o resto (16 ferramentas) pede aprovação no Hermes.
// A chave vem de SHODAN_API_KEY e nunca aparece em respostas ou erros.

const KEY = process.env.SHODAN_API_KEY || "";
const API = "https://api.shodan.io";
const CVEDB = "https://cvedb.shodan.io";
const TRENDS = "https://trends.shodan.io/api/v1";

const str = (description) => ({ type: "string", description });
const int = (description) => ({ type: "integer", description });
const bool = (description) => ({ type: "boolean", description });
const AUTH = bool("Obrigatório true: confirma que o usuário é dono do alvo ou tem autorização por escrito para escaneá-lo.");
const QUERY = str("Busca Shodan com filtros separados por espaço, ex.: product:OpenSSH country:BR port:22. Sem AND/OR; para alternativas use vírgula no filtro (port:22,2222).");

// path: segmentos {nome} vêm de args; query: args na query string; body/form: corpo; handler: resposta resumida.
const TOOLS = [
  // --- Núcleo (sempre visível) ---
  { name: "search", base: API, method: "GET", path: "/shodan/host/search",
    description: "Shodan search: lista hosts/servidores expostos que batem com a busca (IP, porta, org, produto, país, vulns). Gasta 1 query credit com filtro. Para só contar, use count.",
    props: { query: QUERY, limit: int("Quantos resultados mostrar, padrão 10, máx. 100"), page: int("Página de 100 resultados, padrão 1 (página > 1 gasta crédito)"),
             facets: str("Ranking opcional, ex.: country:5,org:5") },
    required: ["query"], handler: searchHandler },
  { name: "count", base: API, method: "GET", path: "/shodan/host/count",
    description: "Shodan count: QUANTOS hosts batem com a busca e o ranking por facets (país, org, porta, produto). Grátis. Primeira escolha para 'quantos' e 'quais os principais'.",
    props: { query: QUERY, facets: str("Ranking, ex.: country:10,org:5,port,product") },
    required: ["query"], handler: countHandler },
  { name: "host", base: API, method: "GET", path: "/shodan/host/{ip}",
    description: "Shodan host: tudo sobre UM IP (portas abertas, serviços e versões, org, ASN, país, vulns, hostnames). Grátis. history=true inclui banners antigos.",
    props: { ip: str("Endereço IP, ex.: 8.8.8.8"), history: bool("Incluir banners antigos"), raw: bool("Devolver os banners completos em vez do resumo") },
    required: ["ip"], handler: hostHandler },
  { name: "domain", base: API, method: "GET", path: "/dns/domain/{domain}",
    description: "Shodan DNS de domínio: subdomínios e registros (A, MX, TXT...) de um domínio. Gasta 1 query credit.",
    props: { domain: str("Domínio, ex.: exemplo.com.br"), type: str("Filtrar tipo: A, AAAA, CNAME, NS, SOA, MX ou TXT"), history: bool("Incluir registros antigos"), page: int("Página") },
    required: ["domain"], query: ["history", "type", "page"], handler: domainHandler },
  { name: "cve", base: CVEDB, method: "GET", path: "/cve/{cve_id}", nokey: true,
    description: "Shodan CVEDB: detalhes de UMA CVE (resumo, CVSS, EPSS, se está no KEV da CISA, produtos afetados). Grátis.",
    props: { cve_id: str("ID da CVE, ex.: CVE-2021-44228") }, required: ["cve_id"], handler: cveHandler },

  // --- Sintaxe de busca ---
  { name: "query_parse", base: API, method: "GET", path: "/shodan/host/search/tokens",
    description: "Shodan: confere a sintaxe de uma busca (filtros e termos reconhecidos) sem gastar crédito.",
    props: { query: str("Busca Shodan a analisar") }, required: ["query"], query: ["query"] },
  { name: "query_filters", base: API, method: "GET", path: "/shodan/host/search/filters",
    description: "Shodan: lista os filtros de busca aceitos (port, net, org, product, ssl.cert.subject.cn, http.title...).", props: {} },
  { name: "query_facets", base: API, method: "GET", path: "/shodan/host/search/facets",
    description: "Shodan: lista os facets aceitos para ranking (country, org, port, product, vuln...).", props: {} },

  // --- Certificados e DNS ---
  { name: "ssl", base: API, method: "GET", path: "/shodan/host/search",
    description: "Shodan SSL/TLS: certificados vistos para um domínio (CN, emissor, validade, IP e porta). Gasta 1 query credit.",
    props: { domain: str("Domínio, ex.: exemplo.com"), limit: int("Máximo de certificados, padrão 10") }, required: ["domain"], handler: sslHandler },
  { name: "dns_resolve", base: API, method: "GET", path: "/dns/resolve",
    description: "Shodan DNS: resolve nomes de host para IPs. Grátis.",
    props: { hostnames: str("Nomes separados por vírgula") }, required: ["hostnames"], query: ["hostnames"] },
  { name: "dns_reverse", base: API, method: "GET", path: "/dns/reverse",
    description: "Shodan DNS reverso: nomes de host de IPs. Grátis.",
    props: { ips: str("IPs separados por vírgula") }, required: ["ips"], query: ["ips"] },
  { name: "ports", base: API, method: "GET", path: "/shodan/ports", description: "Shodan: portas que o Shodan rastreia na Internet.", props: {} },
  { name: "protocols", base: API, method: "GET", path: "/shodan/protocols", description: "Shodan: protocolos aceitos em scans sob demanda.", props: {} },

  // --- Vulnerabilidades (CVEDB, grátis) ---
  { name: "cve_list", base: CVEDB, method: "GET", path: "/cves", nokey: true,
    description: "Shodan CVEDB: lista CVEs de um produto ou CPE, com filtro de KEV e ordenação por EPSS. Grátis.",
    props: { product: str("Produto, ex.: nginx"), cpe23: str("CPE 2.3, ex.: cpe:2.3:a:apache:http_server:2.4.49"), is_kev: bool("Só CVEs no catálogo KEV"),
             sort_by_epss: bool("Ordenar por EPSS"), start_date: str("Desde (AAAA-MM-DD)"), end_date: str("Até (AAAA-MM-DD)"),
             skip: int("Pular N"), limit: int("Máximo de itens, padrão 10"), count: bool("Só a contagem") },
    query: ["product", "cpe23", "is_kev", "sort_by_epss", "start_date", "end_date", "skip", "limit", "count"], defaults: { limit: 10 } },
  { name: "cpe_list", base: CVEDB, method: "GET", path: "/cpes", nokey: true,
    description: "Shodan CVEDB: CPEs 2.3 conhecidos de um produto (para usar em cve_list). Grátis.",
    props: { product: str("Produto, ex.: openssh"), skip: int("Pular N"), limit: int("Máximo de itens, padrão 20"), count: bool("Só a contagem") },
    required: ["product"], query: ["product", "skip", "limit", "count"], defaults: { limit: 20 } },
  { name: "euvd", base: CVEDB, method: "GET", path: "/euvd/{euvd_id}", nokey: true,
    description: "Shodan CVEDB: vulnerabilidade pelo ID da base europeia EUVD.", props: { euvd_id: str("ID EUVD, ex.: EUVD-2024-12345") }, required: ["euvd_id"] },
  { name: "ghsa", base: CVEDB, method: "GET", path: "/ghsa/{ghsa_id}", nokey: true,
    description: "Shodan CVEDB: vulnerabilidade pelo ID do GitHub Security Advisory.", props: { ghsa_id: str("ID GHSA, ex.: GHSA-jfh8-c2jp-5v3q") }, required: ["ghsa_id"] },

  // --- Scans sob demanda ---
  { name: "scan_request", base: API, method: "POST", path: "/shodan/scan", form: true,
    description: "Shodan: pede um scan ativo de IPs/redes AGORA. 1 scan credit por IP. Só alvos do usuário ou autorizados por escrito; exige authorized=true dado pelo usuário.",
    props: { ips: str("IPs ou CIDRs separados por vírgula"), authorized: AUTH },
    required: ["ips", "authorized"], formFields: ["ips"], guard: "authorized" },
  { name: "scan_internet", base: API, method: "POST", path: "/shodan/scan/internet", form: true,
    description: "Shodan: scan ativo da Internet inteira numa porta (só Enterprise). NÃO use para contar ou buscar: use count ou search.",
    props: { port: int("Porta"), protocol: str("Protocolo (veja protocols)"), authorized: AUTH },
    required: ["port", "protocol", "authorized"], formFields: ["port", "protocol"], guard: "authorized" },
  { name: "scan_list", base: API, method: "GET", path: "/shodan/scans",
    description: "Shodan: lista os scans sob demanda da conta.", props: { page: int("Página") }, query: ["page"] },
  { name: "scan_status", base: API, method: "GET", path: "/shodan/scan/{id}",
    description: "Shodan: status de um scan sob demanda (SUBMITTING, QUEUE, PROCESSING, DONE).", props: { id: str("ID do scan") }, required: ["id"] },

  // --- Alertas (monitoramento de redes do usuário) ---
  { name: "alert_list", base: API, method: "GET", path: "/shodan/alert/info", description: "Shodan Monitor: lista os alertas da conta.", props: {} },
  { name: "alert_info", base: API, method: "GET", path: "/shodan/alert/{id}/info", description: "Shodan Monitor: detalhes de um alerta.", props: { id: str("ID do alerta") }, required: ["id"] },
  { name: "alert_triggers", base: API, method: "GET", path: "/shodan/alert/triggers",
    description: "Shodan Monitor: gatilhos disponíveis (new_service, open_database, vulnerable, malware...).", props: {} },
  { name: "alert_create", base: API, method: "POST", path: "/shodan/alert",
    description: "Shodan Monitor: cria alerta que monitora IPs/redes do usuário.",
    props: { name: str("Nome do alerta"), ips: str("IPs ou CIDRs separados por vírgula"), expires: int("Expira em N segundos (opcional)") },
    required: ["name", "ips"],
    body: (a) => ({ name: a.name, filters: { ip: splitList(a.ips) }, ...(a.expires ? { expires: a.expires } : {}) }) },
  { name: "alert_edit", base: API, method: "POST", path: "/shodan/alert/{id}",
    description: "Shodan Monitor: troca os IPs/redes de um alerta.",
    props: { id: str("ID do alerta"), ips: str("IPs ou CIDRs separados por vírgula") }, required: ["id", "ips"],
    body: (a) => ({ filters: { ip: splitList(a.ips) } }) },
  { name: "alert_delete", base: API, method: "DELETE", path: "/shodan/alert/{id}", description: "Shodan Monitor: apaga um alerta.", props: { id: str("ID do alerta") }, required: ["id"] },
  { name: "alert_trigger_on", base: API, method: "PUT", path: "/shodan/alert/{id}/trigger/{trigger}",
    description: "Shodan Monitor: liga gatilhos num alerta.", props: { id: str("ID do alerta"), trigger: str("Gatilhos separados por vírgula") }, required: ["id", "trigger"] },
  { name: "alert_trigger_off", base: API, method: "DELETE", path: "/shodan/alert/{id}/trigger/{trigger}",
    description: "Shodan Monitor: desliga gatilhos num alerta.", props: { id: str("ID do alerta"), trigger: str("Gatilhos separados por vírgula") }, required: ["id", "trigger"] },
  { name: "alert_ignore", base: API, method: "PUT", path: "/shodan/alert/{id}/trigger/{trigger}/ignore/{service}",
    description: "Shodan Monitor: ignora um serviço (ip:porta) num gatilho.",
    props: { id: str("ID do alerta"), trigger: str("Gatilho"), service: str("ip:porta") }, required: ["id", "trigger", "service"] },
  { name: "alert_unignore", base: API, method: "DELETE", path: "/shodan/alert/{id}/trigger/{trigger}/ignore/{service}",
    description: "Shodan Monitor: volta a notificar um serviço (ip:porta) ignorado.",
    props: { id: str("ID do alerta"), trigger: str("Gatilho"), service: str("ip:porta") }, required: ["id", "trigger", "service"] },
  { name: "alert_notifier_add", base: API, method: "PUT", path: "/shodan/alert/{id}/notifier/{notifier_id}",
    description: "Shodan Monitor: liga um notificador a um alerta (ligue os gatilhos antes).", props: { id: str("ID do alerta"), notifier_id: str("ID do notificador; default = e-mail da conta") }, required: ["id", "notifier_id"] },
  { name: "alert_notifier_remove", base: API, method: "DELETE", path: "/shodan/alert/{id}/notifier/{notifier_id}",
    description: "Shodan Monitor: desliga um notificador de um alerta.", props: { id: str("ID do alerta"), notifier_id: str("ID do notificador") }, required: ["id", "notifier_id"] },

  // --- Notificadores ---
  { name: "notifier_list", base: API, method: "GET", path: "/notifier", description: "Shodan: lista os notificadores da conta.", props: {} },
  { name: "notifier_providers", base: API, method: "GET", path: "/notifier/provider", description: "Shodan: provedores de notificação e os campos de cada um.", props: {} },
  { name: "notifier_get", base: API, method: "GET", path: "/notifier/{id}", description: "Shodan: detalhes de um notificador.", props: { id: str("ID do notificador") }, required: ["id"] },
  { name: "notifier_create", base: API, method: "POST", path: "/notifier", form: true,
    description: "Shodan: cria notificador. args = campos do provedor (veja notifier_providers), ex.: {\"to\":\"eu@exemplo.com\"}.",
    props: { provider: str("email, slack, telegram, webhook..."), description: str("Descrição"), args: { type: "object", description: "Campos do provedor" } },
    required: ["provider", "description", "args"], formFields: ["provider", "description"], formSpread: "args" },
  { name: "notifier_update", base: API, method: "PUT", path: "/notifier/{id}", form: true,
    description: "Shodan: atualiza os campos de um notificador.", props: { id: str("ID do notificador"), args: { type: "object", description: "Campos do provedor" } },
    required: ["id", "args"], formSpread: "args" },
  { name: "notifier_delete", base: API, method: "DELETE", path: "/notifier/{id}", description: "Shodan: apaga um notificador.", props: { id: str("ID do notificador") }, required: ["id"] },

  // --- Buscas salvas da comunidade ---
  { name: "saved_queries", base: API, method: "GET", path: "/shodan/query",
    description: "Shodan: buscas salvas e compartilhadas pela comunidade (ideias de busca).",
    props: { page: int("Página (10 por página)"), sort: str("votes ou timestamp"), order: str("asc ou desc") }, query: ["page", "sort", "order"] },
  { name: "saved_queries_search", base: API, method: "GET", path: "/shodan/query/search",
    description: "Shodan: procura no diretório de buscas salvas.", props: { query: str("Termo"), page: int("Página") }, required: ["query"], query: ["query", "page"] },
  { name: "saved_queries_tags", base: API, method: "GET", path: "/shodan/query/tags",
    description: "Shodan: tags populares do diretório de buscas.", props: { size: int("Quantidade, padrão 10") }, query: ["size"] },

  // --- Conta ---
  { name: "account_plan", base: API, method: "GET", path: "/api-info", description: "Shodan créditos: quantos query credits e scan credits restam, plano e limites da conta. Use para 'quantos créditos'.", props: {} },
  { name: "account_profile", base: API, method: "GET", path: "/account/profile", description: "Shodan perfil da conta: nome e data de criação (NÃO mostra créditos de busca; para isso use account_plan).", props: {} },
  { name: "my_ip", base: API, method: "GET", path: "/tools/myip", description: "Shodan: IP público de saída do TARS.", props: {} },
  { name: "http_headers", base: API, method: "GET", path: "/tools/httpheaders", description: "Shodan: cabeçalhos HTTP que este cliente envia.", props: {} },

  // --- Trends (Enterprise) ---
  { name: "trends_search", base: TRENDS, method: "GET", path: "/search",
    description: "Shodan Trends: série mês a mês de uma busca (Enterprise).", props: { query: str("Busca"), facets: str("Facets, ex.: country:10") },
    required: ["query"], query: ["query", "facets"] },
  { name: "trends_filters", base: TRENDS, method: "GET", path: "/search/filters", description: "Shodan Trends: filtros aceitos.", props: {} },
  { name: "trends_facets", base: TRENDS, method: "GET", path: "/search/facets", description: "Shodan Trends: facets aceitos.", props: {} },

  // --- Dados em massa e organização (Enterprise) ---
  { name: "data_datasets", base: API, method: "GET", path: "/shodan/data", description: "Shodan: datasets de dados em massa (Enterprise).", props: {} },
  { name: "data_files", base: API, method: "GET", path: "/shodan/data/{dataset}", description: "Shodan: arquivos de um dataset (Enterprise).",
    props: { dataset: str("Nome do dataset, ex.: raw-daily") }, required: ["dataset"] },
  { name: "org_info", base: API, method: "GET", path: "/org", description: "Shodan: organização Enterprise (membros, domínios).", props: {} },
  { name: "org_member_add", base: API, method: "PUT", path: "/org/member/{user}", description: "Shodan: adiciona membro à organização (Enterprise).",
    props: { user: str("Usuário ou e-mail"), notify: bool("Avisar por e-mail") }, required: ["user"], query: ["notify"] },
  { name: "org_member_remove", base: API, method: "DELETE", path: "/org/member/{user}", description: "Shodan: remove membro da organização (Enterprise).",
    props: { user: str("Usuário ou e-mail") }, required: ["user"] },
];

// Nomes antigos (upstream e versão anterior) continuam funcionando para clientes MCP diretos.
const LEGACY = {
  get_host_info: ["host"], search_shodan: ["search"], search_iot_devices: ["search", (a) => ({ ...a, query: [a.device_type, a.country ? `country:${a.country}` : ""].filter(Boolean).join(" ") })],
  scan_network_range: ["search", (a) => ({ ...a, query: `net:${a.cidr}` })], get_ssl_info: ["ssl"],
  host_count: ["count"], host_search_page: ["search"], host_history: ["host"], search_tokens: ["query_parse"],
  search_filters: ["query_filters"], search_facets: ["query_facets"], cves: ["cve_list"], cpes: ["cpe_list"],
  scans_list: ["scan_list"], alerts_list: ["alert_list"], alert_trigger_enable: ["alert_trigger_on"],
  alert_trigger_disable: ["alert_trigger_off"], alert_ignore_service: ["alert_ignore"], alert_unignore_service: ["alert_unignore"],
  notifiers_list: ["notifier_list"], api_info: ["account_plan"], dns_domain: ["domain"], datasets: ["data_datasets"], dataset_files: ["data_files"],
};

// Dicas para erros recorrentes, observadas nos testes com o plano dev.
const HINTS = {
  401: " (recurso exige outro plano ou liberação do Shodan)",
  403: " (recurso exige plano Enterprise)",
  404: " (sem dados no índice do Shodan para isso)",
  503: " (indisponibilidade temporária do Shodan; tente mais tarde)",
  524: " (a CVEDB demorou demais; use is_kev ou sort_by_epss, ou um limit menor)",
};

const BY_NAME = new Map(TOOLS.map((t) => [t.name, t]));

function splitList(v) { return String(v).split(",").map((s) => s.trim()).filter(Boolean); }

export function toolDefinitions() {
  return TOOLS.map((t) => ({
    name: t.name,
    description: t.description,
    inputSchema: { type: "object", properties: t.props, required: t.required || [] },
    // Só GET é leitura. Com trust: untrusted no Hermes, as demais (scan, alertas, notificadores) pedem aprovação humana.
    annotations: { readOnlyHint: t.method === "GET", destructiveHint: t.method === "DELETE" },
  }));
}

// Aceita o nome atual, um nome antigo, ou o nome com prefixo repetido (shodan_search, mcp__shodan__search).
function resolveName(name) {
  let n = String(name || "").replace(/^mcp__shodan__/, "");
  if (BY_NAME.has(n)) return [n, null];
  n = n.replace(/^shodan_/, "");
  if (BY_NAME.has(n)) return [n, null];
  if (LEGACY[n]) return LEGACY[n];
  return [null, null];
}

export function isLocalTool(name) { return resolveName(name)[0] !== null; }

// Listas longas (referências de CVE, subdomínios, portas) estouram o contexto do modelo: corta cada lista.
const MAX_ITEMS = 40;
function compact(v) {
  if (Array.isArray(v)) {
    if (v.length > 100 && v.every((x) => typeof x === "number")) return `${v.length} itens: ${v.join(",")}`;
    const max = v.every((x) => typeof x === "number") ? 100
      : v.every((x) => typeof x === "string") ? 100 : MAX_ITEMS;
    const head = v.slice(0, max).map(compact);
    return v.length > max ? [...head, `... mais ${v.length - max} itens omitidos`] : head;
  }
  if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, compact(x)]));
  if (typeof v === "string" && v.length > 3000) return v.slice(0, 3000) + " ...[texto cortado]";
  return v;
}

function result(obj, isError = false) {
  const text = typeof obj === "string" ? obj : JSON.stringify(compact(obj), null, 2);
  return { content: [{ type: "text", text: text.length > 20000 ? text.slice(0, 20000) + "\n...[truncado]" : text }], isError };
}

// Modelos pequenos mandam listas onde o schema pede texto, números como texto e "queries" no lugar de "query".
function normalizeArgs(t, args) {
  const a = { ...(args || {}) };
  for (const alias of ["queries", "q", "search", "term"]) {
    if (t.props.query && a.query === undefined && a[alias] !== undefined) { a.query = a[alias]; delete a[alias]; }
  }
  if (t.props.ip && a.ip === undefined && a.ip_address !== undefined) a.ip = a.ip_address;
  if (t.props.limit && a.limit === undefined && a.max_items !== undefined) a.limit = a.max_items;
  if (t.props.cve_id && a.cve_id === undefined) a.cve_id = a.cve ?? a.id;
  for (const [k, schema] of Object.entries(t.props)) {
    const v = a[k];
    if (v === undefined || v === null) continue;
    if (schema.type === "string" && Array.isArray(v)) a[k] = v.map(String).join(k === "query" ? " " : ",");
    else if (schema.type === "string" && typeof v !== "string" && typeof v !== "object") a[k] = String(v);
    else if (schema.type === "integer" && typeof v === "string" && /^\d+$/.test(v.trim())) a[k] = Number(v);
    else if (schema.type === "boolean" && typeof v === "string") a[k] = /^(true|1|sim|yes)$/i.test(v.trim());
  }
  return { ...(t.defaults || {}), ...a };
}

const COUNTRIES = { brasil: "BR", brazil: "BR", "estados unidos": "US", eua: "US", usa: "US", "united states": "US", portugal: "PT",
  argentina: "AR", alemanha: "DE", germany: "DE", china: "CN", russia: "RU", "rússia": "RU", india: "IN", "índia": "IN", japao: "JP", "japão": "JP", japan: "JP",
  franca: "FR", "frança": "FR", france: "FR", "reino unido": "GB", "united kingdom": "GB", uk: "GB", mexico: "MX", "méxico": "MX", chile: "CL", colombia: "CO", "colômbia": "CO" };

// Conserta erros comuns de sintaxe antes de gastar crédito. Devolve { query, notes } ou { error }.
export function cleanQuery(raw) {
  let q = String(raw || "").trim();
  const notes = [];
  if (!q) return { error: "Busca vazia. Exemplo: product:nginx country:BR" };
  if (/\s(OR|\|\|)\s/i.test(q) || /^\(|\)\s*$/.test(q)) {
    return { error: "O plano atual não aceita OR nem parênteses. Faça uma busca por alternativa, ou use vírgula dentro do filtro (ex.: port:22,2222 ou country:BR,AR)." };
  }
  if (/\s(AND|&&)\s/i.test(q)) { q = q.replace(/\s+(AND|&&)\s+/gi, " "); notes.push("AND removido: espaço já combina os termos."); }
  if (/,\s+/.test(q)) { q = q.replace(/\s*,\s+/g, " "); notes.push("Vírgula seguida de espaço virou separador de filtros."); }
  if (/\bsite:/i.test(q)) { q = q.replace(/\bsite:/gi, "hostname:"); notes.push("site: não existe no Shodan; usei hostname:."); }
  q = q.replace(/\bcountry:("?)([^",\s][^"]*?)\1(?=\s|$)/gi, (m, quote, name) => {
    const code = COUNTRIES[name.toLowerCase()];
    if (!code) return m;
    notes.push(`country:${name} virou country:${code} (o filtro usa código ISO de 2 letras).`);
    return `country:${code}`;
  });
  return { query: q.replace(/\s+/g, " ").trim(), notes };
}

async function request(t, args, overrides = {}) {
  const path = (overrides.path || t.path).replace(/\{(\w+)\}/g, (_, k) => encodeURIComponent(String(args[k])));
  const url = new URL(t.base + path);
  if (!t.nokey) url.searchParams.set("key", KEY);
  const params = overrides.params || Object.fromEntries((t.query || []).map((q) => [q, args[q]]));
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "" && v !== null) url.searchParams.set(k, String(v));

  const init = { method: t.method, headers: { Accept: "application/json" }, signal: AbortSignal.timeout(t.base === CVEDB ? 150000 : 60000) };
  if (t.body) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(t.body(args));
  } else if (t.form) {
    const form = new URLSearchParams();
    for (const f of t.formFields || []) if (args[f] !== undefined) form.set(f, String(args[f]));
    if (t.formSpread && args[t.formSpread] && typeof args[t.formSpread] === "object") {
      for (const [k, v] of Object.entries(args[t.formSpread])) form.set(k, String(v));
    }
    init.headers["Content-Type"] = "application/x-www-form-urlencoded";
    init.body = form.toString();
  }

  let res, text;
  try {
    res = await fetch(url, init);
    text = await res.text();
  } catch (err) {
    return { error: `Falha de rede ao chamar o Shodan (${t.method} ${t.path}): ${err.name}` };
  }
  let data;
  try { data = text ? JSON.parse(text) : {}; } catch { data = text; }
  if (res.ok && /^\s*</.test(text)) return { error: `Resposta inesperada (HTML) em ${t.method} ${t.path}; o endpoint pode ter mudado.` };
  if (!res.ok) {
    const msg = (data && data.error) || (typeof data === "string" ? data.slice(0, 300) : JSON.stringify(data).slice(0, 300));
    return { error: `Shodan respondeu ${res.status}: ${msg}${HINTS[res.status] || ""}`, status: res.status };
  }
  return { data };
}

const clean = (o) => Object.fromEntries(Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== "" && !(Array.isArray(v) && v.length === 0)));

function summarizeBanner(m) {
  return clean({
    ip: m.ip_str, port: m.port, transport: m.transport, org: m.org, isp: m.isp, asn: m.asn,
    country: m.location?.country_code, city: m.location?.city,
    hostnames: (m.hostnames || []).slice(0, 5), domains: (m.domains || []).slice(0, 5),
    product: m.product, version: m.version, http_title: m.http?.title, http_server: m.http?.server,
    ssl_cn: m.ssl?.cert?.subject?.CN, vulns: m.vulns ? Object.keys(m.vulns).slice(0, 10) : undefined,
    tags: m.tags, seen: m.timestamp ? String(m.timestamp).slice(0, 10) : undefined,
  });
}

function facetsOf(data) {
  if (!data.facets) return undefined;
  return Object.fromEntries(Object.entries(data.facets).map(([k, rows]) => [k, rows.map((r) => `${r.value}: ${r.count}`)]));
}

async function searchHandler(t, a) {
  const cq = cleanQuery(a.query);
  if (cq.error) return result(cq.error, true);
  const limit = Math.min(Math.max(Number(a.limit) || 10, 1), 100);
  const r = await request(t, a, { params: { query: cq.query, facets: a.facets, page: a.page } });
  if (r.error) return result(`${r.error}\nBusca enviada: ${cq.query}`, true);
  return result(clean({
    query: cq.query, notes: cq.notes, total: r.data.total, shown: Math.min(limit, (r.data.matches || []).length),
    facets: facetsOf(r.data), matches: (r.data.matches || []).slice(0, limit).map(summarizeBanner),
  }));
}

async function countHandler(t, a) {
  const cq = cleanQuery(a.query);
  if (cq.error) return result(cq.error, true);
  const r = await request(t, a, { params: { query: cq.query, facets: a.facets } });
  if (r.error) return result(`${r.error}\nBusca enviada: ${cq.query}`, true);
  return result(clean({ query: cq.query, notes: cq.notes, total: r.data.total, facets: facetsOf(r.data) }));
}

async function hostHandler(t, a) {
  const ip = String(a.ip).trim();
  let note;
  let r = await request(t, { ...a, ip }, { params: { history: a.history ? "true" : undefined } });
  if (r.error && r.status === 404 && a.history) {
    // O plano dev responde 404 para history=true em qualquer IP: devolve o estado atual e avisa.
    note = "Histórico indisponível neste plano Shodan; mostrando só os dados atuais.";
    a = { ...a, history: false };
    r = await request(t, { ...a, ip }, { params: {} });
  }
  if (r.error) {
    if (r.status === 404) return result(`O Shodan não tem dados indexados para ${ip}. Isso não prova que nada está aberto; o IP pode não ter sido coletado.`, true);
    return result(r.error, true);
  }
  const d = r.data;
  if (a.raw) return result(d);
  const services = (d.data || []).map((b) => clean({
    port: b.port, transport: b.transport, product: b.product, version: b.version, http_title: b.http?.title,
    ssl_cn: b.ssl?.cert?.subject?.CN, seen: b.timestamp ? String(b.timestamp).slice(0, 10) : undefined,
  }));
  return result(clean({
    note, ip: d.ip_str, org: d.org, isp: d.isp, asn: d.asn, country: d.country_name, city: d.city,
    hostnames: d.hostnames, domains: d.domains, os: d.os, ports: d.ports, tags: d.tags,
    vulns: d.vulns ? (Array.isArray(d.vulns) ? d.vulns : Object.keys(d.vulns)) : undefined,
    last_update: d.last_update, services: a.history ? services : services.slice(0, 30),
  }));
}

async function domainHandler(t, a) {
  const r = await request(t, { ...a, domain: String(a.domain).trim().replace(/^https?:\/\//, "").replace(/\/.*$/, "") });
  if (r.error) return result(r.error, true);
  const d = r.data;
  const records = (d.data || []).slice(0, 60).map((x) => clean({ name: x.subdomain ? `${x.subdomain}.${d.domain}` : d.domain, type: x.type, value: x.value, last_seen: x.last_seen?.slice(0, 10) }));
  return result(clean({ domain: d.domain, subdomains: d.subdomains, tags: d.tags, records, more: d.more }));
}

async function cveHandler(t, a) {
  const id = String(a.cve_id).trim().toUpperCase();
  const r = await request(t, { ...a, cve_id: id });
  if (r.error) return result(r.status === 404 ? `CVE ${id} não encontrada na CVEDB.` : r.error, true);
  const d = r.data;
  return result(clean({
    cve_id: d.cve_id, summary: d.summary, cvss: d.cvss, cvss_v3: d.cvss_v3, cvss_v2: d.cvss_v2, epss: d.epss, ranking_epss: d.ranking_epss,
    kev: d.kev, propose_action: d.propose_action, ransomware_campaign: d.ransomware_campaign,
    published: d.published_time, cpes: (d.cpes || []).slice(0, 15), references: (d.references || []).slice(0, 8),
  }));
}

async function sslHandler(t, a) {
  const domain = String(a.domain).trim().replace(/^https?:\/\//, "").replace(/\/.*$/, "");
  const limit = Math.min(Math.max(Number(a.limit) || 10, 1), 100);
  const r = await request(t, a, { params: { query: `ssl:"${domain}"` } });
  if (r.error) return result(r.error, true);
  const certs = (r.data.matches || []).slice(0, limit).map((m) => clean({
    ip: m.ip_str, port: m.port, cn: m.ssl?.cert?.subject?.CN, issuer: m.ssl?.cert?.issuer?.O || m.ssl?.cert?.issuer?.CN,
    expires: m.ssl?.cert?.expires, expired: m.ssl?.cert?.expired, versions: m.ssl?.versions, seen: m.timestamp?.slice(0, 10),
  }));
  return result(clean({ domain, total: r.data.total, certificates: certs }));
}

export async function callLocalTool(name, rawArgs = {}) {
  const [resolved, transform] = resolveName(name);
  const t = BY_NAME.get(resolved);
  if (!t) return result(`Ferramenta Shodan desconhecida: ${name}`, true);
  let args = normalizeArgs(t, transform ? transform(rawArgs || {}) : rawArgs);
  for (const r of t.required || []) {
    if (args[r] === undefined || args[r] === "") return result(`Parâmetro obrigatório ausente: ${r}`, true);
  }
  if (t.guard && args[t.guard] !== true) {
    return result("Recusado: confirme authorized=true somente se o alvo for do usuário ou houver autorização por escrito para escaneá-lo.", true);
  }
  if (t.handler) return t.handler(t, args);
  const r = await request(t, args);
  return r.error ? result(r.error, true) : result(r.data);
}
