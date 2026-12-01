// Tools do Shodan que o servidor upstream (5 tools: host/{ip} e host/search) não cobre.
// Uma entrada por endpoint documentado em developer.shodan.io (REST, OpenAPI e Trends) e na CVEDB;
// nada aqui é inventado. A chave vem de SHODAN_API_KEY e nunca aparece em respostas ou erros.

const KEY = process.env.SHODAN_API_KEY || "";
const API = "https://api.shodan.io";
const CVEDB = "https://cvedb.shodan.io";
const TRENDS = "https://trends.shodan.io/api/v1";

const str = (description) => ({ type: "string", description });
const int = (description) => ({ type: "integer", description });
const bool = (description) => ({ type: "boolean", description });
const AUTH = bool("Obrigatório true: confirma que você é dono do alvo ou tem autorização por escrito para escaneá-lo.");

// path: segmentos {nome} vêm de args; query: args enviados na query string; body: monta o corpo JSON.
const TOOLS = [
  // --- Busca (api.shodan.io) ---
  { name: "shodan_host_count", base: API, method: "GET", path: "/shodan/host/count",
    description: "Responde QUANTOS hosts/servidores existem para uma busca (ex.: product:OpenSSH country:BR), sem gastar crédito. Use facets para ranking, ex.: country:10,org:5. Primeira escolha para perguntas de quantidade.",
    props: { query: str("Busca Shodan, ex.: product:nginx country:BR"), facets: str("Facets separados por vírgula, ex.: country:10,port") },
    required: ["query"], query: ["query", "facets"] },
  { name: "shodan_search_facets", base: API, method: "GET", path: "/shodan/host/search/facets",
    description: "Lista os facets aceitos pelas buscas (country, org, port, product, vuln...).", props: {} },
  { name: "shodan_search_filters", base: API, method: "GET", path: "/shodan/host/search/filters",
    description: "Lista os filtros de busca aceitos (port:, net:, ssl.cert.subject.cn:, http.title:...).", props: {} },
  { name: "shodan_search_tokens", base: API, method: "GET", path: "/shodan/host/search/tokens",
    description: "Quebra uma busca em filtros e termos, para depurar a sintaxe antes de gastar créditos.",
    props: { query: str("Busca Shodan a analisar") }, required: ["query"], query: ["query"] },
  { name: "shodan_host_search_page", base: API, method: "GET", path: "/shodan/host/search",
    description: "Busca paginada com facets e campos escolhidos. Gasta 1 query credit se tiver filtro ou página > 1.",
    props: { query: str("Busca Shodan"), facets: str("Facets, ex.: country:5"), page: int("Página (100 resultados por página), padrão 1"),
             minify: bool("Resumir banners (padrão true)"), fields: str("Campos separados por vírgula, ex.: ip_str,port,org,http.title") },
    required: ["query"], query: ["query", "facets", "page", "minify", "fields"] },
  { name: "shodan_host_history", base: API, method: "GET", path: "/shodan/host/{ip}",
    description: "Detalhes de um IP com opções que get_host_info não expõe: histórico de banners e modo resumido.",
    props: { ip: str("Endereço IP"), history: bool("Incluir banners antigos"), minify: bool("Só portas e dados gerais") },
    required: ["ip"], query: ["history", "minify"] },
  { name: "shodan_ports", base: API, method: "GET", path: "/shodan/ports",
    description: "Lista as portas que o Shodan rastreia na Internet.", props: {} },
  { name: "shodan_protocols", base: API, method: "GET", path: "/shodan/protocols",
    description: "Lista os protocolos aceitos em scans sob demanda.", props: {} },

  // --- Scans sob demanda ---
  { name: "shodan_scan_request", base: API, method: "POST", path: "/shodan/scan", form: true,
    description: "Pede ao Shodan um scan sob demanda de IPs/redes. Gasta 1 scan credit por IP. SÓ para alvos próprios ou autorizados por escrito; exige authorized=true.",
    props: { ips: str("IPs ou CIDRs separados por vírgula"), authorized: AUTH },
    required: ["ips", "authorized"], formFields: ["ips"], guard: "authorized" },
  { name: "shodan_scan_internet", base: API, method: "POST", path: "/shodan/scan/internet", form: true,
    description: "NÃO use para contar ou buscar (use shodan_host_count/search_shodan). Pede um scan ativo da Internet inteira numa porta; só pesquisadores com licença Enterprise liberada pelo Shodan; exige authorized=true dado pelo usuário.",
    props: { port: int("Porta"), protocol: str("Protocolo (veja shodan_protocols)"), authorized: AUTH },
    required: ["port", "protocol", "authorized"], formFields: ["port", "protocol"], guard: "authorized" },
  { name: "shodan_scans_list", base: API, method: "GET", path: "/shodan/scans",
    description: "Lista os scans sob demanda da conta.", props: { page: int("Página") }, query: ["page"] },
  { name: "shodan_scan_status", base: API, method: "GET", path: "/shodan/scan/{id}",
    description: "Status de um scan sob demanda (SUBMITTING, QUEUE, PROCESSING, DONE).",
    props: { id: str("ID do scan") }, required: ["id"] },

  // --- Alertas de rede (monitoramento de IPs próprios) ---
  { name: "shodan_alert_create", base: API, method: "POST", path: "/shodan/alert",
    description: "Cria um alerta que monitora IPs/redes no Shodan. Use só para redes próprias ou autorizadas.",
    props: { name: str("Nome do alerta"), ips: str("IPs ou CIDRs separados por vírgula"), expires: int("Expira em N segundos (opcional)") },
    required: ["name", "ips"],
    body: (a) => ({ name: a.name, filters: { ip: splitList(a.ips) }, ...(a.expires ? { expires: a.expires } : {}) }) },
  { name: "shodan_alert_info", base: API, method: "GET", path: "/shodan/alert/{id}/info",
    description: "Detalhes de um alerta.", props: { id: str("ID do alerta") }, required: ["id"] },
  { name: "shodan_alerts_list", base: API, method: "GET", path: "/shodan/alert/info",
    description: "Lista todos os alertas da conta.", props: {} },
  { name: "shodan_alert_edit", base: API, method: "POST", path: "/shodan/alert/{id}",
    description: "Troca os IPs/redes monitorados por um alerta.",
    props: { id: str("ID do alerta"), ips: str("IPs ou CIDRs separados por vírgula") }, required: ["id", "ips"],
    body: (a) => ({ filters: { ip: splitList(a.ips) } }) },
  { name: "shodan_alert_delete", base: API, method: "DELETE", path: "/shodan/alert/{id}",
    description: "Apaga um alerta.", props: { id: str("ID do alerta") }, required: ["id"] },
  { name: "shodan_alert_triggers", base: API, method: "GET", path: "/shodan/alert/triggers",
    description: "Lista os gatilhos disponíveis para alertas (malware, open_database, vulnerable, new_service...).", props: {} },
  { name: "shodan_alert_trigger_enable", base: API, method: "PUT", path: "/shodan/alert/{id}/trigger/{trigger}",
    description: "Liga gatilhos num alerta.", props: { id: str("ID do alerta"), trigger: str("Gatilhos separados por vírgula") }, required: ["id", "trigger"] },
  { name: "shodan_alert_trigger_disable", base: API, method: "DELETE", path: "/shodan/alert/{id}/trigger/{trigger}",
    description: "Desliga gatilhos num alerta.", props: { id: str("ID do alerta"), trigger: str("Gatilhos separados por vírgula") }, required: ["id", "trigger"] },
  { name: "shodan_alert_ignore_service", base: API, method: "PUT", path: "/shodan/alert/{id}/trigger/{trigger}/ignore/{service}",
    description: "Ignora um serviço (ip:porta) num gatilho do alerta.",
    props: { id: str("ID do alerta"), trigger: str("Gatilho"), service: str("ip:porta") }, required: ["id", "trigger", "service"] },
  { name: "shodan_alert_unignore_service", base: API, method: "DELETE", path: "/shodan/alert/{id}/trigger/{trigger}/ignore/{service}",
    description: "Volta a notificar um serviço (ip:porta) antes ignorado.",
    props: { id: str("ID do alerta"), trigger: str("Gatilho"), service: str("ip:porta") }, required: ["id", "trigger", "service"] },
  { name: "shodan_alert_notifier_add", base: API, method: "PUT", path: "/shodan/alert/{id}/notifier/{notifier_id}",
    description: "Liga um notificador a um alerta.", props: { id: str("ID do alerta"), notifier_id: str("ID do notificador") }, required: ["id", "notifier_id"] },
  { name: "shodan_alert_notifier_remove", base: API, method: "DELETE", path: "/shodan/alert/{id}/notifier/{notifier_id}",
    description: "Desliga um notificador de um alerta.", props: { id: str("ID do alerta"), notifier_id: str("ID do notificador") }, required: ["id", "notifier_id"] },

  // --- Notificadores ---
  { name: "shodan_notifiers_list", base: API, method: "GET", path: "/notifier", description: "Lista os notificadores da conta.", props: {} },
  { name: "shodan_notifier_providers", base: API, method: "GET", path: "/notifier/provider",
    description: "Lista os provedores de notificação e os campos que cada um exige.", props: {} },
  { name: "shodan_notifier_create", base: API, method: "POST", path: "/notifier", form: true,
    description: "Cria um notificador. args é um objeto com os campos do provedor (veja shodan_notifier_providers), ex.: {\"to\":\"eu@exemplo.com\"}.",
    props: { provider: str("Provedor, ex.: email, slack, telegram, webhook"), description: str("Descrição"), args: { type: "object", description: "Campos do provedor" } },
    required: ["provider", "description", "args"], formFields: ["provider", "description"], formSpread: "args" },
  { name: "shodan_notifier_get", base: API, method: "GET", path: "/notifier/{id}", description: "Detalhes de um notificador.",
    props: { id: str("ID do notificador") }, required: ["id"] },
  { name: "shodan_notifier_update", base: API, method: "PUT", path: "/notifier/{id}", form: true,
    description: "Atualiza os campos de um notificador.", props: { id: str("ID do notificador"), args: { type: "object", description: "Campos do provedor" } },
    required: ["id", "args"], formSpread: "args" },
  { name: "shodan_notifier_delete", base: API, method: "DELETE", path: "/notifier/{id}", description: "Apaga um notificador.",
    props: { id: str("ID do notificador") }, required: ["id"] },

  // --- Diretório de buscas salvas ---
  { name: "shodan_saved_queries", base: API, method: "GET", path: "/shodan/query",
    description: "Lista buscas salvas e compartilhadas pela comunidade.",
    props: { page: int("Página (10 por página)"), sort: str("votes ou timestamp"), order: str("asc ou desc") }, query: ["page", "sort", "order"] },
  { name: "shodan_saved_queries_search", base: API, method: "GET", path: "/shodan/query/search",
    description: "Procura no diretório de buscas salvas.", props: { query: str("Termo"), page: int("Página") }, required: ["query"], query: ["query", "page"] },
  { name: "shodan_saved_queries_tags", base: API, method: "GET", path: "/shodan/query/tags",
    description: "Tags mais populares do diretório de buscas.", props: { size: int("Quantidade, padrão 10") }, query: ["size"] },

  // --- Dados em massa e organização (Enterprise) ---
  { name: "shodan_datasets", base: API, method: "GET", path: "/shodan/data", description: "Lista datasets de dados em massa (Enterprise).", props: {} },
  { name: "shodan_dataset_files", base: API, method: "GET", path: "/shodan/data/{dataset}", description: "Lista arquivos de um dataset (Enterprise).",
    props: { dataset: str("Nome do dataset, ex.: raw-daily") }, required: ["dataset"] },
  { name: "shodan_org_info", base: API, method: "GET", path: "/org", description: "Dados da organização Enterprise (membros, domínios).", props: {} },
  { name: "shodan_org_member_add", base: API, method: "PUT", path: "/org/member/{user}", description: "Adiciona membro à organização (Enterprise).",
    props: { user: str("Usuário ou e-mail"), notify: bool("Avisar o usuário por e-mail") }, required: ["user"], query: ["notify"] },
  { name: "shodan_org_member_remove", base: API, method: "DELETE", path: "/org/member/{user}", description: "Remove membro da organização (Enterprise).",
    props: { user: str("Usuário ou e-mail") }, required: ["user"] },

  // --- Conta, DNS e utilitários ---
  { name: "shodan_account_profile", base: API, method: "GET", path: "/account/profile", description: "Perfil da conta Shodan.", props: {} },
  { name: "shodan_api_info", base: API, method: "GET", path: "/api-info", description: "Plano, créditos de busca/scan restantes e limites da chave.", props: {} },
  { name: "shodan_dns_domain", base: API, method: "GET", path: "/dns/domain/{domain}",
    description: "Subdomínios e registros DNS de um domínio. Gasta 1 query credit.",
    props: { domain: str("Domínio, ex.: exemplo.com.br"), history: bool("Incluir registros antigos"), type: str("A, AAAA, CNAME, NS, SOA, MX ou TXT"), page: int("Página") },
    required: ["domain"], query: ["history", "type", "page"] },
  { name: "shodan_dns_resolve", base: API, method: "GET", path: "/dns/resolve", description: "Resolve nomes para IPs.",
    props: { hostnames: str("Nomes separados por vírgula") }, required: ["hostnames"], query: ["hostnames"] },
  { name: "shodan_dns_reverse", base: API, method: "GET", path: "/dns/reverse", description: "DNS reverso de IPs.",
    props: { ips: str("IPs separados por vírgula") }, required: ["ips"], query: ["ips"] },
  { name: "shodan_http_headers", base: API, method: "GET", path: "/tools/httpheaders", description: "Mostra os cabeçalhos HTTP que este cliente envia.", props: {} },
  { name: "shodan_my_ip", base: API, method: "GET", path: "/tools/myip", description: "IP público de saída do TARS visto pelo Shodan.", props: {} },

  // --- CVEDB (cvedb.shodan.io). A antiga Exploits API (exploits.shodan.io) hoje redireciona (301) para cá. ---
  { name: "shodan_cve", base: CVEDB, method: "GET", path: "/cve/{cve_id}", nokey: true,
    description: "Detalhes de uma CVE: descrição, CVSS, EPSS, se está no catálogo KEV da CISA, CPEs afetados e referências.",
    props: { cve_id: str("ID da CVE, ex.: CVE-2021-44228") }, required: ["cve_id"] },
  { name: "shodan_cves", base: CVEDB, method: "GET", path: "/cves", nokey: true,
    description: "Lista CVEs de um produto ou CPE 2.3, com filtros de KEV, ordenação por EPSS e período.",
    props: { product: str("Produto, ex.: nginx"), cpe23: str("CPE 2.3, ex.: cpe:2.3:a:apache:http_server:2.4.49"), is_kev: bool("Só CVEs no catálogo KEV"),
             sort_by_epss: bool("Ordenar por EPSS"), start_date: str("Desde (AAAA-MM-DD)"), end_date: str("Até (AAAA-MM-DD)"),
             skip: int("Pular N"), limit: int("Máximo de itens"), count: bool("Só a contagem") },
    query: ["product", "cpe23", "is_kev", "sort_by_epss", "start_date", "end_date", "skip", "limit", "count"] },
  { name: "shodan_cpes", base: CVEDB, method: "GET", path: "/cpes", nokey: true,
    description: "Lista CPEs 2.3 conhecidos de um produto (para usar em shodan_cves).",
    props: { product: str("Produto, ex.: openssh"), skip: int("Pular N"), limit: int("Máximo de itens"), count: bool("Só a contagem") },
    required: ["product"], query: ["product", "skip", "limit", "count"] },
  { name: "shodan_euvd", base: CVEDB, method: "GET", path: "/euvd/{euvd_id}", nokey: true,
    description: "Vulnerabilidade pelo ID da base europeia EUVD.", props: { euvd_id: str("ID EUVD, ex.: EUVD-2024-12345") }, required: ["euvd_id"] },
  { name: "shodan_ghsa", base: CVEDB, method: "GET", path: "/ghsa/{ghsa_id}", nokey: true,
    description: "Vulnerabilidade pelo ID do GitHub Security Advisory.", props: { ghsa_id: str("ID GHSA, ex.: GHSA-jfh8-c2jp-5v3q") }, required: ["ghsa_id"] },
  // --- Trends (trends.shodan.io, Enterprise) ---
  { name: "shodan_trends_search", base: TRENDS, method: "GET", path: "/search",
    description: "Série histórica mês a mês de uma busca (Enterprise).", props: { query: str("Busca"), facets: str("Facets, ex.: country:10") },
    required: ["query"], query: ["query", "facets"] },
  { name: "shodan_trends_filters", base: TRENDS, method: "GET", path: "/search/filters", description: "Filtros da Trends API.", props: {} },
  { name: "shodan_trends_facets", base: TRENDS, method: "GET", path: "/search/facets", description: "Facets da Trends API.", props: {} },
];

// Dicas para erros recorrentes, observadas nos testes com o plano dev.
const HINTS = {
  401: " (recurso exige outro plano ou liberação do Shodan)",
  403: " (recurso exige plano Enterprise)",
  404: " (sem dados no índice; com history=true, o histórico pode não estar disponível neste plano)",
  503: " (indisponibilidade temporária do Shodan; tente mais tarde)",
  524: " (a CVEDB demorou demais; use is_kev ou sort_by_epss, que respondem mais rápido, ou um limit menor)",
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

export function isLocalTool(name) { return BY_NAME.has(name); }

// Listas longas (referências de CVE, subdomínios, portas) estouram o contexto do modelo: corta cada lista.
const MAX_ITEMS = 40;
function compact(v) {
  if (Array.isArray(v)) {
    // Números (lista de portas) vão inteiros; strings (filtros, facets, CPEs) até 100; objetos até MAX_ITEMS.
    const max = v.every((x) => typeof x === "number") ? 10000
      : v.every((x) => typeof x === "string") ? 100 : MAX_ITEMS;
    const head = v.slice(0, max).map(compact);
    return v.length > max ? [...head, `... mais ${v.length - max} itens omitidos`] : head;
  }
  if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, compact(x)]));
  return v;
}

function result(obj, isError = false) {
  const text = typeof obj === "string" ? obj : JSON.stringify(compact(obj), null, 2);
  return { content: [{ type: "text", text: text.length > 60000 ? text.slice(0, 60000) + "\n...[truncado]" : text }], isError };
}

export async function callLocalTool(name, args = {}) {
  const t = BY_NAME.get(name);
  for (const r of t.required || []) {
    if (args[r] === undefined || args[r] === "") return result(`Parâmetro obrigatório ausente: ${r}`, true);
  }
  if (t.guard && args[t.guard] !== true) {
    return result("Recusado: confirme authorized=true somente se o alvo for seu ou houver autorização por escrito para escaneá-lo.", true);
  }
  const path = t.path.replace(/\{(\w+)\}/g, (_, k) => encodeURIComponent(String(args[k])));
  const url = new URL(t.base + path);
  if (!t.nokey) url.searchParams.set("key", KEY);
  // A API recusa fields junto com minify (padrão true): com fields, pede minify=false.
  if (t.name === "shodan_host_search_page" && args.fields && args.minify === undefined) args = { ...args, minify: false };
  for (const q of t.query || []) if (args[q] !== undefined && args[q] !== "") url.searchParams.set(q, String(args[q]));

  const init = { method: t.method, headers: { Accept: "application/json" }, signal: AbortSignal.timeout(t.base === CVEDB ? 150000 : 60000) };
  if (t.body) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(t.body(args));
  } else if (t.form) {
    const form = new URLSearchParams();
    for (const f of t.formFields || []) if (args[f] !== undefined) form.set(f, String(args[f]));
    if (t.formSpread && args[t.formSpread]) for (const [k, v] of Object.entries(args[t.formSpread])) form.set(k, String(v));
    init.headers["Content-Type"] = "application/x-www-form-urlencoded";
    init.body = form.toString();
  }

  let res, text;
  try {
    res = await fetch(url, init);
    text = await res.text();
  } catch (err) {
    return result(`Falha de rede ao chamar o Shodan (${t.method} ${t.path}): ${err.name}`, true);
  }
  let data;
  try { data = text ? JSON.parse(text) : {}; } catch { data = text; }
  if (res.ok && /^\s*</.test(text)) return result(`Resposta inesperada (HTML) em ${t.method} ${t.path}; o endpoint pode ter mudado.`, true);
  if (!res.ok) {
    const msg = (data && data.error) || (typeof data === "string" ? data.slice(0, 300) : JSON.stringify(data).slice(0, 300));
    return result(`Shodan respondeu ${res.status} em ${t.method} ${t.path}: ${msg}${HINTS[res.status] || ""}`, true);
  }
  return result(data);
}
