import type { PromptCacheCopy } from "./types_prompt_cache";

export const ptPromptCache: PromptCacheCopy = {
  live: "Cache ativo",
  cold: "Cache frio",
  liveTitle: (until) =>
    `O cache de prompt fica ativo até ${until} — sua próxima mensagem o reutiliza, então custa menos e começa mais rápido`,
  coldTitle:
    "O cache de prompt está frio — sua próxima mensagem reprocessa o prompt inteiro a preço cheio",
  toggle: "Cache de prompt",
  unknown: "Cache",
  unknownTitle:
    "Esta rota não diz por quanto tempo o cache de prompt dela dura — abra para ver o último cache miss",
  missHeading: "Último cache miss",
  missNone: "Nenhum cache miss neste chat ainda.",
  missReplyUnreported: "A última resposta não informou leituras de cache.",
  missUnreported:
    "Este provedor não informa leituras de cache, então não dá para ver um miss.",
  missCounts: (expected, surprises) =>
    `Reconstruções esperadas: ${expected} · misses inesperados: ${surprises}`,
  missLastTokens: (read, written) =>
    `Leu ${read} · escreveu ${written} tokens (informado pelo provedor)`,
  missWriteUnknown: "não informado",
  missWritten: (tokens) =>
    `${tokens} tokens escritos por misses inesperados (informado pelo provedor)`,
  missRecached: (tokens) =>
    `~${tokens} tokens não lidos do cache (estimativa do Hermes)`,
  scopeMain: "Escopo: este chat. Keep-alives não são contados.",
  scopeChild: "Escopo: este subagente. Keep-alives não são contados.",
  missChildren: (expected, surprises) =>
    `Subagentes: ${expected} esperados · ${surprises} inesperados`,
  missCause: {
    compaction: "compactação",
    route_change: "troca de modelo ou rota",
    new_session: "novo chat",
    tools_changed: "a lista de ferramentas mudou",
    system_changed: "o prompt do sistema mudou",
    history_changed: "mensagens anteriores mudaram",
    effort_changed: "o esforço de raciocínio mudou",
    thinking_changed: "o modo de pensamento mudou",
    expired: "o cache havia expirado",
    upstream_changed: "outro upstream atendeu",
    scope_changed: "o escopo do cache mudou",
    unexplained: "nenhuma mudança encontrada no lado do Hermes",
  },
  missConfidence: {
    expected: "esperado",
    likely: "provável",
    possible: "possível",
    unknown: "causa desconhecida",
  },
};
