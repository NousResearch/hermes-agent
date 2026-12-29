import type { PromptCacheCopy } from "./types_prompt_cache";

export const esPromptCache: PromptCacheCopy = {
  live: "Caché activa",
  cold: "Caché fría",
  liveTitle: (until) =>
    `La caché del prompt sigue activa hasta las ${until}: tu próximo mensaje la reutiliza, cuesta menos y empieza antes`,
  coldTitle:
    "La caché del prompt está fría: tu próximo mensaje vuelve a procesar todo el prompt a precio completo",
  toggle: "Caché del prompt",
  unknown: "Caché",
  unknownTitle:
    "Esta ruta no indica cuánto dura su caché del prompt; ábrelo para ver el último fallo",
  retentionUnknown: (retention, readTokens) =>
    `Retención informada: ${retention}; caducidad desconocida${readTokens == null ? " · lecturas de caché no informadas" : ` · última lectura de caché: ${readTokens.toLocaleString()} tokens`}`,
  retentionKnown: (retention, readTokens) =>
    `Retención informada: ${retention}${readTokens == null ? " · lecturas de caché no informadas" : ` · última lectura de caché: ${readTokens.toLocaleString()} tokens`}`,
  missHeading: "Último fallo de caché",
  missNone: "Aún no hay fallos de caché en este chat.",
  missReplyUnreported: "La última respuesta no informó lecturas de caché.",
  missUnreported:
    "Este proveedor no informa lecturas de caché, así que un fallo no se puede ver.",
  missCounts: (expected, surprises) =>
    `Reconstrucciones esperadas: ${expected} · fallos inesperados: ${surprises}`,
  missLastTokens: (read, written) =>
    `Leídos ${read} · escritos ${written} tokens (según el proveedor)`,
  missWriteUnknown: "no informado",
  missWritten: (tokens) =>
    `${tokens} tokens escritos por fallos inesperados (según el proveedor)`,
  missRecached: (tokens) =>
    `~${tokens} tokens no leídos de la caché (estimación de Hermes)`,
  scopeMain: "Ámbito: este chat. No se cuentan los keep-alives.",
  scopeChild: "Ámbito: este subagente. No se cuentan los keep-alives.",
  missChildren: (expected, surprises) =>
    `Subagentes: ${expected} esperados · ${surprises} inesperados`,
  missCause: {
    compaction: "compactación",
    route_change: "cambio de modelo o ruta",
    new_session: "sesión nueva",
    tools_changed: "cambió la lista de herramientas",
    system_changed: "cambió el prompt del sistema",
    history_changed: "cambiaron mensajes anteriores",
    effort_changed: "cambió el esfuerzo de razonamiento",
    thinking_changed: "cambió el modo de pensamiento",
    expired: "la caché había caducado",
    upstream_changed: "lo atendió otro upstream",
    scope_changed: "cambió el ámbito de la caché",
    unexplained: "no se encontró ningún cambio por parte de Hermes",
  },
  missConfidence: {
    expected: "esperado",
    likely: "probable",
    possible: "posible",
    unknown: "causa desconocida",
  },
};
