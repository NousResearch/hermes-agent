import type { PromptCacheCopy } from "./types_prompt_cache";

export const dePromptCache: PromptCacheCopy = {
  live: "Cache aktiv",
  cold: "Cache kalt",
  liveTitle: (until) =>
    `Der Prompt-Cache ist bis ${until} aktiv — deine nächste Nachricht nutzt ihn, kostet weniger und startet schneller`,
  coldTitle:
    "Der Prompt-Cache ist kalt — deine nächste Nachricht verarbeitet den ganzen Prompt zum vollen Preis neu",
  toggle: "Prompt-Cache",
  unknown: "Cache",
  unknownTitle:
    "Diese Route nennt keine Laufzeit für ihren Prompt-Cache — öffnen für den letzten Fehltreffer",
  retentionUnknown: (retention, readTokens) =>
    `${retention} Aufbewahrung gemeldet; Ablauf unbekannt${readTokens == null ? " · Cache-Lesevorgänge nicht gemeldet" : ` · letzter Cache-Lesevorgang: ${readTokens.toLocaleString()} Tokens`}`,
  retentionKnown: (retention, readTokens) =>
    `${retention} Aufbewahrung gemeldet${readTokens == null ? " · Cache-Lesevorgänge nicht gemeldet" : ` · letzter Cache-Lesevorgang: ${readTokens.toLocaleString()} Tokens`}`,
  missHeading: "Letzter Cache-Fehltreffer",
  missNone: "In diesem Chat noch kein Cache-Fehltreffer.",
  missReplyUnreported: "Die letzte Antwort meldete keine Cache-Lesevorgänge.",
  missUnreported:
    "Dieser Anbieter meldet keine Cache-Lesevorgänge, daher ist ein Fehltreffer nicht erkennbar.",
  missCounts: (expected, surprises) =>
    `Erwartete Neuaufbauten: ${expected} · unerwartete Fehltreffer: ${surprises}`,
  missLastTokens: (read, written) =>
    `${read} gelesen · ${written} Tokens geschrieben (laut Anbieter)`,
  missWriteUnknown: "nicht gemeldet",
  missWritten: (tokens) =>
    `${tokens} Tokens durch unerwartete Fehltreffer geschrieben (laut Anbieter)`,
  missRecached: (tokens) =>
    `~${tokens} Tokens nicht aus dem Cache gelesen (Schätzung von Hermes)`,
  scopeMain: "Bereich: dieser Chat. Keep-alives werden nicht gezählt.",
  scopeChild: "Bereich: dieser Subagent. Keep-alives werden nicht gezählt.",
  missChildren: (expected, surprises) =>
    `Subagenten: ${expected} erwartet · ${surprises} unerwartet`,
  missCause: {
    compaction: "Komprimierung",
    route_change: "Modell- oder Routenwechsel",
    new_session: "neue Sitzung",
    tools_changed: "Werkzeugliste geändert",
    system_changed: "Systemprompt geändert",
    history_changed: "frühere Nachrichten geändert",
    effort_changed: "Denkaufwand geändert",
    thinking_changed: "Denkmodus geändert",
    expired: "Cache war abgelaufen",
    upstream_changed: "ein anderer Upstream hat geantwortet",
    scope_changed: "Cache-Bereich geändert",
    unexplained: "keine Änderung auf Hermes' Seite gefunden",
  },
  missConfidence: {
    expected: "erwartet",
    likely: "wahrscheinlich",
    possible: "möglich",
    unknown: "Ursache unbekannt",
  },
};
