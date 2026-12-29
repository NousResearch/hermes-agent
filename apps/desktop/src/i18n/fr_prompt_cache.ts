import type { PromptCacheCopy } from "./types_prompt_cache";

export const frPromptCache: PromptCacheCopy = {
  live: "Cache actif",
  cold: "Cache froid",
  liveTitle: (until) =>
    `Le cache du prompt reste actif jusqu'à ${until} — votre prochain message le réutilise, coûte moins et démarre plus vite`,
  coldTitle:
    "Le cache du prompt est froid — votre prochain message retraite tout le prompt au prix plein",
  toggle: "Cache du prompt",
  unknown: "Cache",
  unknownTitle:
    "Cette route n'indique pas la durée de son cache du prompt — ouvrir pour le dernier échec",
  retentionUnknown: (retention, readTokens) =>
    `Rétention signalée : ${retention} ; expiration inconnue${readTokens == null ? " · lectures du cache non signalées" : ` · dernière lecture du cache : ${readTokens.toLocaleString()} jetons`}`,
  retentionKnown: (retention, readTokens) =>
    `Rétention signalée : ${retention}${readTokens == null ? " · lectures du cache non signalées" : ` · dernière lecture du cache : ${readTokens.toLocaleString()} jetons`}`,
  missHeading: "Dernier échec de cache",
  missNone: "Aucun échec de cache dans ce chat pour l'instant.",
  missReplyUnreported: "La dernière réponse n'a pas signalé de lectures de cache.",
  missUnreported:
    "Ce fournisseur ne signale pas les lectures de cache : un échec ne peut pas être vu.",
  missCounts: (expected, surprises) =>
    `Reconstructions attendues : ${expected} · échecs inattendus : ${surprises}`,
  missLastTokens: (read, written) =>
    `${read} lus · ${written} jetons écrits (selon le fournisseur)`,
  missWriteUnknown: "non indiqué",
  missWritten: (tokens) =>
    `${tokens} jetons écrits par des échecs inattendus (selon le fournisseur)`,
  missRecached: (tokens) =>
    `~${tokens} jetons non lus depuis le cache (estimation de Hermes)`,
  scopeMain: "Portée : ce chat. Les keep-alives ne sont pas comptés.",
  scopeChild: "Portée : ce sous-agent. Les keep-alives ne sont pas comptés.",
  missChildren: (expected, surprises) =>
    `Sous-agents : ${expected} attendus · ${surprises} inattendus`,
  missCause: {
    compaction: "compaction",
    route_change: "changement de modèle ou de route",
    new_session: "nouvelle session",
    tools_changed: "liste d'outils modifiée",
    system_changed: "prompt système modifié",
    history_changed: "messages précédents modifiés",
    effort_changed: "effort de raisonnement modifié",
    thinking_changed: "mode de réflexion modifié",
    expired: "le cache avait expiré",
    upstream_changed: "un autre upstream l'a servi",
    scope_changed: "portée du cache modifiée",
    unexplained: "aucun changement trouvé côté Hermes",
  },
  missConfidence: {
    expected: "attendu",
    likely: "probable",
    possible: "possible",
    unknown: "cause inconnue",
  },
};
