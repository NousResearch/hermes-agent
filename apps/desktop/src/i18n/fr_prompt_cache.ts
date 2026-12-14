import type { PromptCacheCopy } from './types_prompt_cache'

export const frPromptCache: PromptCacheCopy = {
  live: 'Cache actif',
  cold: 'Cache froid',
  liveTitle: until =>
    `Le cache du prompt reste actif jusqu'à ${until} — votre prochain message le réutilise, coûte moins et démarre plus vite`,
  coldTitle: 'Le cache du prompt est froid — votre prochain message retraite tout le prompt au prix plein',
  toggle: 'Cache du prompt',
  missHeading: 'Dernier échec de cache',
  missNone: "Aucun échec de cache dans ce chat pour l'instant.",
  missUnreported: 'Ce fournisseur ne signale pas les lectures de cache : un échec ne peut pas être vu.',
  missCounts: (expected, surprises) => `Reconstructions attendues : ${expected} · échecs inattendus : ${surprises}`,
  missRecached: tokens => `~${tokens} jetons remis en cache par des échecs inattendus`,
  missScope: 'Ce chat seulement : les sous-agents et les keep-alives ne sont pas comptés.',
  missCause: {
    compaction: 'compaction',
    route_change: 'changement de modèle ou de route',
    new_session: 'nouvelle session',
    tools_changed: "liste d'outils modifiée",
    system_changed: 'prompt système modifié',
    history_changed: 'messages précédents modifiés',
    effort_changed: 'effort de raisonnement modifié',
    thinking_changed: 'mode de réflexion modifié',
    expired: 'le cache avait expiré',
    provider: 'abandonné par le fournisseur'
  },
  missConfidence: {
    expected: 'attendu',
    likely: 'probable',
    possible: 'possible',
    unknown: 'cause inconnue'
  }
}
