import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const frRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: 'Sources fournies',
  hint: 'Données au modèle pour cette réponse ; rien ne prouve qu’il les a utilisées. Vous seul voyez ceci.',
  supplied: count => `${count} fournies`,
  opaque: (count, provider) => `${count} de plus via ${provider} (nombre seulement)`,
  opaqueAny: count => `${count} de plus (nombre seulement)`,
  open: 'Ouvrir',
  opening: 'Ouverture…',
  unavailable: 'Plus disponible : supprimée, ou vous ne pouvez plus l’ouvrir.',
  failed: 'Impossible d’ouvrir cette source',
  undated: 'date inconnue'
}
