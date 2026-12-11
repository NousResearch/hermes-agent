import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const frContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: 'Compacter la conversation',
    busyHint: "Terminez ou arrêtez d'abord la réponse en cours",
    confirm: 'Compacter',
    hint: 'Résumez le contexte ancien pour libérer de la place. Continuez dans cette même conversation.',
    question: 'Compacter cette conversation en un résumé ?',
    questionNamed: title => `Compacter « ${title} » en un résumé ?`,
    working: 'Compaction…'
  },
  inspect: {
    action: 'Voir le prompt système et les outils',
    description:
      'Le prompt système et les définitions d’outils envoyés avant cette conversation, tels que le modèle les reçoit.',
    failed: 'Impossible de charger le prompt système et les outils',
    filterTools: 'Filtrer les outils',
    noTools: 'Aucun outil ne correspond',
    preamble: 'Ouverture',
    sourceLive: 'Du chat en cours.',
    sourceNone: 'Pas encore de prompt système. Il est créé au premier message.',
    sourceStored: 'Enregistré avec ce chat. Le prochain message envoie le même texte.',
    systemPrompt: 'Prompt système',
    title: 'Ce que reçoit le modèle',
    tokens: tokens => `~${tokens} jetons`,
    tools: count => `Définitions d’outils (${count})`
  }
}
