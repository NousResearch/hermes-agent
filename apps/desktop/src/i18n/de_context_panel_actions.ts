import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const deContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: 'Unterhaltung verdichten',
    busyHint: 'Beende oder stoppe zuerst die laufende Antwort',
    confirm: 'Verdichten',
    hint: 'Älteren Kontext zusammenfassen, um Platz zu schaffen. Dieses Gespräch wird fortgesetzt.',
    question: 'Diese Unterhaltung zu einer Zusammenfassung verdichten?',
    questionNamed: title => `„${title}“ zu einer Zusammenfassung verdichten?`,
    working: 'Verdichte …'
  },
  inspect: {
    action: 'Systemprompt und Tools anzeigen',
    description:
      'Der Systemprompt und die Tool-Definitionen, die vor diesem Gespräch gesendet werden, genau so, wie das Modell sie erhält.',
    failed: 'Systemprompt und Tools konnten nicht geladen werden',
    filterTools: 'Tools filtern',
    noTools: 'Keine passenden Tools',
    preamble: 'Einleitung',
    sourceLive: 'Aus dem laufenden Chat.',
    sourceNone: 'Noch kein Systemprompt. Er entsteht mit der ersten Nachricht.',
    sourceStored: 'Mit diesem Chat gespeichert. Die nächste Nachricht sendet denselben Text.',
    systemPrompt: 'Systemprompt',
    title: 'Was das Modell erhält',
    tokens: tokens => `~${tokens} Tokens`,
    tools: count => `Tool-Definitionen (${count})`
  }
}
