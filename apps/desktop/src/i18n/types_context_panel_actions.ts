/** The context usage popover's actions (`shell.statusbar.contextUsagePanel`). */
export interface ContextPanelActionsCopy {
  compact: {
    action: string
    busyHint: string
    confirm: string
    hint: string
    question: string
    questionNamed: (title: string) => string
    working: string
  }
  inspect: {
    action: string
    description: string
    failed: string
    filterTools: string
    noTools: string
    preamble: string
    sourceLive: string
    sourceNone: string
    sourceStored: string
    systemPrompt: string
    title: string
    tokens: (tokens: string) => string
    tools: (count: number) => string
  }
}
