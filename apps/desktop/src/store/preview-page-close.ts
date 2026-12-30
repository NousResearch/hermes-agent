/**
 * Closing a tab whose page has unsaved changes. Only the live page knows, and it
 * answers later, so its pane takes the close over (right-rail/preview-leave.tsx)
 * and closes the tab itself once the page, or the user, lets it go.
 */

type TakeOver = (byAgent: boolean) => boolean

const pages = new Map<string, TakeOver>()
let agentCloses = false

/** `takeOver` returns true when the pane now sees to the close. */
export function askPageBeforeClose(tabId: string, takeOver: TakeOver): () => void {
  pages.set(tabId, takeOver)

  return () => {
    if (pages.get(tabId) === takeOver) {
      pages.delete(tabId)
    }
  }
}

/** Of the tabs asked to close, the ones that may close now. */
export function holdPagesToAsk(requested: ReadonlySet<string>): ReadonlySet<string> {
  return new Set([...requested].filter(id => !pages.get(id)?.(agentCloses)))
}

/** Tabs closed by `run` are closed for an agent, not by the user. */
export function closingForAgent(run: () => void): void {
  agentCloses = true

  try {
    run()
  } finally {
    agentCloses = false
  }
}
