/**
 * Closing a tab whose page has unsaved changes. Only the live page knows, and it
 * answers later, so its pane takes the close over (right-rail/preview-leave.tsx)
 * and says when the page, or the user, let it go or kept it.
 */

export interface PendingClose {
  byAgent: boolean
  /** The page may go: closes the tab as it was asked for then. False: it stays. */
  settle: (closes: boolean) => void
}

type TakeOver = (close: PendingClose) => boolean

const pages = new Map<string, TakeOver>()
/** What the pages an agent is closing will answer; null while the user closes. */
let agentCloses: null | Promise<boolean>[] = null

/** `takeOver` returns true when the pane now sees to the close. */
export function askPageBeforeClose(tabId: string, takeOver: TakeOver): () => void {
  pages.set(tabId, takeOver)

  return () => {
    if (pages.get(tabId) === takeOver) {
      pages.delete(tabId)
    }
  }
}

/** Of the tabs asked to close, the ones that may close now; `finish` closes one of the others later. */
export function holdPagesToAsk(requested: ReadonlySet<string>, finish: (tabId: string) => void): ReadonlySet<string> {
  const isTaken = (tabId: string) => {
    const { promise, resolve } = Promise.withResolvers<boolean>()

    const settle = (closes: boolean) => {
      if (closes) {
        finish(tabId)
      }

      resolve(closes)
    }

    const taken = pages.get(tabId)?.({ byAgent: agentCloses !== null, settle }) ?? false

    if (taken) {
      agentCloses?.push(promise)
    }

    return taken
  }

  return new Set([...requested].filter(tabId => !isTaken(tabId)))
}

/** Whether the close under way is an agent's. Ask as it starts: a page that is asked ends it later. */
export const isAgentClosing = (): boolean => agentCloses !== null

/** Tabs closed by `run` are closed for an agent, not by the user. False when a page asked to stay. */
export async function closingForAgent(run: () => void): Promise<boolean> {
  const answers: Promise<boolean>[] = []
  agentCloses = answers

  try {
    run()
  } finally {
    agentCloses = null
  }

  return (await Promise.all(answers)).every(Boolean)
}
