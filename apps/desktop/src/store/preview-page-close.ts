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

/** A page that is on in this window, for what takes it away without sending it anywhere. */
interface LivePage {
  /** Runs `run` at once, or after the user's Leave when the page has something unsaved. */
  ask: (run: () => void) => void
  guestId: () => null | number
}

const livePages = new Map<string, LivePage>()

export function noteLivePage(tabId: string, page: LivePage): () => void {
  livePages.set(tabId, page)

  return () => {
    if (livePages.get(tabId) === page) {
      livePages.delete(tabId)
    }
  }
}

/** Do `run`, which loads `tabId`'s page anew somewhere else, unless the user wants to keep what is in it. */
export function movePage(tabId: string, run: () => void): void {
  const page = livePages.get(tabId)

  if (page) {
    page.ask(run)
  } else {
    run()
  }
}

/** Whether a page of `tabIds` holds something unsaved, here or in a window of its own. Null: there is none to ask. */
export function pagesUnsaved(tabIds: readonly string[], popped: ReadonlySet<string>): null | Promise<boolean> {
  const ask = window.hermesDesktop?.previewPagesUnsaved
  const guests = tabIds.map(tabId => livePages.get(tabId)?.guestId() ?? null).filter(id => id !== null)
  const elsewhere = tabIds.filter(tabId => popped.has(tabId))

  // What cannot be asked must not hold anything up.
  return ask && guests.length + elsewhere.length > 0 ? ask(guests, elsewhere).catch(() => false) : null
}
