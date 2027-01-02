/** Updated plugin pages, taken over while the app is open.
 *
 *  A new page starts from scratch, so it waits for whoever has written something they did not send yet. */

const RETRY_MS = 2_000

/** Text that no plugin page holds: the chat's own field, the browser's address, and the terminal's hidden one. */
const NOT_A_PAGE = '[data-slot="composer-rich-input"], [data-slot="preview-browser-bar"], .xterm'
const SEARCH = '[type=search], [role=searchbox], [data-slot="search-field"] input'

/** Fields somebody typed in. A plugin draws in pages, panes, settings and dialogs outside all of them, so what
 *  counts is the typing, not the place; text a page put there itself is not a draft. */
const typedIn = new Set<Element>()

if (typeof document !== 'undefined') {
  document.addEventListener(
    'input',
    ({ target }) => {
      if (target instanceof Element && !target.closest(NOT_A_PAGE)) {
        typedIn.add(target)
      }
    },
    true
  )
}

const textOf = (field: Element) =>
  field instanceof HTMLTextAreaElement ||
  (field instanceof HTMLInputElement && !field.matches('[type=checkbox], [type=color], [type=radio], [type=range]'))
    ? field.value
    : field instanceof HTMLElement && field.matches('[contenteditable]')
      ? field.textContent
      : ''

/** Somebody left text in a field that is still there. Emptied (sent, or cleared) or closed, it no longer counts. */
export function hasDraft(): boolean {
  for (const field of typedIn) {
    if (!field.isConnected || !textOf(field)?.trim()) {
      typedIn.delete(field)
    } else if (!field.matches(SEARCH) || field === document.activeElement) {
      return true
    }
  }

  return false
}

export async function untilNoDraft(): Promise<void> {
  while (hasDraft()) {
    await new Promise(resolve => setTimeout(resolve, RETRY_MS))
  }
}

let waiting: null | Promise<void> = null

/** Bring every plugin page up to date with what is installed on this computer, once nobody has a draft.
 *  Asked again while it waits, it is still done once. */
export function refreshPluginPages(): Promise<void> {
  waiting ??= untilNoDraft().then(async () => {
    // From here on a new request is about something this pass may already have read.
    waiting = null
    // Loaded on use: the loader's module graph is the app's plugin host, not the event stream's.
    const { resyncDiskPlugins } = await import('@/contrib/runtime-loader')

    await resyncDiskPlugins()
  })

  return waiting
}
