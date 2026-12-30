/** Updated plugin pages, taken over while the app is open.
 *
 *  A new page starts from scratch, so it waits for whoever is in the middle of something. */

const RETRY_MS = 2_000

/** Text fields that are not part of any plugin's page: the chat's own, and the terminal's hidden one. */
const NOT_A_PAGE = '[data-slot="composer-rich-input"], .xterm'
const FIELDS = 'textarea, input:not([type=button], [type=checkbox], [type=radio], [type=range]), [contenteditable=true]'

const written = (field: Element) =>
  field instanceof HTMLTextAreaElement
    ? !field.readOnly && !field.disabled && Boolean(field.value.trim())
    : !(field instanceof HTMLInputElement) && Boolean(field.textContent?.trim())

/** Somebody is typing, or has left text in a plugin's page that they may still want to send. */
export function isWritingInPage(): boolean {
  const focused = document.activeElement

  return (
    Boolean(focused?.matches(FIELDS) && !focused.closest(NOT_A_PAGE)) ||
    [...document.querySelectorAll('[data-plugin-page] :is(textarea, [contenteditable=true])')].some(written)
  )
}

async function untilNobodyWrites(): Promise<void> {
  while (isWritingInPage()) {
    await new Promise(resolve => setTimeout(resolve, RETRY_MS))
  }
}

let waiting: null | Promise<void> = null

/** Bring every plugin page up to date with what is installed on this computer, once nobody is writing in one.
 *  Asked again while it waits, it is still done once. */
export function refreshPluginPages(): Promise<void> {
  waiting ??= untilNobodyWrites().then(async () => {
    // From here on a new request is about something this pass may already have read.
    waiting = null
    // Loaded on use: the loader's module graph is the app's plugin host, not the event stream's.
    const { resyncDiskPlugins } = await import('@/contrib/runtime-loader')

    await resyncDiskPlugins()
  })

  return waiting
}
