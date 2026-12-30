import { atom } from 'nanostores'

import { EDIT_COMPOSER_ROOT } from '../chat/composer/focus'
import { RICH_INPUT_SLOT } from '../chat/composer/rich-editor'
import { appViewForPath, routePathname } from '../routes'

/** Whether leaving this screen could lose text. Every edit needs focus first, however it is made (typing, a
 *  picked suggestion, undo), so a text field that had focus counts, changed or not. */
export const $typedText = atom(false)

const TEXT_FIELD =
  'input:not([type=checkbox], [type=radio], [type=range], [type=color], [type=file]), textarea, [contenteditable]:not([contenteditable="false"])'

const DIALOG = '[role=dialog], [role=alertdialog]'
const RECHECK_MS = 300

/** Each field that had focus, with the page it was on. */
const touched = new Map<Element, string>()
let recheck: ReturnType<typeof setInterval> | undefined

const currentPage = () => routePathname(window.location.hash.slice(1) || '/')

/** A chat's own message box keeps its text across chats, and a terminal has none to lose. */
const keepsItself = (field: Element) =>
  field.closest('.xterm') || (field.matches(`[data-slot="${RICH_INPUT_SLOT}"]`) && !field.closest(EDIT_COMPOSER_ROOT))

/** A field can fold away with its text still unsaved, so its whole page counts until it is left. A chat is not
 *  left that way: there it is the field, and any dialog it was in. */
function check() {
  for (const [field, page] of touched) {
    const left = page !== currentPage() || appViewForPath(page) === 'chat'

    if (left && !field.isConnected && !document.querySelector(DIALOG)) {
      touched.delete(field)
    }
  }

  $typedText.set(touched.size > 0)

  if (!touched.size) {
    clearInterval(recheck)
    recheck = undefined
  }
}

function touch(target: EventTarget | null | undefined) {
  const field = target instanceof Element ? target.closest(TEXT_FIELD) : null

  if (field && !keepsItself(field)) {
    touched.set(field, currentPage())
    $typedText.set(true)
    recheck ??= setInterval(check, RECHECK_MS)
  }
}

/** Follow focus anywhere in the window. Returns the way to stop. */
export function watchTypedText(): () => void {
  const onFocus = (event: FocusEvent) => touch(event.composedPath()[0])
  document.addEventListener('focusin', onFocus, true)
  touch(document.activeElement)

  return () => {
    document.removeEventListener('focusin', onFocus, true)
    touched.clear()
    check()
  }
}
