import { atom } from 'nanostores'

import { EDIT_COMPOSER_ROOT } from '../chat/composer/focus'
import { RICH_INPUT_SLOT } from '../chat/composer/rich-editor'
import { appViewForPath, routePathname } from '../routes'

/** Whether the person has typed something that leaving this screen could lose. */
export const $typedText = atom(false)

const EDITABLE = 'input, textarea, [contenteditable]:not([contenteditable="false"])'
const NOT_TEXT = 'input:is([type=checkbox], [type=radio], [type=range], [type=color], [type=file])'
const RECHECK_MS = 300

interface TypedPlace {
  /** The dialogs open while typing: the text lives until all of them are gone. */
  dialogs: Element[]
  page: string
}

const places = new Map<HTMLElement, TypedPlace>()
let recheck: ReturnType<typeof setInterval> | undefined

const currentPage = () => window.location.hash.replace(/^#/, '') || '/'

/** A chat's own message box keeps its text across chats, and a terminal has none to lose. */
const keepsItself = (field: HTMLElement) =>
  Boolean(field.closest('.xterm')) || (field.dataset.slot === RICH_INPUT_SLOT && !field.closest(EDIT_COMPOSER_ROOT))

/** Fields save, fold and unmount in many ways the app does not report, so text counts as at risk until the place
 *  it was typed in is gone: its dialog closed, or its page left. In a chat, until its field is gone. */
function atRisk(field: HTMLElement, { dialogs, page }: TypedPlace): boolean {
  if (dialogs.length) {
    return dialogs.some(dialog => dialog.isConnected)
  }

  if (field.isConnected && field instanceof HTMLInputElement && !field.value) {
    return false
  }

  return field.isConnected || (appViewForPath(page) !== 'chat' && routePathname(page) === routePathname(currentPage()))
}

function check() {
  for (const [field, place] of places) {
    if (!atRisk(field, place)) {
      places.delete(field)
    }
  }

  $typedText.set(places.size > 0)

  if (!places.size) {
    clearInterval(recheck)
    recheck = undefined
  }
}

function onEdit(event: Event) {
  const target = event.composedPath()[0]
  const field = target instanceof Element ? target.closest<HTMLElement>(EDITABLE) : null

  if (!field || field.matches(NOT_TEXT) || keepsItself(field)) {
    return
  }

  places.set(field, {
    dialogs: [...document.querySelectorAll('[role=dialog], [role=alertdialog]')],
    page: currentPage()
  })
  $typedText.set(true)
  recheck ??= setInterval(check, RECHECK_MS)
}

// A code editor handles these itself, with no `input` event after them.
const EDITING_KEYS = new Set(['Backspace', 'Delete', 'Enter'])

function onKey(event: KeyboardEvent) {
  if (EDITING_KEYS.has(event.key) && event.target instanceof HTMLElement && event.target.isContentEditable) {
    onEdit(event)
  }
}

/** Follow typing anywhere in the window. Returns the way to stop. */
export function watchTypedText(): () => void {
  const edits = ['input', 'paste', 'cut', 'drop'] as const
  edits.forEach(type => document.addEventListener(type, onEdit, true))
  document.addEventListener('keydown', onKey, true)

  return () => {
    edits.forEach(type => document.removeEventListener(type, onEdit, true))
    document.removeEventListener('keydown', onKey, true)
    places.clear()
    check()
  }
}
