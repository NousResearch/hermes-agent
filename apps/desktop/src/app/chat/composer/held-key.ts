import { approvalKeyHeld } from '@/lib/keybinds/approval-keys'
import { comboFromEvent } from '@/lib/keybinds/combo'
import { $comboIndex } from '@/store/keybinds'

import { $floatingComposerOwner } from './floating-state'
import { RICH_INPUT_SLOT } from './rich-editor'

const MESSAGE_BOX = `[data-slot="composer-root"] [data-slot="${RICH_INPUT_SLOT}"]`
const FIELD = `[data-slot="${RICH_INPUT_SLOT}"], [contenteditable="true"], input, textarea, select`

interface KeyPlace {
  /** The chat the key lands in: its surface and the conversation shown there, which a sidebar pick replaces. */
  chat: string
  /** The text field it lands in. A chat's message box is one place, also when it is mounted anew. */
  field: Element | null | string
  inChat: boolean
}

function placeOf(target: EventTarget | null): KeyPlace {
  const el = target instanceof Element ? target : null

  const inside =
    el?.closest<HTMLElement>('[data-composer-owner]')?.dataset.composerOwner ??
    el?.closest<HTMLElement>('[data-chat-surface]')?.dataset.composerSurfaceId

  const id = inside ?? $floatingComposerOwner.get()?.id

  const surface = [...document.querySelectorAll<HTMLElement>('[data-chat-surface]')].find(
    candidate => candidate.dataset.composerSurfaceId === id
  )

  return {
    chat: `${id} ${surface?.dataset.composerConversation}`,
    field: el?.closest(MESSAGE_BOX) ? 'message box' : (el?.closest(FIELD) ?? null),
    inChat: Boolean(inside) || !el || el === document.body
  }
}

/** Where each key now down was pressed. One entry per key: a Shift tapped meanwhile must not move a held Enter. */
const pressedAt = new Map<string, KeyPlace>()
const keyOf = (event: KeyboardEvent) => event.code || event.key

/** A held key belongs to the place it was pressed in. When a click, the keyboard or an opened chat moves the
 *  focus meanwhile, its repeats would act there: Enter sends that chat's draft, Escape stops its turn. */
function repeatsElsewhere(event: KeyboardEvent): boolean {
  // Tab walks the focus on, and an app shortcut (held Ctrl+Tab) moves through the chats on purpose.
  const shortcut = event.ctrlKey || event.metaKey || event.altKey
  const combo = shortcut ? comboFromEvent(event) : null

  if (event.key === 'Tab' || (combo && $comboIndex.get().has(combo))) {
    return false
  }

  const now = placeOf(event.target)
  const pressed = pressedAt.get(keyOf(event))

  if (now.chat !== pressed?.chat && (now.inChat || event.key === 'Escape')) {
    return true
  }

  // Typing from the page moves into the message box and carries on there. Enter needs a fresh press, unless it is
  // working through a stack of approvals, which has its own rule for a held key.
  return (
    now.field !== null &&
    now.field !== pressed?.field &&
    (Boolean(pressed?.field) || (event.key === 'Enter' && !approvalKeyHeld()))
  )
}

if (typeof window !== 'undefined') {
  // From load on, so it runs before every other window listener (the app shortcuts, a question's keys).
  window.addEventListener(
    'keydown',
    event => {
      if (!event.repeat) {
        pressedAt.set(keyOf(event), placeOf(event.target))
      } else if (repeatsElsewhere(event)) {
        event.preventDefault()
        event.stopImmediatePropagation()
      }
    },
    true
  )
  window.addEventListener('keyup', event => pressedAt.delete(keyOf(event)), true)
}
