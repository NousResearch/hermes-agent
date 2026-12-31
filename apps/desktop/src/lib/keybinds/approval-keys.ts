import { getActiveComposer } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { queryAllVisible } from '@/components/pane-shell/pane-visibility'
import { keyboardPane } from '@/components/pane-shell/tree/keyboard-pane'

import { isEditableTarget } from './combo'
import { composerFocusBlockedBySurface, isActivateOnEnterTarget } from './composer-focus-keys'

let heldStack: HTMLElement | null = null

export const approvalKeyHeld = (): boolean => heldStack !== null

export function releaseApprovalKey(): void {
  heldStack = null
}

function activeApprovalStack(focused: HTMLElement | null): HTMLElement | undefined {
  // A key pressed on a card answers that card's chat, whichever chat holds the message box.
  const own = focused?.closest<HTMLElement>('[data-approval-stack]')

  if (own?.querySelector('[data-stack-active="true"]')) {
    return own
  }

  const target = getActiveComposer('approval')

  return queryAllVisible<HTMLElement>('[data-approval-stack]').find(stack => {
    const surface = stack.closest<HTMLElement>('[data-composer-target]')

    return (
      Boolean(stack.querySelector('[data-stack-active="true"]')) &&
      !stack.closest('[inert]') &&
      (!surface || surface.dataset.composerTarget === target)
    )
  })
}

/** One dispatch per keydown, never one listener per card or per session. */
/** The button a key press answers. A job card asks to run work later, unwatched: a held Enter that
 *  drained the command cards above it never approves one unseen; it takes a fresh keypress (GottZ). */
function approvalKeyTarget(
  event: KeyboardEvent,
  stack: HTMLElement | null | undefined,
  runTarget: HTMLElement | null | undefined
): HTMLButtonElement | undefined {
  if (event.key === 'Enter' && !event.repeat && runTarget) {
    return runTarget as HTMLButtonElement
  }

  const selector = event.key === 'Enter' ? '[data-approval-run]' : '[data-approval-deny]'

  const button = Array.from(stack?.querySelectorAll<HTMLButtonElement>(selector) ?? []).find(
    candidate => !candidate.closest('[inert]')
  )

  return event.repeat && button?.closest('[data-approval-kind="schedule"]') ? undefined : button
}

/** Enter is for the focused control, or for a pane the keyboard was moved to, also when its focused row has gone.
 *  Escape stays app-wide: it runs nothing. */
const enterBelongsElsewhere = (target: HTMLElement | null): boolean =>
  isActivateOnEnterTarget(target) || keyboardPane() !== null

export function handleApprovalKey(event: KeyboardEvent): boolean {
  if (
    event.defaultPrevented ||
    event.isComposing ||
    event.altKey ||
    event.shiftKey ||
    (event.key !== 'Enter' && event.key !== 'Escape') ||
    composerFocusBlockedBySurface()
  ) {
    releaseApprovalKey()

    return false
  }

  const target = event.target instanceof HTMLElement ? event.target : null
  const stack = activeApprovalStack(target)
  const runTarget = target?.closest<HTMLElement>('[data-approval-run]')
  const emptyComposer = target?.closest(`[data-slot="${RICH_INPUT_SLOT}"]`) && !target.textContent?.trim()

  // A held key must have begun on THIS stack, not in a composer, terminal,
  // dialog, or another session that happened to disappear while it was held.
  if (event.repeat) {
    if (!heldStack) {
      return false
    }

    event.preventDefault()
    event.stopPropagation()

    if (stack !== heldStack || event.key !== 'Enter') {
      return true
    }
  } else {
    if (!stack || (isEditableTarget(target) && !emptyComposer)) {
      return false
    }

    if (event.key === 'Enter' && enterBelongsElsewhere(target) && !runTarget && !emptyComposer) {
      return false
    }

    if (runTarget && !stack.contains(runTarget)) {
      return false
    }

    heldStack = stack
    event.preventDefault()
    event.stopPropagation()
  }

  const button = approvalKeyTarget(event, stack, runTarget)

  // While the first reply is in flight, repeat does nothing. Once the exact
  // card is removed, the next keydown sees the next card. No implicit allow-all.
  if (button && !button.disabled) {
    button.click()
  }

  return true
}
