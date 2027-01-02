import { getActiveComposer } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { queryAllVisible } from '@/components/pane-shell/pane-visibility'

import { isEditableTarget } from './combo'
import { composerFocusBlockedBySurface, isActivateOnEnterTarget } from './composer-focus-keys'

let heldStack: HTMLElement | null = null
// The held key was pressed before the card now in front could be answered: it answers nothing more.
let heldSpent = false

export const approvalKeyHeld = (): boolean => heldStack !== null

export function releaseApprovalKey(): void {
  heldStack = null
  heldSpent = false
}

/** A card this window did not answer was replaced in the stack around `within`: a key still down from that
 *  stack must be released and pressed again. A key held in another chat keeps answering that chat. */
export function spendHeldApprovalKey(within: Element | null): void {
  heldSpent ||= Boolean(heldStack?.contains(within))
}

/** The stack's front card has just been replaced and nothing in it takes input yet (`CardStack.onReplaced`). */
const isWaiting = (stack: HTMLElement | undefined): boolean => Boolean(stack?.querySelector('[data-stack-waiting]'))

/** A front card that takes the approval keys, or one still waiting, which swallows them. */
const TAKES_KEYS = '[data-stack-active="true"], [data-stack-waiting]'

function activeApprovalStack(focused: HTMLElement | null): HTMLElement | undefined {
  // A key pressed on a card answers that card's chat, whichever chat holds the message box. While that
  // card waits, the key stops there: it never goes on to another chat's card.
  const own = focused?.closest<HTMLElement>('[data-approval-stack]')

  if (own?.querySelector(TAKES_KEYS)) {
    return own
  }

  const target = getActiveComposer('approval')

  return queryAllVisible<HTMLElement>('[data-approval-stack]').find(stack => {
    const surface = stack.closest<HTMLElement>('[data-composer-target]')

    return (
      Boolean(stack.querySelector(TAKES_KEYS)) &&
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

/** Whether a fresh press is an approval shortcut for `stack`, not typing or another control's key. */
function isStackPress(
  key: string,
  stack: HTMLElement,
  target: HTMLElement | null,
  runTarget: HTMLElement | null | undefined
): boolean {
  const composer = target?.closest(`[data-slot="${RICH_INPUT_SLOT}"]`)
  const emptyComposer = composer && !target?.textContent?.trim()
  // With the expired card gone, Escape in a composer that holds a draft would stop the turn.
  const cancelsTurn = composer && key === 'Escape' && isWaiting(stack)

  if (isEditableTarget(target) && !emptyComposer && !cancelsTurn) {
    return false
  }

  if (key === 'Enter' && isActivateOnEnterTarget(target) && !runTarget && !emptyComposer) {
    return false
  }

  return !runTarget || stack.contains(runTarget)
}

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
  const waiting = isWaiting(stack)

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
    if (!stack || !isStackPress(event.key, stack, target, runTarget)) {
      return false
    }

    heldStack = stack
    heldSpent = waiting
    event.preventDefault()
    event.stopPropagation()
  }

  if (heldSpent || waiting) {
    return true
  }

  const button = approvalKeyTarget(event, stack, runTarget)

  // While the first reply is in flight, repeat does nothing. Once the exact
  // card is removed, the next keydown sees the next card. No implicit allow-all.
  if (button && !button.disabled) {
    button.click()
  }

  return true
}
