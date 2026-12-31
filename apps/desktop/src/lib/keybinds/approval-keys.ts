import { useLayoutEffect, useRef } from 'react'

import { getActiveComposer } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { queryAllVisible, usePaneVisible } from '@/components/pane-shell/pane-visibility'

import { isEditableTarget } from './combo'
import { composerFocusBlockedBySurface, isActivateOnEnterTarget } from './composer-focus-keys'

/** The terminal clients give their approval prompts the same half second (#138730). */
export const APPROVAL_KEY_GRACE_MS = 500

const stackShownAt = new WeakMap<HTMLElement, number>()

/** 'spent': the press came too early, so holding it on never approves either. */
let heldStack: HTMLElement | 'spent' | null = null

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

/** Ref for a chat's stack host. Times the stack coming on screen (its first card, or its tab brought to
 *  the front), never each card, so a held Enter still drains the cards behind the first (#107073). */
export function useApprovalStackClock(sessionId: null | string, waiting: boolean) {
  const ref = useRef<HTMLElement | null>(null)
  const shown = usePaneVisible() && waiting

  useLayoutEffect(() => {
    if (shown && ref.current) {
      stackShownAt.set(ref.current, performance.now())
    }
  }, [sessionId, shown])

  return ref
}

/** An Enter that lands as the first card appears was meant for something else. Escape and clicks act at once. */
function pressOwner(event: KeyboardEvent, stack: HTMLElement): HTMLElement | 'spent' {
  const shownFor = performance.now() - (stackShownAt.get(stack) ?? -Infinity)

  return event.key === 'Enter' && shownFor < APPROVAL_KEY_GRACE_MS ? 'spent' : stack
}

/** One dispatch per keydown, never one listener per card or per session. */
/** The button a key press answers. A job card asks to run work later, unwatched: a held Enter that
 *  drained the command cards above it never approves one unseen; it takes a fresh keypress (GottZ). */
function approvalKeyTarget(
  event: KeyboardEvent,
  stack: HTMLElement | null | undefined,
  runTarget: HTMLElement | null | undefined
): HTMLButtonElement | undefined {
  if (heldStack === 'spent') {
    return undefined
  }

  if (event.key === 'Enter' && !event.repeat && runTarget) {
    return runTarget as HTMLButtonElement
  }

  const selector = event.key === 'Enter' ? '[data-approval-run]' : '[data-approval-deny]'

  const button = Array.from(stack?.querySelectorAll<HTMLButtonElement>(selector) ?? []).find(
    candidate => !candidate.closest('[inert]')
  )

  return event.repeat && button?.closest('[data-approval-kind="schedule"]') ? undefined : button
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

    if (event.key === 'Enter' && isActivateOnEnterTarget(target) && !runTarget && !emptyComposer) {
      return false
    }

    if (runTarget && !stack.contains(runTarget)) {
      return false
    }

    event.preventDefault()
    event.stopPropagation()
    heldStack = pressOwner(event, stack)
  }

  const button = approvalKeyTarget(event, stack, runTarget)

  // While the first reply is in flight, repeat does nothing. Once the exact
  // card is removed, the next keydown sees the next card. No implicit allow-all.
  if (button && !button.disabled) {
    button.click()
  }

  return true
}
