import { createContext } from 'react'

import { focusComposerInput } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import type { ApprovalCopy } from '@/i18n/types_approval'
import { accessTarget, type ApprovalRequest, isCommandApproval, networkTarget, networkTargetName } from '@/store/prompts'

export type ApprovalChoice = 'once' | 'session' | 'always' | 'deny'

/** What a screen reader hears for the card: who asks, and for what kind of thing. */
export function approvalCardLabel(request: ApprovalRequest, requester: string, copy: ApprovalCopy): string {
  if (isCommandApproval(request)) {
    return copy.spoken.asksCommand(requester)
  }

  return request.kind === 'network' ? copy.spoken.asksNetwork(requester) : copy.spoken.asksAccess(requester)
}

// An announcement names the thing answered, not a whole script: a screen reader reads every character.
const SPOKEN_TARGET_MAX = 120

/** The command, folder or site the answer was about, short enough to be spoken. */
export function approvalSpokenTarget(request: ApprovalRequest): string {
  const access = accessTarget(request)
  const network = networkTarget(request)

  const text = (
    access ? access.path : network ? networkTargetName(network) : request.command.trim() || request.description.trim()
  ).replace(/\s+/g, ' ')

  return text.length > SPOKEN_TARGET_MAX ? `${text.slice(0, SPOKEN_TARGET_MAX - 1)}…` : text
}

/** The final outcome line: the same verb the pressed button showed. */
export function approvalOutcome(request: ApprovalRequest, choice: ApprovalChoice, copy: ApprovalCopy): string {
  const target = approvalSpokenTarget(request)

  const outcome: Record<ApprovalChoice, (target: string) => string> = {
    always: copy.spoken.alwaysAllowed,
    deny: isCommandApproval(request) ? copy.spoken.rejected : copy.spoken.denied,
    once: isCommandApproval(request) ? copy.spoken.approvedOnce : copy.spoken.allowed,
    session: copy.spoken.allowedSession
  }

  return outcome[choice](target)
}

export interface ApprovalAnnouncer {
  /** The agent asking, as the chat names it. */
  requester: string
  announce: (text: string) => void
}

export const ApprovalAnnouncerContext = createContext<ApprovalAnnouncer>({ announce: () => {}, requester: 'Hermes' })

function focusStranded(card: HTMLElement | null): boolean {
  const active = document.activeElement

  return !active || active === document.body || !active.isConnected || Boolean(card?.contains(active))
}

/**
 * After an answer that left focus nowhere (a keyboard or screen reader press
 * on a card that then leaves), the keyboard goes to the next waiting card in
 * the same stack, else to the same conversation's composer — never to
 * <body>, where a screen reader loses its place, and never into another chat.
 */
export function handApprovalFocusOn(card: HTMLElement | null, stack: HTMLElement | null) {
  if (!stack || !focusStranded(card)) {
    return
  }

  const surface = stack.closest<HTMLElement>('[data-composer-target]')
  let tries = 0

  const attempt = () => {
    if (!focusStranded(card)) {
      return
    }

    const next = Array.from(
      stack.querySelectorAll<HTMLElement>('[data-stack-active="true"] [data-slot="tool-approval-card"]')
    ).find(element => element !== card && !element.closest('[inert]'))

    if (next) {
      next.focus({ preventScroll: true })

      return
    }

    // A queued reply re-renders the stack a frame later: give the next card that frame.
    if (stack.querySelector('[data-stack-count]:not([data-stack-count="0"])') && tries < 3) {
      tries += 1
      window.setTimeout(attempt, 16)

      return
    }

    focusComposerInput(surface?.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`) ?? null)
  }

  window.setTimeout(attempt, 0)
}
