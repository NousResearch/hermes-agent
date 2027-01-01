import { createContext, useCallback, useEffect, useMemo, useState } from 'react'

import { focusComposerInput } from '@/app/chat/composer/focus'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import type { ApprovalCopy } from '@/i18n/types_approval'
import { accessTarget, type ApprovalRequest, networkTarget, networkTargetName } from '@/store/prompts'

export type ApprovalChoice = 'once' | 'session' | 'always' | 'deny'

// An announcement names the thing answered, not a whole script: a screen reader reads every character.
const SPOKEN_TARGET_MAX = 120

/** The command, file, folder or site the answer was about, short enough to be spoken. */
function spokenTarget(request: ApprovalRequest): string {
  const access = accessTarget(request)
  const network = networkTarget(request)

  const text = (
    access?.path ??
    (network && networkTargetName(network)) ??
    request.fileDiff?.path ??
    (request.command.trim() || request.description.trim())
  ).replace(/\s+/g, ' ')

  return text.length > SPOKEN_TARGET_MAX ? `${text.slice(0, SPOKEN_TARGET_MAX - 1)}…` : text
}

/** The final outcome line: the same verb the pressed button showed. */
export function approvalOutcome(
  request: ApprovalRequest,
  choice: ApprovalChoice,
  command: boolean,
  spoken: ApprovalCopy['spoken']
): string {
  const outcome: Record<ApprovalChoice, (target: string) => string> = {
    always: spoken.alwaysAllowed,
    deny: command ? spoken.rejected : spoken.denied,
    once: command ? spoken.approvedOnce : spoken.allowed,
    session: spoken.allowedSession
  }

  return outcome[choice](spokenTarget(request))
}

export interface ApprovalAnnouncer {
  announce: (...lines: string[]) => void
  /** The agent asking, by the name its chat shows. */
  requester: string
}

export const ApprovalAnnouncerContext = createContext<ApprovalAnnouncer>({ announce: () => {}, requester: 'Hermes' })

// Lines already spoken stay behind only so that adding one never removes one still being read.
const SPOKEN_KEPT = 4

// Requests already announced: a remount (tab switch, replay) never repeats one. Ids are unique per request.
const announced = new Set<string>()

/** The lines this conversation's live region holds. Every waiting card adds one line, once, however
 *  many arrive together; a hidden tab's cards wait until it is shown, since nothing there is read.
 *  *spoken* gives a card's line. */
export function useApprovalAnnouncements(
  sessionId: string | null,
  requests: ApprovalRequest[],
  visible: boolean,
  spoken: (request: ApprovalRequest) => string
) {
  const [lines, setLines] = useState<{ id: number; text: string }[]>([])

  const announce = useCallback((...texts: string[]) => {
    setLines(kept => {
      const next = (kept.at(-1)?.id ?? 0) + 1

      return [...kept.slice(-SPOKEN_KEPT), ...texts.map((text, index) => ({ id: next + index, text }))]
    })
  }, [])

  useEffect(() => {
    // An older backend sends no id: its one card per chat counts as new again once it has left.
    const legacy = `legacy:${sessionId}`
    const keyOf = (request: ApprovalRequest) => request.requestId ?? request.serverRequestId ?? legacy

    if (!requests.some(request => keyOf(request) === legacy)) {
      announced.delete(legacy)
    }

    const fresh = visible ? requests.filter(request => !announced.has(keyOf(request))) : []

    if (fresh.length) {
      fresh.forEach(request => announced.add(keyOf(request)))
      announce(...fresh.map(spoken))
    }
  }, [announce, requests, sessionId, spoken, visible])

  return useMemo(() => ({ announce, lines }), [announce, lines])
}

function focusStranded(card: HTMLElement | null): boolean {
  const active = document.activeElement

  return !active || active === document.body || !active.isConnected || Boolean(card?.contains(active))
}

/** The message box of the chat *stack* belongs to. A popped-out composer lives under <body>, so it is
 *  found by the id of the chat surface that owns it. */
function composerEditorOf(stack: HTMLElement): HTMLElement | null {
  const surface = stack.closest<HTMLElement>('[data-composer-surface-id]')

  const host = Array.from(document.querySelectorAll<HTMLElement>('[data-composer-owner]')).find(
    element => element.dataset.composerOwner === surface?.dataset.composerSurfaceId
  )

  return (host ?? surface)?.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`) ?? null
}

/**
 * After a keyboard or screen reader answer the card leaves with the focus in it. The keyboard then goes
 * to the next waiting card in the same stack, else to the same chat's message box: never to <body>,
 * where a screen reader loses its place, and never into another chat.
 */
export function handApprovalFocusOn(card: HTMLElement | null, stack: HTMLElement | null) {
  let tries = 0

  const attempt = () => {
    if (!stack || !focusStranded(card)) {
      return
    }

    const next = Array.from(
      stack.querySelectorAll<HTMLElement>('[data-stack-active="true"] [data-slot="tool-approval-card"]')
    ).find(element => element !== card && !element.closest('[inert]'))

    if (next) {
      next.focus({ preventScroll: true })
    } else if (stack.querySelector('[data-stack-count]:not([data-stack-count="0"])') && tries < 3) {
      // A queued reply re-renders the stack a frame later: give the next card that frame.
      tries += 1
      window.setTimeout(attempt, 16)
    } else {
      focusComposerInput(composerEditorOf(stack))
    }
  }

  window.setTimeout(attempt, 0)
}

/** The card in *stack* was replaced before it was answered. A keyboard that was on it stays in this stack,
 *  not on <body>, from where its next key would go to the chat that holds the message box. */
export function holdApprovalFocus(stack: HTMLElement | null) {
  if (stack?.contains(document.activeElement)) {
    stack.focus({ preventScroll: true })
  }
}

/** The pause is over: a keyboard held by `holdApprovalFocus` goes on as after an answer. */
export function passHeldApprovalFocus(stack: HTMLElement | null) {
  if (stack && document.activeElement === stack) {
    handApprovalFocusOn(stack, stack.closest<HTMLElement>('[data-approval-stack]'))
  }
}
