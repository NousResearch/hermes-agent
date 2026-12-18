/**
 * After a newcomer's first result, their next new chat may offer a specialist on that same brief.
 *
 * - The first task is one assistant: nothing here shows before a task of theirs has finished.
 * - Due: a newcomer with exactly one chat in which a task finished, and no mark yet. A second
 *   finished chat retires it (the check-in takes that landing), as does taking or declining it.
 * - Opt-in: taking it only drafts the request in the composer, carrying the person's own first
 *   brief, so they read and send it themselves. The specialist is a subagent of the same assistant;
 *   no team, role or profile is created.
 * - Counts nothing: no metrics are recorded for showing, taking or declining it.
 */

import { computed } from 'nanostores'

import { getSessionMessages } from '@/api/sessions'
import type { SessionMessage } from '@/types/hermes'

import { $newcomer } from './first-time-splash'
import { $guidanceLedger, markGuidance } from './guidance-ledger'

/** A long first brief is carried up to this many characters. */
export const BRIEF_MAX_CHARS = 4000

export const $specialistOfferDue = computed(
  [$newcomer, $guidanceLedger],
  (newcomer, ledger) => newcomer && ledger.finishedTaskChats?.length === 1 && ledger.specialistOffer === undefined
)

function textOf(content: unknown): string {
  if (typeof content === 'string') {
    return content
  }

  if (!Array.isArray(content)) {
    return ''
  }

  return content
    .map(part =>
      typeof part === 'string' ? part : part && typeof part === 'object' ? (part as { text?: unknown }).text : ''
    )
    .filter((text): text is string => typeof text === 'string')
    .join('\n')
}

/** The person's first message in the chat their first task finished in, or null when it cannot be
 *  read (gone, unreachable, or not theirs to read). */
export async function firstBrief(load: typeof getSessionMessages = getSessionMessages): Promise<null | string> {
  const chatId = $guidanceLedger.get().finishedTaskChats?.[0]

  if (!chatId) {
    return null
  }

  try {
    const page = await load(chatId, undefined, { limit: 20, order: 'oldest' })

    const brief = (page.messages ?? [])
      .filter((message: SessionMessage) => message.role === 'user')
      .map(message => textOf(message.content).trim())
      .find(Boolean)

    return brief ? brief.slice(0, BRIEF_MAX_CHARS) : null
  } catch {
    return null
  }
}

export function takeSpecialistOffer(): void {
  markGuidance('specialistOffer', 'taken')
}

export function declineSpecialistOffer(): void {
  markGuidance('specialistOffer', 'declined')
}
