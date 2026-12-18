/**
 * After a newcomer's first result, their next new chat may offer a specialist on that same brief.
 *
 * - The first task is one assistant: nothing here shows before a task of theirs has finished.
 * - Due: a newcomer with exactly one chat in which a task finished, and no mark yet. A second
 *   finished chat retires it (the check-in takes that landing), as does taking or declining it.
 * - Opt-in: taking it only drafts the request in the composer, carrying the person's own first
 *   brief, so they read and send it themselves. The specialist is a subagent of the same assistant;
 *   no team, role or profile is created.
 *
 * Comparison with current onboarding (an internal experiment, off by default):
 * - Active only when BOTH hold: the internal build switch is on (`VITE_HERMES_SPECIALIST_EXPERIMENT=1`
 *   at build/serve time, never set by a release build) AND this profile has opted in to usage
 *   statistics (`desktopMetricsEnabled()`). Usage-statistics consent alone never withholds the offer.
 * - Active at a newcomer's first result: they are put in one of two arms at random, kept in the
 *   guidance ledger: `offer` (this offer) or `current` (onboarding as it was before it: no offer).
 * - Each arm reports one first-run step through the existing consent-gated onboarding funnel:
 *   `second_task_offer` / `second_task_current` is reached at the first result and completed when a
 *   second chat finishes a task. A step still open on a later launch is reported `abandoned` by the
 *   funnel itself. The `offer` arm also reports `specialist_offer` reached when shown and completed
 *   when taken. Nothing else: no chat id, brief or text.
 * - Inactive (switch off, or statistics off / not answered yet): no arm is assigned, the offer
 *   shows, and nothing is recorded, stored or held for a later replay. An arm kept from an earlier
 *   active period is ignored while inactive: the offer shows and nothing is sent.
 */

import { atom, computed } from 'nanostores'

import { getSessionMessages } from '@/api/sessions'
import type { SessionMessage } from '@/types/hermes'

import { $desktopMetricsGate, closeOnboardingStep, desktopMetricsEnabled, recordOnboarding } from './desktop-metrics'
import { $newcomer } from './first-time-splash'
import { $guidanceLedger, markGuidance, type SpecialistArm } from './guidance-ledger'

/** A long first brief is carried up to this many characters. */
export const BRIEF_MAX_CHARS = 4000

/** The internal experiment switch: the build flag, off unless an internal build or dev server sets
 *  it. An atom only so tests can flip it; nothing in the app writes it. */
export const $specialistExperimentSwitch = atom<boolean>(import.meta.env.VITE_HERMES_SPECIALIST_EXPERIMENT === '1')

/** The comparison runs: the internal switch is on and this profile has opted in to statistics. */
export const specialistExperimentActive = () => $specialistExperimentSwitch.get() && desktopMetricsEnabled()

export const $specialistOfferDue = computed(
  [$newcomer, $guidanceLedger, $desktopMetricsGate, $specialistExperimentSwitch],
  (newcomer, ledger, gate, experiment) =>
    newcomer &&
    ledger.finishedTaskChats?.length === 1 &&
    ledger.specialistOffer === undefined &&
    !(experiment && gate === 'on' && ledger.specialistArm === 'current')
)

const SECOND_TASK_STEP = { current: 'second_task_current', offer: 'second_task_offer' } as const

/** A newcomer's finished-chat count just moved to `count`. Assigns the comparison arm at the first
 *  result (active experiment only) and reports that arm's second-task step. */
export function noteSpecialistExperimentTask(count: number, pick: () => number = Math.random): void {
  if (!specialistExperimentActive()) {
    return
  }

  const ledger = $guidanceLedger.get()

  if (count === 1 && !ledger.specialistArm) {
    const arm: SpecialistArm = pick() < 0.5 ? 'current' : 'offer'

    $guidanceLedger.set({ ...ledger, specialistArm: arm })
    recordOnboarding(SECOND_TASK_STEP[arm], 'reached')

    return
  }

  if (count === 2 && ledger.specialistArm) {
    recordOnboarding(SECOND_TASK_STEP[ledger.specialistArm], 'completed')
  }
}

const measured = () => specialistExperimentActive() && $guidanceLedger.get().specialistArm === 'offer'

/** The offer is on screen (reported for the `offer` arm of an active experiment only). */
export function noteSpecialistOfferShown(): void {
  if (measured()) {
    recordOnboarding('specialist_offer', 'reached')
  }
}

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
  if (measured()) {
    recordOnboarding('specialist_offer', 'completed')
  }

  markGuidance('specialistOffer', 'taken')
}

export function declineSpecialistOffer(): void {
  if (measured()) {
    closeOnboardingStep('specialist_offer')
  }

  markGuidance('specialistOffer', 'declined')
}
