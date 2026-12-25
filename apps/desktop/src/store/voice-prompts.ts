import { $clarifyRequests, bareChoice, type ClarifyRequest } from './clarify'
import { $gateway } from './gateway'
import { answerParkedCard } from './parked-card-answers'
import {
  accessTarget,
  answerApproval,
  type ApprovalRequest,
  clearApprovalRequest,
  networkTarget,
  networkTargetName,
  replayPendingApproval,
  sessionApprovalRequests
} from './prompts'

/**
 * A blocking card (a clarify question or an approval) raised by the turn a voice conversation is
 * waiting on, asked out loud and answered by voice. The card on screen stays live: answering it
 * there settles the same request, and a voice answer clears the card the same way a click does.
 */

export interface VoicePrompt {
  /** One question or one approval: `clarify:<request>:<qid>` / `approval:<request>`. */
  key: string
  kind: 'approval' | 'clarify'
  question: string
  choices: string[]
  sessionId: string
}

export interface VoicePromptCopy {
  approval: (what: string) => string
  choices: (list: string) => string
}

/** The seam a voice conversation uses: what is pending, how to ask it, how to answer it. */
export interface VoicePrompts {
  /** What the words are to the card: a clear yes that approves it, another answer it takes, or null. */
  readAnswer?: (prompt: VoicePrompt, transcript: string) => 'answers' | 'approves' | null
  pending: () => null | VoicePrompt
  speech: (prompt: VoicePrompt) => string
  answer: (prompt: VoicePrompt, transcript: string) => Promise<boolean>
}

const SPOKEN_DETAIL_MAX_CHARS = 160

function firstOpenQuestion(request: ClarifyRequest) {
  return request.questions.find(question => !(question.qid in (request.lockedAnswers ?? {})))
}

function approvalWhat(request: ApprovalRequest): string {
  const access = accessTarget(request)
  const network = networkTarget(request)
  const what = access ? `use the folder ${access.path}` : network ? `reach ${networkTargetName(network)}` : ''

  return (what || request.description.trim() || `run ${request.command}`).slice(0, SPOKEN_DETAIL_MAX_CHARS)
}

/** `VoicePrompts.readAnswer`. */
export function readCardAnswer(prompt: VoicePrompt, transcript: string): 'answers' | 'approves' | null {
  const answer = prompt.kind === 'approval' ? spokenApproval(transcript) : spokenChoice(transcript, prompt.choices)

  return answer === null ? null : prompt.kind === 'approval' && answer === 'once' ? 'approves' : 'answers'
}

/** The card the session's turn is blocked on, clarify first (it is what the agent asked). */
export function pendingVoicePrompt(sessionId: null | string | undefined): null | VoicePrompt {
  if (!sessionId) {
    return null
  }

  const clarify = $clarifyRequests.get()[sessionId]
  const question = clarify && firstOpenQuestion(clarify)

  if (clarify && question) {
    return {
      choices: (question.choices ?? []).map(bareChoice),
      key: `clarify:${clarify.requestId}:${question.qid}`,
      kind: 'clarify',
      question: question.question,
      sessionId
    }
  }

  const approval = sessionApprovalRequests(sessionId).get()[0]

  return approval
    ? {
        choices: [],
        key: `approval:${approval.requestId ?? approval.serverRequestId ?? 'legacy'}`,
        kind: 'approval',
        question: approvalWhat(approval),
        sessionId
      }
    : null
}

/** What the voice says to ask it. */
export function voicePromptSpeech(prompt: VoicePrompt, copy: VoicePromptCopy): string {
  if (prompt.kind === 'approval') {
    return copy.approval(prompt.question)
  }

  const list = prompt.choices.map((choice, index) => `${index + 1}, ${choice}`).join('; ')

  return list ? `${prompt.question} ${copy.choices(list)}` : prompt.question
}

const normalize = (text: string) =>
  text
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[^\p{L}\p{N}\s']/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()

// A refusal word anywhere wins: "Okay, don't run it", "sure... no wait" and "yeah no" all deny.
const NO_RE =
  /(?:^| )(?:no|nope|nah|not|never|never mind|don't|dont|do not|deny|denied|reject|cancel|stop|abort|refuse|negative)(?= |$)|n't(?= |$)/

// An approval is the whole answer made of yes-phrases, optionally joined by "and", with a lead-in
// ("Hermes", "um") and a polite tail ("please", "thanks"), nothing else. A yes with a condition
// ("yes, but delete the other folder first"), a hesitation ("sure wait"), a sentence the transcript
// cut off ("okay and") or a question ("you sure?") is no answer: the card stays pending.
const YES_WORDS =
  "yes|yeah|yep|yup|sure|ok|okay|alright|all right|approve|approved|approve it|allow|allowed|allow it|confirm|confirmed|go ahead|go for it|do it|run it|proceed|please do|fine|absolutely|definitely|of course|sounds good|correct"

const LEAD_WORDS = 'hermes|um|uh|well|oh'
const TAIL_WORDS = 'please|thanks|thank you|hermes'
const YES_ONLY_RE = new RegExp(
  `^(?:(?:${LEAD_WORDS}) )*(?:${YES_WORDS})(?: (?:and )?(?:${YES_WORDS}))*(?: (?:${TAIL_WORDS}))*$`
)
const QUESTION_RE = /[?\uff1f\u061f]/

/** A clear yes → once, a refusal anywhere → deny, anything else → null (the card stays pending). */
export function spokenApproval(transcript: string): 'deny' | 'once' | null {
  const said = normalize(transcript)

  if (NO_RE.test(said)) {
    return 'deny'
  }

  return !QUESTION_RE.test(transcript) && YES_ONLY_RE.test(said) ? 'once' : null
}

const ORDINALS: Readonly<Record<string, number>> = {
  fifth: 4,
  first: 0,
  fourth: 3,
  second: 1,
  third: 2
}

const NUMBERS: Readonly<Record<string, number>> = { five: 4, four: 3, one: 0, three: 2, two: 1 }

/** The choice an answer names: its label, an ordinal ("the second one", "last"), or "option 2". */
export function spokenChoice(transcript: string, choices: readonly string[]): null | string {
  const said = normalize(transcript)
  // The whole label said wins, then the longest one contained: "Paris, Texas" is not "Paris".
  const named =
    choices.find(choice => normalize(choice) === said) ??
    choices
      .filter(choice => normalize(choice) && said.includes(normalize(choice)))
      .sort((a, b) => normalize(b).length - normalize(a).length)[0]

  if (named) {
    return named
  }

  const words = said.split(' ')
  const ordinal = words.find(word => word in ORDINALS || word === 'last')

  const index =
    ordinal === 'last'
      ? choices.length - 1
      : ordinal
        ? ORDINALS[ordinal]
        : (() => {
            const at = words.findIndex(word => /^(?:option|number|choice)$/.test(word))
            const pick = at >= 0 ? words[at + 1] : words.length === 1 ? words[0] : undefined

            return pick === undefined ? -1 : /^\d+$/.test(pick) ? Number(pick) - 1 : (NUMBERS[pick] ?? -1)
          })()

  return index >= 0 && index < choices.length ? choices[index] : null
}

async function answerSpokenApproval(sessionId: string, choice: 'deny' | 'once'): Promise<boolean> {
  const request = sessionApprovalRequests(sessionId).get()[0]

  if (!request) {
    return false
  }

  const gateway = $gateway.get()
  await answerApproval(gateway, request, choice)
  clearApprovalRequest(request.sessionId, request.requestId)
  void replayPendingApproval(gateway, request.sessionId).catch(() => undefined)

  return true
}

/** Answer the prompt with what the user said. False when the words do not answer it or it is already
 *  gone. A choice-based clarify keeps non-exact refusals pending, including the free-text fallback. */
export async function answerVoicePrompt(prompt: VoicePrompt, transcript: string): Promise<boolean> {
  if (pendingVoicePrompt(prompt.sessionId)?.key !== prompt.key) {
    return false
  }

  if (prompt.kind === 'approval') {
    const choice = spokenApproval(transcript)

    return choice ? answerSpokenApproval(prompt.sessionId, choice) : false
  }

  const said = normalize(transcript)

  // Exact labels such as "Cancel" remain valid; other refusals must not fall through to free text.
  if (prompt.choices.length && NO_RE.test(said) && !prompt.choices.some(choice => normalize(choice) === said)) {
    return false
  }

  const answer = spokenChoice(transcript, prompt.choices) ?? transcript.trim()

  return Boolean(answer) && answerParkedCard(prompt.sessionId, answer)
}
