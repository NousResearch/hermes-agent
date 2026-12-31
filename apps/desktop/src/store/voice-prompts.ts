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
import { spokenChoice, unclearChoice } from './spoken-choice'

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
  /** Said before a card that is read again: the answer to it was not clear. */
  notChosen: string
}

/** Whether the words answered the card. 'again': they were about it but picked nothing, so they are
 *  used up, the card stays open and it is read again. */
export type VoiceAnswer = 'again' | boolean

/** The seam a voice conversation uses: what is pending, how to ask it (`again`: once more, after an
 *  unclear answer), how to answer it. */
export interface VoicePrompts {
  /** What the words are to the card: a clear yes that approves it, another answer it takes, or null. */
  readAnswer?: (prompt: VoicePrompt, transcript: string) => 'answers' | 'approves' | null
  pending: () => null | VoicePrompt
  speech: (prompt: VoicePrompt, again?: boolean) => string
  answer: (prompt: VoicePrompt, transcript: string) => Promise<VoiceAnswer>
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
export function voicePromptSpeech(prompt: VoicePrompt, copy: VoicePromptCopy, again = false): string {
  if (prompt.kind === 'approval') {
    return copy.approval(prompt.question)
  }

  const list = prompt.choices.map((choice, index) => `${index + 1}, ${choice}`).join('; ')
  const question = list ? `${prompt.question} ${copy.choices(list)}` : prompt.question

  return again ? `${copy.notChosen} ${question}` : question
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

/** Answer the prompt with what the user said. False when the words do not answer it (an approval
 *  needs a yes or a no) or it is already gone. A clarify takes a clearly named choice, else the words;
 *  words that refuse a choice or name two leave the card open ('again', spoken-choice.ts). */
export async function answerVoicePrompt(prompt: VoicePrompt, transcript: string): Promise<VoiceAnswer> {
  if (pendingVoicePrompt(prompt.sessionId)?.key !== prompt.key) {
    return false
  }

  if (prompt.kind === 'approval') {
    const choice = spokenApproval(transcript)

    return choice ? answerSpokenApproval(prompt.sessionId, choice) : false
  }

  const choice = spokenChoice(transcript, prompt.choices)

  if (choice === null && unclearChoice(transcript, prompt.choices)) {
    return 'again'
  }

  const answer = choice ?? transcript.trim()

  return Boolean(answer) && answerParkedCard(prompt.sessionId, answer)
}
