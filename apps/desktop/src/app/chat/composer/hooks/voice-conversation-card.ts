// The card (a clarify question or an approval) a voice conversation reads aloud: when to read it, and
// whether words heard over it are its answer, its own echo, or a stop phrase.

import type { OwnerScope } from '@/api/client'
import { audibleSpeechBetween, markSpeechAudible } from '@/lib/voice-audible-speech'
import { playSpeechText } from '@/lib/voice-playback'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'
import { repeatsCard, spokenChoice, unclearChoice } from '@/store/spoken-choice'
import type { VoicePrompts } from '@/store/voice-prompts'

/** The card read aloud (its key). `again`: an answer to it picked nothing, so it is read once more. */
export interface AskedCard {
  again: boolean
  key: null | string
}

/** The echo of a card can be transcribed this long after it was heard. */
const CARD_ECHO_WINDOW_MS = 5_000

/** The pending card, once it was read aloud. */
export function askedPrompt(prompts: undefined | VoicePrompts, asked: AskedCard) {
  const prompt = prompts?.pending() ?? null

  return prompt && prompt.key === asked.key ? prompt : null
}

/** What to say for the pending card when it was not read yet or must be read again; now `asked`. */
export function cardToRead(prompts: undefined | VoicePrompts, asked: { current: AskedCard }): null | string {
  const prompt = prompts?.pending() ?? null
  const again = prompt?.key === asked.current.key

  if (!prompts || !prompt || (again && !asked.current.again)) {
    return null
  }

  asked.current = { again: false, key: prompt.key }

  return prompts.speech(prompt, again)
}

/** Read a card aloud. A relayed voice does not say which text its audio is, so the echo check gets it
 *  here, from the first sound on. */
export async function readCard(speech: string, owner: OwnerScope): Promise<void> {
  let ended = () => {}

  try {
    await playSpeechText(speech, {
      ...owner,
      onFirstAudio: () => {
        ended = markSpeechAudible(speech)
      },
      source: 'voice-conversation'
    })
  } finally {
    ended()
  }
}

/** Hermes heard itself: the reply (`likeReply`, a loose match), or the question card it was reading. For
 *  that card the match is exact: "Cancel please" is close to its text, and an answer. */
export function hearsItself(
  transcript: string,
  likeReply: boolean,
  prompts: undefined | VoicePrompts,
  asked: AskedCard
): boolean {
  const prompt = askedPrompt(prompts, asked)

  if (prompt?.kind !== 'clarify') {
    return likeReply
  }

  const { choices } = prompt
  const now = Date.now()

  if (repeatsCard(transcript, audibleSpeechBetween(now - CARD_ECHO_WINDOW_MS, now), choices)) {
    return true
  }

  return likeReply && spokenChoice(transcript, choices) === null && !unclearChoice(transcript, choices)
}

/** A stop phrase, unless it names an option of the card asked aloud ("Cancel" of Cancel / Send). */
export function stopsChat(transcript: string, prompts: undefined | VoicePrompts, asked: AskedCard): boolean {
  return (
    isVoiceStopCommand(transcript) && spokenChoice(transcript, askedPrompt(prompts, asked)?.choices ?? []) === null
  )
}
