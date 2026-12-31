/**
 * The card a live voice reads aloud (a clarify question or an approval the running turn is blocked
 * on) and the user's spoken answer to it. A card is asked once, and once more after an answer that
 * picked nothing; the user's words answer it at most once, and an utterance has ONE owner: the first
 * claim on it (a delegation for it, the card it answers, the aside it becomes) decides, and every
 * later claim reads that decision, even one made while the first is still awaiting the card's answer.
 */
import { isVoiceStopCommand, isVoiceTaskCancel } from '@/lib/voice-stop-word'
import { repeatsCard, spokenChoice } from '@/store/spoken-choice'
import type { VoicePrompt, VoicePrompts } from '@/store/voice-prompts'

/** How many recent utterances' owners are remembered (claims for one arrive within seconds). */
const UTTERANCES_KEPT = 8
/** Reading a card takes about this long per character; its echo can be transcribed this long after. */
const READ_MS_PER_CHAR = 100
const ECHO_AFTER_MS = 5_000

interface Owner {
  /** Whether the words were for the card. */
  answered: Promise<boolean>
  /** They named one of a question card's options. */
  picked: boolean
}

export class LiveAskedCard {
  /** The card asked aloud (its key), and the one already answered by voice. */
  private asked: null | string = null
  private answered: null | string = null
  /** The card whose answer picked nothing: read once more. It still takes answers meanwhile. */
  private unclear: null | string = null
  /** What was read last, and until when its own echo may still be heard. */
  private read = ''
  private echoUntil = 0
  /** What each recent utterance went to (null: no card was pending when it was first claimed). */
  private readonly owners = new Map<number, null | Owner>()

  /** The session's cards, read when used (the composer passes a fresh object each render). */
  constructor(private readonly prompts: () => undefined | VoicePrompts) {}

  /** Card `prompt` must be read aloud: it was not yet, or the answer to it was unclear. */
  isDue(prompt: VoicePrompt): boolean {
    return prompt.key !== this.asked || prompt.key === this.unclear
  }

  /** What to say to ask `prompt`, now marked as asked. */
  ask(prompt: VoicePrompt): string {
    const again = prompt.key === this.unclear
    this.asked = prompt.key
    this.unclear = null
    this.read = this.prompts()?.speech(prompt, again) ?? prompt.question
    this.echoUntil = Date.now() + this.read.length * READ_MS_PER_CHAR + ECHO_AFTER_MS

    return this.read
  }

  /** Claim utterance `id`: whether its words answered the card asked aloud (null: no card was
   *  pending when it was first claimed). Decided once per utterance. */
  claim(id: number, text: string): null | Promise<boolean> {
    // Never the card's, and more words may follow ("Stop. Actually, the second one").
    if (!this.owners.has(id) && this.endsCall(text)) {
      return null
    }

    if (!this.owners.has(id)) {
      this.owners.set(id, this.answer(text))

      for (const old of this.owners.keys()) {
        if (this.owners.size <= UTTERANCES_KEPT) {
          break
        }

        this.owners.delete(old)
      }
    }

    return this.owners.get(id)?.answered ?? null
  }

  /** The same for words the voice took as "cancel the task": a question card has them first ("Cancel"
   *  of Cancel / Send, "don't send it"). Null, and the task is cancelled, for a cancel phrase that names
   *  no option, an approval, or no card. */
  claimCancel(id: number, text: string): null | Promise<boolean> {
    const owner = this.owners.get(id)

    if (owner?.picked) {
      return owner.answered
    }

    const choices = this.openQuestion()?.choices

    if (!choices || (isVoiceTaskCancel(text) && spokenChoice(text, choices) === null)) {
      return null
    }

    return this.claim(id, text)
  }

  /** A stop phrase ends the call, unless utterance `id` picked the option of that name. */
  picked(id: number): boolean {
    return this.owners.get(id)?.picked ?? false
  }

  /** The question card read aloud, still open. */
  openQuestion(): null | VoicePrompt {
    const prompt = this.prompts()?.pending() ?? null

    return prompt?.kind === 'clarify' && prompt.key === this.asked ? prompt : null
  }

  private endsCall(text: string): boolean {
    const question = this.openQuestion()

    return question !== null && isVoiceStopCommand(text) && spokenChoice(text, question.choices) === null
  }

  /** The user's words answering the card asked aloud: null when no asked card is pending, else
   *  whether they were for it (then nothing else may use them), clear or not. */
  private answer(text: string): null | Owner {
    const prompts = this.prompts()
    const prompt: null | VoicePrompt = prompts?.pending() ?? null

    if (!prompts || !prompt || prompt.key !== this.asked || !text.trim()) {
      return null
    }

    const question = prompt.kind === 'clarify'
    const owner: Owner = { answered: Promise.resolve(true), picked: false }

    // The card heard through the speakers is nobody's answer: used up, and not read again for it.
    if (
      this.answered === prompt.key ||
      (question && Date.now() < this.echoUntil && repeatsCard(text, this.read, prompt.choices))
    ) {
      return owner
    }

    this.answered = prompt.key
    owner.picked = question && spokenChoice(text, prompt.choices) !== null

    const failed = () => {
      this.answered = null
      owner.picked = false

      return false
    }

    owner.answered = prompts.answer(prompt, text).then(answered => {
      if (answered === 'again') {
        this.answered = null
        this.unclear = prompt.key
      }

      return answered ? true : failed()
    }, failed)

    return owner
  }
}
