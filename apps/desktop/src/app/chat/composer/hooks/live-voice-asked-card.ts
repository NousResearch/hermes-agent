/**
 * The card a live voice reads aloud (a clarify question or an approval the running turn is blocked
 * on) and the user's spoken answer to it. A card is asked once; the user's words answer it at most
 * once, and an utterance has ONE owner: the first claim on it (a delegation for it, the card it
 * answers, the aside it becomes) decides, and every later claim reads that decision, even one made
 * while the first is still awaiting the card's answer.
 */
import type { VoicePrompt, VoicePrompts } from '@/store/voice-prompts'

/** How many recent utterances' owners are remembered (claims for one arrive within seconds). */
const UTTERANCES_KEPT = 8

export class LiveAskedCard {
  /** The card asked aloud (its key), and the one already answered by voice. */
  private asked: null | string = null
  private answered: null | string = null
  /** What each recent utterance went to: whether it answered the asked card (null: no card was
   *  pending when it was first claimed). */
  private readonly owners = new Map<number, null | Promise<boolean>>()

  /** The session's cards, read when used (the composer passes a fresh object each render). */
  constructor(private readonly prompts: () => undefined | VoicePrompts) {}

  /** Card `prompt` has not been read aloud yet. */
  isNew(prompt: VoicePrompt): boolean {
    return prompt.key !== this.asked
  }

  markAsked(prompt: VoicePrompt): void {
    this.asked = prompt.key
  }

  /** Claim utterance `id`: whether its words answered the card asked aloud (null: no card was
   *  pending when it was first claimed). Decided once per utterance. */
  claim(id: number, text: string): null | Promise<boolean> {
    if (!this.owners.has(id)) {
      this.owners.set(id, this.answer(text))

      for (const old of this.owners.keys()) {
        if (this.owners.size <= UTTERANCES_KEPT) {
          break
        }

        this.owners.delete(old)
      }
    }

    return this.owners.get(id) ?? null
  }

  /** The user's words answering the card asked aloud: null when no asked card is pending, else
   *  whether they answered it (then nothing else may use them). */
  private answer(text: string): null | Promise<boolean> {
    const prompts = this.prompts()
    const prompt: null | VoicePrompt = prompts?.pending() ?? null

    if (!prompts || !prompt || prompt.key !== this.asked || !text.trim()) {
      return null
    }

    if (this.answered === prompt.key) {
      return Promise.resolve(true)
    }

    this.answered = prompt.key

    return prompts.answer(prompt, text).then(
      answered => {
        if (!answered) {
          this.answered = null
        }

        return answered
      },
      () => {
        this.answered = null

        return false
      }
    )
  }
}
