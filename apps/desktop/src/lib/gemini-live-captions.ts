/**
 * Gemini Live's output transcription, cleaned to the words the voice said.
 *
 * While it calls a tool, Gemini sometimes transcribes the call itself, glued to a run of stray
 * non-ASCII characters: `াবাদcall:ask_hermes{request:What's the weather` (recorded live, in a frame
 * with no audio). That text may arrive split over chunks: before its `{`, or with its `}` chunks
 * later, or never closed. `<no speech>` tokens are dropped too.
 */

const NO_SPEECH = /<no speech>(\{[^}]*\})?/gi
/** A tool call with its glued prefix, up to its `}` or the chunk's end (still open). */
const TOOL_CALL = /[^\s\p{ASCII}]*\bcall:\s*[a-z_]+\s*\{[^}]*(\}|$)/giu
/** A chunk ending where a tool call may be starting (`…call`, `…call:ask_hermes`): held back. */
const PARTIAL_CALL = /[^\s\p{ASCII}]*\bcall(:\s*[a-z_]*\s*)?$/iu
/** An open leak never runs past this many characters: the rest is speech again. */
const OPEN_LEAK_MAX_CHARS = 200

export class GeminiCaptionFilter {
  /** Inside a leaked call's braces: chunks up to its `}` are its tail. */
  private open = false
  private openChars = 0
  /** The end of the last chunk, held until the next shows whether a tool call starts there. */
  private held = ''

  /** The spoken text of one transcription chunk. `withAudio`: the chunk came with model audio
   *  (speech; a leak arrives without), which ends an open leak. */
  push(chunk: string, withAudio: boolean): string {
    let text = this.held + chunk
    this.held = ''

    if (this.open) {
      text = this.leakTail(text, chunk.length, withAudio)
    }

    text = text.replace(NO_SPEECH, '').replace(TOOL_CALL, (leak: string, brace: string) => {
      this.open = !brace
      this.openChars = leak.length

      return ''
    })

    const partial = this.open ? null : PARTIAL_CALL.exec(text)

    if (partial) {
      this.held = partial[0]
      text = text.slice(0, partial.index)
    }

    return text
  }

  /** The turn ended: whatever was held is speech after all. */
  end(): string {
    const held = this.held
    this.reset()

    return held.replace(NO_SPEECH, '')
  }

  /** A fresh connection: nothing of the last turn carries over. */
  reset(): void {
    this.open = false
    this.openChars = 0
    this.held = ''
  }

  /** `text` after an open leak's tail: up to its `}`; all of it while the leak goes on. */
  private leakTail(text: string, chunkChars: number, withAudio: boolean): string {
    const close = text.indexOf('}')

    if (close >= 0) {
      this.open = false

      return text.slice(close + 1)
    }

    this.openChars += chunkChars

    if (withAudio || this.openChars > OPEN_LEAK_MAX_CHARS) {
      this.open = false

      return withAudio ? text : ''
    }

    return ''
  }
}
