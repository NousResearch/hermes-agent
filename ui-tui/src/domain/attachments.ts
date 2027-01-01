import type { ComposerToken } from '../app/interfaces.js'
import { t } from '../i18n/runtime.js'
import type { ImageAttachment } from '../lib/imageAttachments.js'
import { PASTE_SNIPPET_RE } from '../protocol/paste.js'

/**
 * Composer tokens are the ONE way deferred content shows up in the input line:
 * a collapsed paste and an attached image both render as `[[ … ]]` sitting in
 * the text the user is editing. They are ordinary characters — arrow keys,
 * backspace, and selection work on them for free — and they carry their real
 * payload out-of-band until submit.
 *
 * Two consequences the rest of the composer relies on:
 *   - Deleting the token is how you drop the thing. Nothing else to click.
 *   - Position in the text is meaningful: the model sees the payload where the
 *     token sat, not stapled to the front of the turn.
 */
export const imageToken = (index: number) => t('libText.attachments.imageToken', index)

export const imageAttachments = (value: string, tokens: ComposerToken[]): ImageAttachment[] =>
  tokens.flatMap(token =>
    (token.kind === 'image' || token.kind === 'media') && token.mime && value.includes(token.label)
      ? [{ path: token.path, mime: token.mime }]
      : []
  )

/** The chip for an audio file or video the gateway queued: `[[ Audio: beeps.wav ]]`. */
export const mediaToken = (media: 'audio' | 'video', name: string) =>
  t(media === 'audio' ? 'libText.attachments.audioToken' : 'libText.attachments.videoToken', name)

/** Highest image token index handed out so far, so a new one never collides. */
export const nextImageIndex = (tokens: ComposerToken[]) =>
  tokens.reduce((max, t) => (t.kind === 'image' ? Math.max(max, t.index) : max), 0) + 1

/** Tokens whose label is no longer anywhere in the composer text. */
export const droppedTokens = (tokens: ComposerToken[], value: string) => {
  const live = new Set(value.match(PASTE_SNIPPET_RE) ?? [])

  return tokens.filter(t => !live.has(t.label))
}

/**
 * Resolve every token in `value` to what the agent should actually receive.
 *
 * Repeated identical labels expand in submission order (left to right), which
 * is why this walks matches instead of doing a global replace per token.
 *
 * An image token expands to nothing: its staged path and MIME travel in the
 * identified prompt's attachments payload, independently of display text.
 * The token's job was to show the user where it landed, so it also eats one
 * adjacent space to avoid leaving a gap in the middle of a sentence.
 */
export const expandTokens = (tokens: ComposerToken[]) => {
  const byLabel = new Map<string, ComposerToken[]>()

  for (const token of tokens) {
    const hit = byLabel.get(token.label)
    hit ? hit.push(token) : byLabel.set(token.label, [token])
  }

  return (value: string) =>
    value
      .replace(new RegExp(`[ \\t]?(?:${PASTE_SNIPPET_RE.source})`, 'g'), match => {
        const token = byLabel.get(match.trimStart())?.shift()

        if (!token) {
          return match
        }

        return token.kind === 'paste' ? match.slice(0, match.length - token.label.length) + token.text : ''
      })
      .trim()
}
