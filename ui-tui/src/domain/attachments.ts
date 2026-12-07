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

/** The file name of a staged image, for messages that must stay one line. */
export const imageName = (path: string) => path.split(/[\\/]/).pop() || path

/**
 * True when the attached file lives on the gateway, so dropping the chip must ask the gateway to
 * forget it. A legacy gateway stages every attach (`image.attach`). A canonical one stages into the
 * client cache — except on a remote connection, where `stageImagePath` uploads the bytes with
 * `image.attach_bytes` and the gateway holds them. Gateway class alone is the wrong question.
 */
export const isServerStaged = (gw?: { isCanonical?: boolean }): boolean =>
  !gw?.isCanonical || Boolean(process.env.HERMES_TUI_GATEWAY_URL?.trim())

export const imageAttachments = (value: string, tokens: ComposerToken[]): ImageAttachment[] =>
  tokens.flatMap(token => token.kind === 'image' && token.mime && value.includes(token.label)
    ? [{ path: token.path, mime: token.mime }] : [])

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

/**
 * Remove each image token's label from `value`, taking one adjacent space with it so no gap is
 * left behind. A chip is ordinary text, so a command typed after one does not begin the line;
 * stripping the labels is how `/images` after an attachment is still recognised as a command.
 *
 * Exactly ONE occurrence per token is removed — the chip's own. Removing every textual match would
 * delete text the user pasted that merely looks like a chip, and could leave the line starting with
 * `/` where it did not before (`hasImageLabel` is the guard that keeps that from becoming a command).
 */
export const stripImageLabels = (value: string, tokens: readonly ComposerToken[]): string => {
  let out = value

  for (const token of tokens) {
    if (token.kind !== 'image' || !token.label) {
      continue
    }

    const at = out.indexOf(token.label)

    if (at < 0) {
      continue
    }

    const before = at > 0 && (out[at - 1] === ' ' || out[at - 1] === '\t')
    const end = at + token.label.length
    const after = !before && (out[end] === ' ' || out[end] === '\t')
    const start = before ? at - 1 : at

    out = out.slice(0, start) + out.slice(after ? end + 1 : end)
  }

  return out.trim()
}

/**
 * True when `value` still carries an image chip label after stripping — meaning the draft held a
 * literal copy of one. Such text must never be promoted to a command: a pasted line beginning with
 * `[[ Image 1 ]] /something` would otherwise execute instead of being sent as a message.
 */
export const hasImageLabel = (value: string, tokens: readonly ComposerToken[]): boolean =>
  tokens.some(token => token.kind === 'image' && !!token.label && value.includes(token.label))
