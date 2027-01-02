/**
 * Bare-path recognition for the composer. Walking into a folder from the `@`
 * popover (Tab) re-types the token as a bare `@apps/desktop/` so the next
 * `complete.path` lists that folder's children. That's right while typing, but
 * a bare token is not a reference: `REFERENCE_PATTERN` only matches
 * `@kind:value`, so a draft sent with one attaches nothing and renders as
 * plain text instead of a chip.
 *
 * So the bare token is promoted to its typed form on the way out — the same
 * shape `url-refs.ts` uses for bare links.
 */
import type { KeyboardEvent } from 'react'

import { quoteRefValue, REF_RE, refChipElement, replaceBeforeCaret } from './rich-editor'
import { textBeforeCaret, textBeforeSelection } from './text-utils'
import { ascendingContains, codeRangesAfter, linkifyUrls, markdownCodeRanges } from './url-refs'

// A `/` is required, exactly like URL_RE requires an explicit scheme: `@teknium1`
// and `@diff` are a handle and a simple ref, not paths, and guessing wrong turns
// someone's name into a file reference. A separator is the cheap signal that the
// user meant a path. The token also can't start with a `:` kind prefix — that is
// already a typed ref and REF_RE owns it.
const BARE_PATH_RE = /(?<![\w@/])@((?!(?:file|folder|url|image|tool|line|terminal|session|git):)[^\s@:]*\/[^\s@:]*)/g
const TYPED_BARE_PATH_RE = new RegExp(`${BARE_PATH_RE.source}$`)

/** Trailing `/` means a directory — that's how the gateway's completion emits
 *  folders, and what Tab-descending leaves behind. */
export function barePathRef(path: string) {
  const trimmed = path.replace(/\/+$/, '')

  return trimmed ? `@${path.endsWith('/') ? 'folder' : 'file'}:${quoteRefValue(trimmed)}` : null
}

/** Code in a message about to be sent. A directive fences its value in backticks
 *  (`@file:` + a quoted path); blanked first, so they cannot pair with a lone
 *  backtick in the prose and swallow a path between them. */
function sentCodeRanges(text: string, directives: readonly { end: number; start: number }[]) {
  let prose = ''
  let cursor = 0

  for (const { end, start } of directives) {
    const slice = text.slice(start, end)
    const closedBacktick = /^@\w+:`[^`\n]+`$/.test(slice) && text[end] !== '`'
    const closedQuote = /^@\w+:(?:"[^"\n]+"|'[^'\n]+')$/.test(slice)

    if (closedBacktick || closedQuote) {
      prose += text.slice(cursor, start) + ' '.repeat(end - start)
      cursor = end
    }
  }

  return markdownCodeRanges(prose + text.slice(cursor), { unfinished: false })
}

/** Rewrite bare `@path` tokens as typed `@file:`/`@folder:` directives, leaving
 *  anything already inside a directive or a Markdown code span/block alone.
 *  Returns `text` unchanged when there are none. `before` is the draft a paste
 *  lands behind; without it `text` is the whole message, as sent. */
export function pathifyRefs(text: string, before?: string) {
  if (!text.includes('@')) {
    return text
  }

  REF_RE.lastIndex = 0

  const directives = Array.from(text.matchAll(REF_RE)).map(match => {
    const start = match.index ?? 0

    return { end: start + match[0].length, start }
  })

  const code = before === undefined ? sentCodeRanges(text, directives) : codeRangesAfter(before, text)
  const inProtected = ascendingContains([...directives, ...code])

  let out = ''
  let cursor = 0

  for (const match of text.matchAll(BARE_PATH_RE)) {
    const start = match.index ?? 0
    const ref = barePathRef(match[1] || '')

    if (!ref || inProtected(start)) {
      continue
    }

    out += `${text.slice(cursor, start)}${ref}`
    cursor = start + match[0].length
  }

  return out + text.slice(cursor)
}

/** Pasted text with its links and bare paths as references, except inside code:
 *  its own, or code the draft in front of the selection has already opened. */
export function chipPastedRefs(text: string, editor?: HTMLDivElement) {
  const before = (editor && textBeforeSelection(editor)) ?? ''

  return pathifyRefs(linkifyUrls(text, before), before)
}

/** A plain space finishing a typed `@path` commits it as a chip, so a hand-typed
 *  path chips the same way a picked one does. Returns whether it ran, so a
 *  keydown handler can fall through on anything else. `beforeEdit` runs once a
 *  path is found, before the editor changes. */
export function chipTypedPathOnSpace(event: KeyboardEvent<HTMLDivElement>, beforeEdit?: () => void) {
  if (event.key !== ' ' || event.metaKey || event.ctrlKey || event.altKey) {
    return false
  }

  const editor = event.currentTarget

  // Runs on every space, so bail on the cheap native read before paying for the
  // caret range walk (same guard shape as the trigger detector).
  if (!editor.textContent?.includes('@')) {
    return false
  }

  const before = textBeforeCaret(editor)
  const match = before ? TYPED_BARE_PATH_RE.exec(before) : null
  const token = match?.[0]
  const ref = match?.[1] ? barePathRef(match[1]) : null

  if (!before || !token || !ref) {
    return false
  }

  // A path typed inside a code block or span is verbatim payload, not prose.
  if (ascendingContains(markdownCodeRanges(before))(before.length - token.length)) {
    return false
  }

  const directive = ref.match(/^@([^:]+):(.+)$/)

  if (!directive) {
    return false
  }

  const fragment = document.createDocumentFragment()

  fragment.append(refChipElement(directive[1], directive[2]), document.createTextNode(' '))
  beforeEdit?.()

  return replaceBeforeCaret(editor, token.length, fragment)
}
