import { isValidElement, type ReactNode } from 'react'

/**
 * Marks a component whose rendered text must never vote on the direction of a
 * surrounding block. Reference chips and code are isolated runs: a leading
 * Latin `@file:` chip before Hebrew prose, or a fenced block of shell inside a
 * Hebrew list item, must not flip the box the prose lives in.
 *
 * `Symbol.for` keeps the marker reachable across bundles and survives
 * minification (unlike a function-name check).
 */
export const BIDI_ISOLATE = Symbol.for('hermes.desktop.bidi-isolate')

export type FirstStrongDirection = 'ltr' | 'rtl'

// Unicode bidi class L is every letter; digits, punctuation and emoji are
// neutral here, matching HTML's dir=auto "first strong character" rule.
const STRONG_LETTER_RE = /\p{L}/u

// R, AL and the RTL scripts bidi classifies with them: Hebrew, Arabic, Syriac,
// Thaana, NKo, Samaritan, Mandaic and their presentation/extension blocks,
// Imperial Aramaic through Elymaic, Mende Kikakui and Adlam. Anything else
// that is a letter reads as L.
const RTL_LETTER_RE =
  /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF\u{10840}-\u{10FFF}\u{1E800}-\u{1EFFF}]/u

const CODE_TAG: Record<string, true> = { code: true, kbd: true, pre: true, samp: true }
const CHIP_SLOT: Record<string, true> = { 'aui_directive-chip': true, 'aui_slash-chip': true }

/** First strong character of a plain string, ignoring numbers/punctuation. */
export function firstStrongDirectionOfText(text: string): FirstStrongDirection | undefined {
  for (const char of text) {
    if (!STRONG_LETTER_RE.test(char)) {
      continue
    }

    return RTL_LETTER_RE.test(char) ? 'rtl' : 'ltr'
  }

  return undefined
}

/** Mark a component (or any object) as a bidi-isolated run for `firstStrongDirection`. */
export function markBidiIsolated<T extends object>(value: T): T {
  ;(value as unknown as Record<symbol, unknown>)[BIDI_ISOLATE] = true

  return value
}

function isIsolatedElement(type: unknown, props: Record<string, unknown>): boolean {
  if (typeof type === 'string') {
    if (CODE_TAG[type]) {
      return true
    }
  } else if (type && (typeof type === 'function' || typeof type === 'object')) {
    if ((type as unknown as Record<symbol, unknown>)[BIDI_ISOLATE]) {
      return true
    }
  }

  // Streamdown renders markdown nodes through an anonymous wrapper component
  // (and any custom component may wrap a tag), so the original HAST node is the
  // reliable thing to inspect for code.
  const node = props.node as { tagName?: unknown } | null | undefined

  if (node && typeof node === 'object' && typeof node.tagName === 'string' && CODE_TAG[node.tagName]) {
    return true
  }

  if (props['data-directive-chip'] !== undefined || props['data-slot'] === 'code-card') {
    return true
  }

  if (typeof props['data-slot'] === 'string' && CHIP_SLOT[props['data-slot']]) {
    return true
  }

  // A session reference renders as a chip regardless of the markdown label the
  // agent wrote; that label must not outvote the prose around it.
  return typeof props.href === 'string' && props.href.startsWith('#session/')
}

/** A line break, or a picture or media file, which stands on a line of its own. */
function startsLine(type: unknown, props: Record<string, unknown>): boolean {
  const tag = typeof type === 'string' ? type : (props.node as { tagName?: unknown } | undefined)?.tagName

  return tag === 'br' || tag === 'img' || (typeof props.href === 'string' && props.href.startsWith('#media:'))
}

/**
 * Direction of a prose block's *own* text: the first strong character of its
 * React subtree, skipping code and reference chips (isolated runs).
 *
 * This is computed in code rather than delegated to HTML's `dir="auto"` so a
 * nested block that already carries a concrete `dir` (a Hebrew `ol` inside an
 * English `ul`, a table inside a quote) still contributes its text to the
 * outer box — HTML's algorithm would skip it. `undefined` means the subtree has
 * no strong character (numbers, punctuation, chips alone), so the block should
 * inherit its container's direction.
 */
export function firstStrongDirection(node: ReactNode): FirstStrongDirection | undefined {
  return visitProse(node, firstStrongDirectionOfText)
}

/** Hand each string of a React subtree's prose to `visit`, in order, until it answers. Code and
 *  reference chips are skipped (isolated runs); what starts a new line on screen reads as one. */
export function visitProse<T>(node: ReactNode, visit: (text: string) => T | undefined): T | undefined {
  if (node === null || node === undefined || typeof node === 'boolean') {
    return undefined
  }

  if (typeof node === 'string') {
    return visit(node)
  }

  if (typeof node === 'number' || typeof node === 'bigint') {
    return undefined
  }

  if (Array.isArray(node)) {
    for (const child of node) {
      const answer = visitProse(child, visit)

      if (answer !== undefined) {
        return answer
      }
    }

    return undefined
  }

  if (!isValidElement(node)) {
    return undefined
  }

  const props = node.props as Record<string, unknown>

  if (isIsolatedElement(node.type, props)) {
    return undefined
  }

  if (!startsLine(node.type, props)) {
    return visitProse(props.children as ReactNode, visit)
  }

  visit('\n')
  const answer = visitProse(props.children as ReactNode, visit)
  visit('\n')

  return answer
}
