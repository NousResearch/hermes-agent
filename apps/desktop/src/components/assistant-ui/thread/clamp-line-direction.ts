import { type RefObject, useLayoutEffect } from 'react'

import { useForcedTextDirection } from '@/store/text-direction'

export type LineDirection = 'ltr' | 'rtl' | undefined

// Inline code and directive chips are isolated, so they never vote on a line's direction.
const NEUTRAL =
  "[data-slot='aui_user-inline-code'], [data-slot='aui_directive-chip'], [data-slot='aui_directive-image']"

/** The text of an inline block's first line that votes on its direction. */
function firstLineText(block: Element): string {
  const walker = block.ownerDocument.createTreeWalker(block, NodeFilter.SHOW_TEXT)
  let text = ''

  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.parentElement?.closest(NEUTRAL)) {
      continue
    }

    const data = (node as Text).data
    const end = data.indexOf('\n')

    if (end >= 0) {
      return text + data.slice(0, end)
    }

    text += data
  }

  return text
}

/** The browser's own first-strong-character rule (`dir=auto`, the rule `unicode-bidi:
 *  plaintext` applies to each line) on `text`, since JS has no Bidi_Class to do it by hand. A
 *  trailing strong letter decides only for text with no strong character of its own, so a
 *  second probe tells that case (`undefined`) from an LTR line. */
function resolveDirection(text: string, doc: Document): LineDirection {
  const probe = doc.createElement('span')

  probe.dir = 'auto'
  probe.textContent = `${text}\u05D0`

  if (!probe.matches(':dir(rtl)')) {
    return 'ltr'
  }

  probe.textContent = `${text}a`

  return probe.matches(':dir(rtl)') ? 'rtl' : undefined
}

/** The base direction of a rendered prompt's first line (`UserMessageText`), resolved the way
 *  the bubble lays it out: a leading fence is always LTR, an explicit Text direction stamps
 *  `dir` on each inline block, and Auto gives each line its first strong character
 *  (`unicode-bidi: plaintext` in styles.css). `undefined` means the line has no strong
 *  character, so it follows the surrounding direction. */
export function firstLineDirection(text: Element | null): LineDirection {
  const first = text?.firstElementChild

  if (!first) {
    return undefined
  }

  if (first.matches("[data-slot='aui_user-fence']")) {
    return 'ltr'
  }

  const forced = first.getAttribute('dir')

  if (forced === 'ltr' || forced === 'rtl') {
    return forced
  }

  return resolveDirection(firstLineText(first), first.ownerDocument)
}

/** Stamps the first line's direction on the clamp (`data-clamp-dir`), so the compact one-line
 *  clamp fades at the end of that line, not of the UI's (styles.css). Written straight to the
 *  element like the clamp's `--human-msg-full`, so a prompt costs no extra render. It restamps
 *  after every render: a layout switch (touch <-> mouse) remounts the clamp under the same ref,
 *  and the walk reads only the first line. */
export function useClampLineDirection(innerRef: RefObject<HTMLElement | null>) {
  // Subscribed so a Text direction change re-renders the prompt and restamps it.
  useForcedTextDirection()

  useLayoutEffect(() => {
    const inner = innerRef.current
    const clamp = inner?.parentElement

    if (!inner || !clamp) {
      return
    }

    const direction = firstLineDirection(inner.querySelector("[data-slot='aui_user-message-text']"))

    if (direction) {
      clamp.dataset.clampDir = direction
    } else {
      delete clamp.dataset.clampDir
    }
  })
}
