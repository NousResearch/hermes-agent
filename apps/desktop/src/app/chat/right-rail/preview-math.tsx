import type { Element, ElementContent } from 'hast'
import { type ComponentProps, useRef } from 'react'

import { SEEN_ROOT_SELECTOR, useSeenOnce } from '@/hooks/use-seen-once'
import { isWebKitEngine } from '@/lib/platform'

const PRERENDER_MARGIN = '600px 0px'

/** The TeX an equation was written in, which KaTeX carries in its MathML annotation. */
function texSource(node: ElementContent): string {
  if (node.type !== 'element') {
    return ''
  }

  if (node.tagName === 'annotation') {
    return node.children.map(child => (child.type === 'text' ? child.value : '')).join('')
  }

  for (const child of node.children) {
    const tex = texSource(child)

    if (tex) {
      return tex
    }
  }

  return ''
}

function ViewportEquation({ children, tex, ...rest }: ComponentProps<'span'> & { tex: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const seen = useSeenOnce(ref, true, { rootMargin: PRERENDER_MARGIN, rootSelector: SEEN_ROOT_SELECTOR })

  if (!seen) {
    return <span ref={ref}>{tex}</span>
  }

  return <span {...rest}>{children}</span>
}

/**
 * A rendered equation is over a hundred elements, so a note full of math kept tens of thousands of
 * them in the page, and every key typed in the chat beside it paid for them. One the reader has not
 * come near stays as its TeX source, which find, copy and screen readers already met in the annotation.
 *
 * An equation above the reader changes height when it renders. Only Chromium moves scrollTop to
 * make up for that (see `isWebKitEngine`), so WebKit renders them all at once.
 */
export function MarkdownSpan({ node, ...rest }: ComponentProps<'span'> & { node?: Element }) {
  const equation = /(?:^|\s)katex(?:\s|$)/.test(rest.className ?? '') && !isWebKitEngine()
  const tex = equation && node ? texSource(node) : ''

  return tex ? <ViewportEquation {...rest} tex={tex} /> : <span {...rest} />
}
