/**
 * PAGE TEXT — the words a person can read on the page, in the parts a plain
 * `innerText` of the body leaves out: open shadow roots and embedded frames.
 *
 * Another site's frame cannot be entered from here. It is handed back as the
 * way to reach it, for the main process to read (see `preview-page-text.ts`).
 *
 * SELF-CONTAINMENT: see `naming.ts`. Injected as source, helpers by argument.
 */

import { type PageTree, secretKit } from '../preview-secret'
import type { SecretKit } from '../preview-secret'

/** One hop to a child frame: its index among the `of` frames of its parent. */
export interface FrameStep {
  at: number
  of: number
}

/** Text, or a frame of another site and the hops from this document to it. */
export type PageTextPart = string | { site: string; steps: FrameStep[] }

function pageTextInPage(doc: Document, secrets: SecretKit): PageTextPart[] {
  const parts: PageTextPart[] = []
  const tied = secrets.ties(doc)
  const maybeSecret = '[data-secret], [autocomplete], [id], [name], label, output, legend'

  const styleOf = (el: Element) => el.ownerDocument.defaultView!.getComputedStyle(el)

  /** Rendered at all. `innerText` of an element that is not answers with its
   *  raw text content instead of nothing. */
  const rendered = (el: Element): boolean => {
    const seen = (el as Element & { checkVisibility?: () => boolean }).checkVisibility

    return typeof seen === 'function' ? seen.call(el) : styleOf(el).display !== 'none'
  }

  const raw = (el: Element): string => (el as HTMLElement).innerText ?? el.textContent ?? ''

  /** Holds a secret as text, or repeats what a password field it is tied to holds. */
  const secret = (el: Element): boolean => {
    if (secrets.isSecretControl(el)) {
      return true
    }

    const held = tied(el)

    return held.length > 0 && secrets.repeats(held, raw(el))
  }

  const withheld = (el: Element | null): boolean => {
    for (let at = el; at; at = secrets.above(at)) {
      if (secrets.isSecretControl(at)) {
        return true
      }
    }

    return false
  }

  /** `el`'s text without that of the elements in `hidden`. Only an element
   *  around one of them is taken apart; the rest is the browser's own answer. */
  const read = (el: Element, hidden: Element[]): string => {
    if (hidden.indexOf(el) !== -1 || !rendered(el)) {
      return ''
    }

    if (!hidden.some(node => el.contains(node))) {
      return raw(el)
    }

    let text = ''

    el.childNodes.forEach(node => {
      if (node.nodeType === 3 && styleOf(el).visibility !== 'hidden') {
        text += (node.nodeValue || '').replace(/\s+/g, ' ')
      } else if (node.nodeName === 'BR') {
        text += '\n'
      } else if (node.nodeType === 1) {
        const edge = styleOf(node as Element).display.indexOf('inline') === 0 ? '' : '\n'

        text += edge + read(node as Element, hidden) + edge
      }
    })

    return text.replace(/\s*\n\s*\n\s*/g, '\n\n')
  }

  /** The hop to a frame, or null when the browser does not number it: a frame
   *  inside a shadow root is missing from its window's list. */
  const hop = (frame: HTMLIFrameElement): FrameStep | null => {
    const view = frame.ownerDocument.defaultView

    for (let at = 0; view && at < view.length; at++) {
      if (view[at] === frame.contentWindow) {
        return { at, of: view.length }
      }
    }

    return null
  }

  /** On show, and big enough to read: the rest is trackers mostly. */
  const onShow = (frame: Element): boolean => {
    const box = frame.getBoundingClientRect()

    return (
      box.width >= 3 &&
      box.height >= 3 &&
      rendered(frame) &&
      styleOf(frame).visibility !== 'hidden' &&
      !withheld(frame)
    )
  }

  /** `steps` leads to `tree`'s document, or is null when no list of hops does. */
  const walk = (tree: PageTree, steps: FrameStep[] | null) => {
    const { root } = tree
    const hidden = Array.from(root.querySelectorAll(maybeSecret)).filter(secret)
    const tops = root.nodeType === 9 ? [(root as Document).body] : Array.from(root.children)

    const text = tops
      .map(el => (el ? read(el, hidden) : ''))
      .filter(part => part.trim())
      .join('\n')

    if (text) {
      const at = root.nodeType === 9 && root !== doc ? (root as Document).location : null

      // The path only: a query or fragment can carry a sign-in token.
      parts.push((at ? '[Frame: ' + (at.host ? at.origin + at.pathname : 'same page') + ']\n' : '') + text)
    }

    const inner = new Map(tree.inner.map(({ host, tree: below }) => [host, below]))

    tree.inner.forEach(({ host, tree: below }) => {
      if (below.root.nodeType === 11 && rendered(host) && !withheld(host)) {
        walk(below, steps)
      }
    })

    root.querySelectorAll('iframe, frame').forEach(host => {
      if (!onShow(host)) {
        return
      }

      const below = inner.get(host)
      const step = steps && hop(host as HTMLIFrameElement)
      const way = steps && step ? steps.concat(step) : null

      if (below) {
        walk(below, way)
      } else {
        parts.push({ site: secrets.siteOf(host), steps: way || [] })
      }
    })
  }

  walk(secrets.plant(doc), [])

  return parts
}

export function readPageText(doc: Document): PageTextPart[] {
  return pageTextInPage(doc, secretKit())
}

/** The reader as one injectable expression, answering with `PageTextPart[]`. */
export function pageTextSource(): string {
  return `(${pageTextInPage.toString()})(document, (${secretKit.toString()})())`
}
