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

  /** Has a box on the page. `innerText` of an element that has not can answer
   *  with its raw text content instead of nothing. An element that is only
   *  `boxless` says nothing about what is inside it: ask that instead. */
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

    return held.length > 0 && (secrets.repeats(held, raw(el)) || secrets.repeats(held, el.textContent || ''))
  }

  const withheld = (el: Element | null): boolean => {
    for (let at = el; at; at = secrets.above(at)) {
      if (secrets.isSecretControl(at)) {
        return true
      }
    }

    return false
  }

  /** `node`'s text without that of the elements in `hidden`, taken apart the way
   *  `innerText` puts it together: words, and between them a number for how many
   *  line breaks belong there at least. */
  const apart = (node: Element | ShadowRoot, hidden: Element[]): (number | string)[] => {
    const text: (number | string)[] = []

    node.childNodes.forEach(child => {
      if (child.nodeType === 3 && secrets.inked(child as Text)) {
        const { textTransform, whiteSpace } = styleOf(secrets.above(child)!)
        const words = /^(pre|break-spaces)/.test(whiteSpace) ? child.nodeValue! : child.nodeValue!.replace(/\s+/g, ' ')

        text.push(
          textTransform === 'uppercase'
            ? words.toUpperCase()
            : textTransform === 'lowercase'
              ? words.toLowerCase()
              : words
        )
      } else if (child.nodeName === 'BR') {
        text.push('\n')
      } else if (child.nodeType === 1) {
        const el = child as Element
        const { display } = styleOf(el)
        const inner = read(el, hidden)

        if (display === 'table-cell') {
          text.push(...inner, el.nextElementSibling ? '\t' : '')
        } else if (/^(inline|contents|none|ruby)/.test(display)) {
          text.push(...inner)
        } else {
          const edge = el.localName === 'p' ? 2 : 1

          text.push(edge, ...inner, edge)
        }
      }
    })

    return text
  }

  const joined = (text: (number | string)[]): string => {
    let out = ''
    let breaks = 0

    for (let piece of text) {
      if (typeof piece === 'number') {
        breaks = Math.max(breaks, piece)
      } else if (piece) {
        if (breaks || !out || / $/.test(out)) {
          piece = piece.replace(/^ +/, '')
        }

        if (piece) {
          out = breaks && out ? out.replace(/ +$/, '') + '\n'.repeat(breaks) + piece : out + piece
          breaks = 0
        }
      }
    }

    return out.replace(/ +$/, '')
  }

  /** Only an element around something hidden is taken apart, or one without a
   *  box; the rest is the browser's own answer. */
  const read = (el: Element, hidden: Element[]): (number | string)[] => {
    const open = secrets.boxless(el)

    if (hidden.indexOf(el) !== -1 || !(open || rendered(el))) {
      return []
    }

    return open || hidden.some(node => el.contains(node)) ? apart(el, hidden) : [raw(el)]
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
    const body = root.nodeType === 9 ? (root as Document).body : null

    // A field has no text for `innerText` to give away, so a page whose only
    // secrets are its password boxes reads as any other page does.
    const hidden = Array.from(root.querySelectorAll(maybeSecret)).filter(
      el => (raw(el) + el.textContent).trim() && secret(el)
    )

    const text =
      body && root === doc && !hidden.length && !secret(body)
        ? raw(body)
        : joined(body ? read(body, hidden) : root.nodeType === 11 ? apart(root as ShadowRoot, hidden) : [])

    if (text.trim()) {
      const at = root.nodeType === 9 && root !== doc ? (root as Document).location : null

      // The path only: a query or fragment can carry a sign-in token.
      parts.push((at ? '[Frame: ' + (at.host ? at.origin + at.pathname : 'same page') + ']\n' : '') + text)
    }

    const inner = new Map(tree.inner.map(({ host, tree: below }) => [host, below]))

    tree.inner.forEach(({ host, tree: below }) => {
      if (below.root.nodeType === 11 && (rendered(host) || secrets.boxless(host)) && !withheld(host)) {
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
