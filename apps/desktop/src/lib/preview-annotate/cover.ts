/**
 * COVER — what a comment must not show of a page, and where that is drawn.
 *
 * A comment is sent as text and as a picture. `hiddenIn` is the one answer to
 * what both leave out: the text redacts it, and `covers` gives the boxes the
 * overlay blacks out while the picture is taken.
 *
 * SELF-CONTAINMENT: stringified into the guest page like the kits it is given.
 * See `preview-secret.ts`.
 */

import type { VisibilityKit } from '../preview-act/visibility'
import type { SecretKit, SecretTies } from '../preview-secret'

import type { AnnotatePageRect } from './in-page'

export interface CoverKit {
  /** The boxes, in the top document's viewport, that hide everything on show
   *  that must not be read. Throws when it cannot tell where that is. */
  covers(): AnnotatePageRect[]
  /** Those of `els`, parents before children, whose contents must not be read:
   *  secret controls and what is marked, and the smallest parts that repeat
   *  what a protected field they are tied to holds. */
  hiddenIn(els: Element[], tied: SecretTies): Set<Element>
  /** Turned, slanted or mirrored: points in it cannot be found by its box. */
  turned(frame: Element): boolean
  /** The part of `rect`, a box in `from` or its own, that the boxes and frames
   *  around it let through, or null when it is scrolled out of them. */
  within(from: Element | null, position: string, rect: AnnotatePageRect): AnnotatePageRect | null
}

export function coverKit(doc: Document, win: null | Window, secrets: SecretKit, visibility: VisibilityKit): CoverKit {
  const isFrame = (el: Element): boolean => /^i?frame$/.test(el.localName)

  const styleOf = (el: Element) => (el.ownerDocument.defaultView || win!).getComputedStyle(el)

  /** Turned, slanted or mirrored: points in it cannot be found by its box. */
  const turned = (frame: Element): boolean => {
    for (let up: Element | null = frame; up && up.ownerDocument === frame.ownerDocument; up = secrets.above(up)) {
      const { offsetPath, rotate, scale, transform } = styleOf(up)
      const [a, b, c, d] = (/^matrix\((.+)\)$/.exec(transform || '') || ['', '1,0,0,1'])[1].split(',').map(Number)

      if (
        /^matrix3d/.test(transform) ||
        b ||
        c ||
        a < 0 ||
        d < 0 ||
        (rotate && rotate !== 'none') ||
        (offsetPath && offsetPath !== 'none') ||
        /-/.test(scale || '')
      ) {
        return true
      }
    }

    return false
  }

  /** Is `el` in a turned frame, at any depth? Nothing says where it is then. */
  const adrift = (el: Element): boolean => {
    for (let at = el; at.ownerDocument !== doc;) {
      const frame: Element | null | undefined = at.ownerDocument.defaultView?.frameElement

      if (!frame || turned(frame)) {
        return true
      }

      at = frame
    }

    return false
  }

  const within = (from: Element | null, position: string, rect: AnnotatePageRect): AnnotatePageRect | null => {
    let { x, y } = rect
    let right = x + rect.width
    let bottom = y + rect.height
    let page: Document | null = null
    let unplaced = false

    for (let up = from; up; up = secrets.above(up)) {
      const style = styleOf(up)

      if (page !== up.ownerDocument) {
        page = up.ownerDocument
        unplaced = adrift(up)
      }

      if (!isFrame(up)) {
        const root = up === up.ownerDocument.body || up === up.ownerDocument.documentElement

        // Neither clips what is fixed, nor what is placed against something further out.
        if (root || position === 'fixed' || (position === 'absolute' && style.position === 'static')) {
          continue
        }
      }

      position = style.position

      // Trimming by a box that is drawn elsewhere would bare what it hides.
      if (unplaced) {
        continue
      }

      if (
        !isFrame(up) &&
        (!style.overflow ||
          style.overflow.indexOf('visible') !== -1 ||
          /^(contents|inline)$/.test(style.display) ||
          parseFloat(style.getPropertyValue('overflow-clip-margin')) > 0)
      ) {
        continue
      }

      const edge = visibility.place(up)
      x = Math.max(x, edge.left)
      y = Math.max(y, edge.top)
      right = Math.min(right, edge.left + edge.width)
      bottom = Math.min(bottom, edge.top + edge.height)

      if (x >= right || y >= bottom) {
        return null
      }
    }

    return { height: bottom - y, width: right - x, x, y }
  }

  const hiddenIn = (els: Element[], tied: SecretTies): Set<Element> => {
    const hidden = new Set<Element>()

    els.forEach(el => secrets.isSecretControl(el) && hidden.add(el))

    const written = (node: Node, kids: (of: Node) => ArrayLike<Node>): string => {
      if (node.nodeType !== 1 || hidden.has(node as Element)) {
        return node.nodeType === 3 ? node.nodeValue || '' : ''
      }

      const { placeholder, value } = node as HTMLInputElement
      let text = /^(input|select|textarea)$/.test((node as Element).localName) ? `${value} ${placeholder || ''}` : ''
      const nodes = kids(node)

      for (let i = 0; i < nodes.length; i++) {
        text += written(nodes[i], kids)
      }

      return text
    }

    // Innermost first, so that only the smallest part is hidden. A copy can be
    // split across text nodes, hence the whole text of each: as it is in the
    // markup, and as it is drawn, components included.
    for (let i = els.length - 1; i >= 0; i--) {
      const held = tied(els[i])

      if (
        held.length &&
        (secrets.repeats(
          held,
          written(els[i], node => node.childNodes)
        ) ||
          secrets.repeats(held, written(els[i], secrets.inside)))
      ) {
        hidden.add(els[i])
      }
    }

    return hidden
  }

  /** Text that a style sheet writes around `el`, and draws outside its box:
   *  nothing says where that is. An icon and its small margin stay inside. */
  const strays = (el: Element, host: CSSStyleDeclaration, pseudo: string): boolean => {
    const style = (el.ownerDocument.defaultView || win!).getComputedStyle(el, pseudo)
    const { content, display, position, visibility } = style
    const px = (name: string): number => parseFloat(style.getPropertyValue(name)) || 0
    const set = (name: string): boolean => !/^(none|auto|)$/.test(style.getPropertyValue(name))

    if (!content || /^(none|normal|"\s*")$/.test(content) || display === 'none' || visibility === 'hidden') {
      return false
    }

    return (
      /^(absolute|fixed|sticky)$/.test(position) ||
      host.display === 'contents' ||
      (visibility === 'visible' && host.visibility !== 'visible') ||
      ['transform', 'translate', 'rotate', 'scale', 'offset-path'].some(set) ||
      (position === 'relative' && ['top', 'right', 'bottom', 'left'].some(side => Math.abs(px(side)) > 2)) ||
      ['top', 'right', 'bottom', 'left'].some(side => px(`margin-${side}`) < -2 || px(`margin-${side}`) > 16) ||
      Math.abs(px('vertical-align')) > 4 ||
      (host.display === 'inline' &&
        (set('float') || px('font-size') > 1.5 * (parseFloat(host.fontSize) || Infinity))) ||
      // It has run out of a box that does not grow.
      el.scrollWidth > el.clientWidth + 1 ||
      el.scrollHeight > el.clientHeight + 1
    )
  }

  /** What `node` is drawn with, the page in a frame of this site included. */
  const drawnIn = (node: Node): ArrayLike<Node> => {
    const page = isFrame(node as Element) ? (node as HTMLIFrameElement).contentDocument : null

    return page && page.documentElement ? [page.documentElement] : secrets.inside(node)
  }

  /** Every element a protected field is tied to, with all that is in it. */
  const gatherTied = (el: Element, tied: SecretTies, into: Element[], all: boolean) => {
    const whole = all || tied(el).length > 0

    if (!whole && !tied(el, true).length) {
      return
    }

    if (whole) {
      into.push(el)
    }

    const nodes = drawnIn(el)

    for (let i = 0; i < nodes.length; i++) {
      if (nodes[i].nodeType === 1) {
        gatherTied(nodes[i] as Element, tied, into, whole)
      }
    }
  }

  /** From the viewport of `el`'s document to the top one. */
  const toTop = (el: Element, rect: DOMRect): AnnotatePageRect => {
    let { bottom, left, right, top } = rect

    for (let at = el; ;) {
      const from = visibility.outward(at, left, top)
      const to = visibility.outward(at, right, bottom)

      if (!from || !to) {
        return { height: bottom - top, width: right - left, x: left, y: top }
      }

      at = from.frame
      const edge = turned(at) ? at.getBoundingClientRect() : null
      left = edge ? edge.left : from.x
      top = edge ? edge.top : from.y
      right = edge ? edge.right : to.x
      bottom = edge ? edge.bottom : to.y
    }
  }

  const covers = (): AnnotatePageRect[] => {
    const boxes: AnnotatePageRect[] = []

    if (!win) {
      return boxes
    }

    const tree = secrets.plant(doc)
    const secret = new Set<Element>()
    const take = (el: Element) => secrets.isSecretControl(el) && secret.add(el)

    // One simple selector at a time, which the browser answers fastest.
    for (const kind of ['input', 'textarea', 'select', 'output', '[data-secret]', '[autocomplete]']) {
      secrets.search(tree, kind).forEach(take)
    }

    // A wrapper that calls itself a password box makes one of all in it that
    // has a value: a button or a component of the page's own just as well.
    const takeAll = (from: Node) => {
      const nodes = drawnIn(from)

      for (let i = 0; i < nodes.length; i++) {
        if (nodes[i].nodeType === 1) {
          take(nodes[i] as Element)
          takeAll(nodes[i])
        }
      }
    }

    secrets.search(tree, '[type="password" i]').forEach(el => el.localName === 'input' || takeAll(el))

    if (!secret.size) {
      return boxes
    }

    const els = Array.from(secret)

    const tied = secrets.ties(doc)
    gatherTied(doc.documentElement, tied, els, false)

    // An unreadable amount of it is a reason to send no picture at all.
    let budget = 5000

    const add = (el: Element, from: Element | null, position: string, rects: DOMRectList, spread: number) => {
      for (let i = 0; i < rects.length; i++) {
        const seen = rects[i].width && rects[i].height ? within(from, position, toTop(el, rects[i])) : null

        if (!seen) {
          continue
        }

        // Whole pixels, and a little more than the box: letters lean out of it.
        const x = Math.max(0, Math.floor(seen.x - spread))
        const y = Math.max(0, Math.floor(seen.y - spread))
        const width = Math.min(win.innerWidth, Math.ceil(seen.x + seen.width + spread)) - x
        const height = Math.min(win.innerHeight, Math.ceil(seen.y + seen.height + spread)) - y

        const known = boxes.some(
          box => box.x <= x && box.y <= y && box.x + box.width >= x + width && box.y + box.height >= y + height
        )

        if (width > 0 && height > 0 && !known) {
          boxes.push({ height, width, x, y })
        }
      }
    }

    // Text and children can be drawn outside the box of what holds them.
    const cover = (node: Node) => {
      if (--budget < 0) {
        throw new Error('too much to cover')
      }

      const el = node.nodeType === 1 ? (node as Element) : node.nodeType === 3 ? secrets.above(node) : null

      if (!el) {
        return
      }

      const style = styleOf(el)
      const lengths = `${style.textShadow} ${style.filter}`.match(/-?[\d.]+px/g) || []
      const spread = lengths.reduce((sum, length) => sum + Math.abs(parseFloat(length)), 2)

      if (node !== el) {
        const range = node.ownerDocument!.createRange()
        range.selectNodeContents(node)

        if (style.visibility === 'visible' && range.getClientRects) {
          add(el, el, 'static', range.getClientRects(), spread)
        }

        return
      }

      if (style.visibility === 'visible') {
        add(el, secrets.above(el), style.position, Element.prototype.getClientRects.call(el), spread)
      }

      if (style.display !== 'none' && ['::before', '::after'].some(pseudo => strays(el, style, pseudo))) {
        throw new Error('cannot tell where to cover')
      }

      const nodes = drawnIn(el)

      for (let i = 0; i < nodes.length; i++) {
        cover(nodes[i])
      }
    }

    const hidden = hiddenIn(els, tied)

    els.forEach(el => {
      const dots = el.localName === 'input' && (el.getAttribute('type') || '').toLowerCase() === 'password'

      // A copy in an attribute is no text, but a style sheet can print it.
      const printed =
        !hidden.has(el) && el.getAttributeNames().some(name => secrets.repeats(tied(el), el.getAttribute(name) || ''))

      if (printed || (hidden.has(el) && !dots)) {
        cover(el)
      }
    })

    return boxes
  }

  return { covers, hiddenIn, turned, within }
}
