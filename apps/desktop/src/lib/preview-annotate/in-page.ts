/**
 * Guest-page comment overlay. Injected as source into the preview webview —
 * no imports, no module constants, every value the body needs lives inside
 * `annotateInPageCore` or arrives as its argument: the secret-control rule is
 * `secretKit`, and where an element is on the page is `visibilityKit`, both
 * shared with the act engine and injected next to it. Same contract as
 * `watchInPage`.
 *
 * pointer-events on the host capture clicks while mode is on; hit-testing
 * briefly disables them so elementFromPoint sees the real page. Teardown
 * removes the host entirely so nothing can stick over the page.
 */

import { spotsKit } from '../preview-act/spots'
import { visibilityKit } from '../preview-act/visibility'
import type { VisibilityKit } from '../preview-act/visibility'
import { secretKit } from '../preview-secret'
import type { PageTree, SecretKit } from '../preview-secret'

import { coverKit } from './cover'
import type { CoverKit } from './cover'

export const ANNOTATE_HOST_TAG = 'hermes-annotate'

export interface AnnotatePageRect {
  height: number
  width: number
  x: number
  y: number
}

export interface AnnotatePageIdentity {
  css: Record<string, string>
  html: string
  /** The frame or component the element is in, outermost first. */
  inside?: string
  selector: string
  tag: string
  text: string
}

export type AnnotatePageEvent =
  | { identity: AnnotatePageIdentity; rect: AnnotatePageRect; type: 'pick-element' }
  /** `anchor`: what the area is on, for when the page draws that anew. */
  | { anchor?: AnnotateAnchor; page: AnnotatePageRect; rect: AnnotatePageRect; type: 'pick-area' }
  | { page: AnnotatePageRect; rect: AnnotatePageRect; type: 'reposition' }
  /** The user pressed the mark of a saved comment. */
  | { number: number; rect: AnnotatePageRect; type: 'open-pin' }
  /** `failed`: the page answered with something that is no event at all. */
  | { failed?: boolean; type: 'end' }
  /** The page would not say where the picked element is. */
  | { type: 'lost' }

export interface AnnotatePinChrome {
  kind: 'area' | 'element'
  number: number
  /** `rect` from the start of the page, however far it was scrolled then. */
  page?: AnnotatePageRect
  rect: AnnotatePageRect
  /** The frames and components `selector` is in, as the pick named them. */
  inside?: string
  selector?: string
  /** What the element said, to tell it from one that took over its place. */
  text?: string
  /** Where in that element a dragged area starts. */
  off?: { x: number; y: number }
}

/** How to find an element again. */
type Trail = Pick<AnnotatePinChrome, 'inside' | 'selector' | 'text'>

/** The same for a dragged area. */
export type AnnotateAnchor = Pick<AnnotatePinChrome, 'off'> & Trail

/** What a mark on the page follows. */
interface Track {
  el: Element | null
  /** Where in `el` a dragged area starts. Absent: the mark is `el`'s own box. */
  off?: { x: number; y: number }
  page: AnnotatePageRect
}

/** What stays with the page while its mark is not drawn. The page's scripts can
 *  read it, so it holds no words: those come from the host with every drawing. */
interface KeptPin extends Track {
  /** It was scrolled out of sight when last seen. */
  cut?: boolean
  /** When its element was last looked for in vain. */
  looked?: number
  number: number
  /** The last pass that found its element in the page (`Births.pass`). */
  seen?: number
  /** As the host named it, to know the same pin again in a later session. */
  rect: AnnotatePageRect
}

interface LivePin extends KeptPin {
  trail: Trail
  wrap: HTMLElement
}

/** Which nodes came into the page during which pass over the marks. */
interface Births {
  at: WeakMap<Node, number>
  note: (records: MutationRecord[]) => void
  pass: number
  watch: MutationObserver
}

export interface AnnotateInPage {
  /** Dress the page for a picture. True once it is, and only then may one be
   *  taken: everything that must not be read is covered, and stayed put. */
  beginCapture: () => Promise<boolean>
  /** Undress it. True when all of it was still covered to the last. */
  endCapture: () => boolean
  getMarkerNumbers: () => number[]
  getOutlineColor: () => string
  hideDraft: () => void
  install: () => void
  isInstalled: () => boolean
  relocate: () => void
  showDraft: (rect: AnnotatePageRect, number: number) => void
  /** `keepDraft`: a comment is still being written, and is none of `pins`.
   *  `others`: more were left on other pages, so keep track of those not named. */
  showPins: (pins: AnnotatePinChrome[], keepDraft?: boolean, others?: boolean) => void
  teardown: () => void
  wait: () => Promise<AnnotatePageEvent>
}

/** In-process entry point (tests, the host). Not stringified, free to import. */
export function annotateInPage(doc: Document): AnnotateInPage {
  const secrets = secretKit()

  const visibility = visibilityKit(doc, doc.defaultView, secrets, spotsKit)

  return annotateInPageCore(doc, secrets, visibility, coverKit(doc, doc.defaultView, secrets, visibility))
}

function annotateInPageCore(
  doc: Document,
  secrets: SecretKit,
  visibility: VisibilityKit,
  cover: CoverKit
): AnnotateInPage {
  const win = doc.defaultView
  // The browser's own Promise. A page can replace the global one (zone.js, in
  // every Angular app, does), and Electron awaits only real ones: anything else
  // reaches the host as its unresolved innards instead of the pick.
  const Later = (async () => undefined)().constructor as PromiseConstructor
  // Literals, not imports: this function is stringified into the guest page.
  const blue = '#2F80ED'
  const fill = 'rgba(47, 128, 237, 0.14)'
  const markerSize = 22
  const stroke = '2px'

  const cssKeys = [
    'color',
    'background-color',
    'font-size',
    'font-family',
    'font-weight',
    'line-height',
    'letter-spacing',
    'text-align',
    'display',
    'position',
    'width',
    'height',
    'max-width',
    'padding',
    'margin',
    'border',
    'border-radius',
    'box-shadow',
    'opacity',
    'overflow',
    'z-index',
    'transform',
    'flex-direction',
    'gap',
    'grid-template-columns',
    'justify-content',
    'align-items'
  ]

  const htmlBudget = 600

  let host: HTMLElement | null = null
  let shadow: ShadowRoot | null = null
  let hoverBox: HTMLElement | null = null
  let draftBox: HTMLElement | null = null
  let marquee: HTMLElement | null = null
  let pinsLayer: HTMLElement | null = null
  let coverLayer: HTMLElement | null = null
  /** Where the covers of the picture being taken are. */
  let covered: null | string = null
  let waiting: ((event: AnnotatePageEvent) => void) | null = null
  const queued: AnnotatePageEvent[] = []
  let drag: { x: number; y: number } | null = null
  let areaForced = false
  let liveDraft: Track | null = null
  // Marks outlive the session that made them, so that starting again finds the
  // very elements and not whatever their selectors match by then.
  const shelf = win as unknown as { __hermesAnnotateBirths?: Births; __hermesAnnotatePins?: KeptPin[] } | null
  let livePins: LivePin[] = []
  let parked: KeptPin[] = (shelf && shelf.__hermesAnnotatePins) || []
  let raf = 0
  let lastDraftKey = ''

  const style = (el: HTMLElement, props: Record<string, string>) => {
    for (const name of Object.keys(props)) {
      el.style.setProperty(name, props[name])
    }
  }

  const emit = (event: AnnotatePageEvent) => {
    if (waiting) {
      const resolve = waiting
      waiting = null
      resolve(event)

      return
    }

    queued.push(event)
  }

  const box = (el: Element): AnnotatePageRect => {
    const at = visibility.place(el)

    return { height: at.height, width: at.width, x: at.left, y: at.top }
  }

  const pageOffset = () => {
    const scrolling = doc.scrollingElement || doc.documentElement

    return {
      x: win?.scrollX ?? scrolling.scrollLeft ?? 0,
      y: win?.scrollY ?? scrolling.scrollTop ?? 0
    }
  }

  const cssEscape = (value: string): string => {
    const CSS = win && win.CSS

    if (CSS && CSS.escape) {
      return CSS.escape(value)
    }

    return value.replace(/([^\w-])/g, '\\$1')
  }

  const canScroll = (node: Element, axis: 'x' | 'y') => {
    if (!win) {
      return false
    }

    const style = win.getComputedStyle(node)
    const overflow = axis === 'y' ? style.overflowY : style.overflowX
    const scrollable = overflow === 'auto' || overflow === 'scroll' || overflow === 'overlay'

    if (!scrollable) {
      return false
    }

    return axis === 'y' ? node.scrollHeight > node.clientHeight + 1 : node.scrollWidth > node.clientWidth + 1
  }

  const toPage = (rect: AnnotatePageRect): AnnotatePageRect => {
    const offset = pageOffset()

    return { height: rect.height, width: rect.width, x: rect.x + offset.x, y: rect.y + offset.y }
  }

  const toView = (pageRect: AnnotatePageRect): AnnotatePageRect => {
    const offset = pageOffset()

    return { height: pageRect.height, width: pageRect.width, x: pageRect.x - offset.x, y: pageRect.y - offset.y }
  }

  const viewOf = (track: Track): AnnotatePageRect => {
    if (!track.el || !visibility.live(track.el)) {
      return toView(track.page)
    }

    const at = box(track.el)

    return track.off
      ? { height: track.page.height, width: track.page.width, x: at.x + track.off.x, y: at.y + track.off.y }
      : at
  }

  /** One walk of the page serves every lookup made in the same go. */
  let tree: null | PageTree = null
  let going = 0

  const inOneGo = <T>(work: () => T): T => {
    going++

    try {
      return work()
    } finally {
      tree = --going ? tree : null
    }
  }

  /** The one element `selector` means on this page, frames and components
   *  included, or null when it means none or several. */
  const only = (selector: string): Element | null =>
    inOneGo(() => {
      try {
        const found = secrets.search((tree ??= secrets.plant(doc)), selector)

        return found.length === 1 ? found[0] : null
      } catch {
        return null
      }
    })

  /** The element a pin was left on, looked for in its own frame or component:
   *  its twins have the same markup. */
  const pinned = ({ inside, selector }: Trail): Element | null => {
    if (!selector || !inside) {
      return selector ? only(selector) : null
    }

    let root: Document | ShadowRoot = doc

    try {
      for (const step of inside.split(', then ')) {
        const holders: NodeListOf<Element> = root.querySelectorAll(step)
        const { contentDocument, shadowRoot } = holders[0] as HTMLIFrameElement
        const next: Document | null | ShadowRoot = shadowRoot || contentDocument

        if (holders.length !== 1 || !next) {
          return null
        }

        root = next
      }

      const found = root.querySelectorAll(selector)

      return found.length === 1 ? found[0] : null
    } catch {
      return null
    }
  }

  /** Five steps are enough to recognise most elements. More are added, as bare
   *  tags, only until the path means this element and no other. */
  const cssPath = (el: Element): string => {
    const parts: string[] = []
    let node: Element | null = el

    while (node && node.nodeType === 1 && (parts.length < 5 || only(parts.join('>')) !== el)) {
      const tag = node.tagName.toLowerCase()

      if (node.id) {
        parts.unshift(`#${cssEscape(node.id)}`)

        if (only(parts.join('>')) === el) {
          break
        }

        node = node.parentElement

        continue
      }

      const cls = (parts.length < 5 ? node.getAttribute('class') || '' : '')
        .trim()
        .split(/\s+/)
        .filter(Boolean)
        .slice(0, 2)
        .map(name => `.${cssEscape(name)}`)
        .join('')

      let sel = tag + cls
      const siblings = node.parentNode ? node.parentNode.children : []
      let nth = 0
      let same = 0

      for (let i = 0; i < siblings.length; i++) {
        same += siblings[i].tagName === node.tagName ? 1 : 0
        nth = siblings[i] === node ? same : nth
      }

      if (same > 1) {
        sel += `:nth-of-type(${nth})`
      }

      parts.unshift(sel)
      node = node.parentElement

      if (tag === 'body' || (node && node === node.ownerDocument.documentElement)) {
        break
      }
    }

    return parts.join('>')
  }

  /** What holds the tree `el` is in: a component, or a frame of this site. */
  const holderOf = (el: Element): Element | null => {
    const root = el.getRootNode()

    if (root.nodeType === 11) {
      return (root as ShadowRoot).host || null
    }

    return root === doc || root.nodeType !== 9 ? null : ((root as Document).defaultView?.frameElement ?? null)
  }

  const insideOf = (el: Element): string | undefined => {
    const path: string[] = []

    for (let at = holderOf(el); at; at = holderOf(at)) {
      path.unshift(cssPath(at))
    }

    return path.join(', then ') || undefined
  }

  const readCss = (el: Element): Record<string, string> => {
    const computed = win?.getComputedStyle(el)
    const out: Record<string, string> = {}

    if (!computed) {
      return out
    }

    for (const key of cssKeys) {
      const value = computed.getPropertyValue(key).trim()

      if (!value || value === 'normal' || value === 'none' || value === 'auto' || value === '0px') {
        continue
      }

      out[key] = value.length > 80 ? `${value.slice(0, 79)}…` : value
    }

    return out
  }

  /**
   * Markup for the picked element, with anything secret-shaped stripped first.
   *
   * A comment is user-authored context, but the element under the cursor is
   * whatever the page put there: a filled password box, a token in a hidden
   * input, an api-key data attribute. Redaction happens on a clone here, in
   * the guest, so the secret never reaches the host, the composer, or the
   * model. Same reason `browser_type` masks what it types.
   *
   * Walk every descendant, not just form controls. A comment on a parent of a
   * `data-api-key` node still serializes that child. Also clear the live
   * `.value` of secret-shaped fields: typed passwords and secret textareas do
   * not always show up as attributes. Target text is taken from this same
   * clone so a textarea body cannot leak after the HTML is clean.
   */
  const { echoes, isSecretControl, looksSecret, repeats, ties } = secrets

  const clearControlValue = (node: Element): void => {
    const tag = node.tagName.toLowerCase()

    if (tag === 'input' || tag === 'select') {
      const field = node as HTMLInputElement
      field.value = '[redacted]'
      node.setAttribute('value', '[redacted]')
    }

    if (tag === 'textarea') {
      const field = node as HTMLTextAreaElement
      field.value = '[redacted]'
      node.textContent = '[redacted]'
    }

    // A select's options are its possible contents; anything else secret
    // (a contenteditable, a `data-secret` node) holds them as text.
    if (tag !== 'input' && tag !== 'textarea') {
      node.textContent = tag === 'select' ? '' : '[redacted]'
    }
  }

  const redactClone = (el: Element): Element | null => {
    let clone: Element

    try {
      clone = el.cloneNode(true) as Element
    } catch {
      return null
    }

    // Classified on the live nodes, not the copies: whether a box was ever a
    // password is remembered per element, and the copy is a new element.
    const originals: Element[] = [el]
    const nodes: Element[] = [clone]
    const liveNested = el.querySelectorAll('*')
    const nested = clone.querySelectorAll('*')

    for (let i = 0; i < nested.length; i++) {
      originals.push(liveNested[i])
      nodes.push(nested[i])
    }

    // A password field's label, hint, output or legend can show what the
    // field holds. The page may have changed since the last pick, so the ties
    // are looked up afresh for each one.
    const tied = ties(doc)

    nodes.forEach((node, i) => {
      const live = originals[i]
      const held = tied(live)

      for (const name of node.getAttributeNames()) {
        const value = node.getAttribute(name) || ''

        if (looksSecret(name) || echoes(live, value) || repeats(held, value)) {
          node.setAttribute(name, '[redacted]')
        }
      }

      if (isSecretControl(live)) {
        clearControlValue(node)
      }
    })

    const hidden = cover.hiddenIn(originals, tied)

    for (let i = nodes.length - 1; i >= 0; i--) {
      if (hidden.has(originals[i]) && !isSecretControl(originals[i])) {
        const texts = doc.createTreeWalker(nodes[i], 4)

        for (let text = texts.nextNode(); text; text = texts.nextNode()) {
          text.nodeValue = ''
        }

        nodes[i].insertBefore(doc.createTextNode('[redacted]'), nodes[i].firstChild)
      }
    }

    return clone
  }

  const budgetHtml = (html: string): string => {
    if (html.length <= htmlBudget) {
      return html
    }

    // Keep the opening tag, where the classes and props live, over the tail.
    return `${html.slice(0, htmlBudget - 1)}…`
  }

  const identityOf = (el: Element): AnnotatePageIdentity => {
    const around = secrets.above(el)
    const tag = el.tagName.toLowerCase()
    // A part of something marked secret carries no mark of its own.
    const secret = !!around && secrets.sheltered(around)
    const clone = secret ? null : redactClone(el)
    const html = clone ? budgetHtml(clone.outerHTML || '') : `<${tag}>[redacted]</${tag}>`
    const text = (clone ? clone.textContent || '' : '[redacted]').replace(/\s+/g, ' ').trim()

    return inOneGo(() => ({
      css: readCss(el),
      html,
      inside: insideOf(el),
      selector: cssPath(el),
      tag,
      text: text.length > 80 ? `${text.slice(0, 79)}…` : text
    }))
  }

  /** The page's element at a point, also inside components and same-site
   *  frames. The empty background of a frame's page counts as the frame. */
  const underPoint = (x: number, y: number): Element | null => {
    const previous = host ? host.style.getPropertyValue('pointer-events') : ''
    host?.style.setProperty('pointer-events', 'none')
    pinsLayer?.style.setProperty('visibility', 'hidden')
    let found: Element | null = null
    let root: Document | null | ShadowRoot = doc

    while (root) {
      const hit: Element | null = root.elementFromPoint(x, y)

      if (!hit || hit === found || hit === hit.ownerDocument.documentElement || hit === hit.ownerDocument.body) {
        break
      }

      found = hit

      // A form answers both properties with its control of that name.
      const { contentDocument, shadowRoot } = hit as HTMLIFrameElement

      if (shadowRoot && shadowRoot.nodeType === 11) {
        root = shadowRoot
      } else if (/^i?frame$/.test(hit.localName) && contentDocument && contentDocument.documentElement) {
        // Its box does not say which point of a turned page was meant.
        const flat: boolean = !cover.turned(hit)
        const from = visibility.outward(contentDocument.documentElement, 0, 0)
        const to = visibility.outward(contentDocument.documentElement, 1, 1)

        root = flat && from && to ? contentDocument : null
        x = from && to ? (x - from.x) / (to.x - from.x) : x
        y = from && to ? (y - from.y) / (to.y - from.y) : y
      } else {
        root = null
      }
    }

    host?.style.setProperty('pointer-events', previous || 'auto')
    pinsLayer?.style.setProperty('visibility', 'visible')

    return found
  }

  /** Scrolled out of a box or frame it is in, where a mark would sit on top of
   *  something else. */
  const cutOff = (el: Element, rect: AnnotatePageRect): boolean =>
    !cover.within(secrets.above(el), (el.ownerDocument.defaultView || win!).getComputedStyle(el).position, rect)

  const place = (el: HTMLElement, rect: AnnotatePageRect) => {
    style(el, {
      height: `${Math.max(1, rect.height)}px`,
      left: `${rect.x}px`,
      top: `${rect.y}px`,
      width: `${Math.max(1, rect.width)}px`
    })
  }

  /** Follow what comes into the page for as long as it has marks, also while
   *  comment mode is off. */
  const births = (): Births | undefined => {
    const Observer = win && (win as unknown as { MutationObserver?: typeof MutationObserver }).MutationObserver

    if (shelf && Observer && !shelf.__hermesAnnotateBirths) {
      const at = new WeakMap<Node, number>()

      const note = (records: MutationRecord[]) => {
        for (const { addedNodes } of records) {
          for (let i = 0; i < addedNodes.length; i++) {
            at.set(addedNodes[i], born.pass)
          }
        }
      }

      const born: Births = { at, note, pass: 1, watch: new Observer(note) }
      shelf.__hermesAnnotateBirths = born
    }

    return shelf?.__hermesAnnotateBirths
  }

  const follow = (el: Element) => {
    for (let at: Element | null = el; at; at = holderOf(at)) {
      births()?.watch.observe(at.getRootNode(), { childList: true, subtree: true })
    }
  }

  /** Did `el` come into the page after the mark's own element was last there?
   *  One that was there beside it is another, whatever its selector says now. */
  const isNew = (el: Element, pin: LivePin): boolean => {
    if (!pin.el || el.ownerDocument !== pin.el.ownerDocument) {
      return true
    }

    for (let at: Node | null = el; at; at = at.parentNode || (at as ShadowRoot).host || null) {
      if ((births()?.at.get(at) ?? 0) > (pin.seen ?? 0)) {
        return true
      }
    }

    return false
  }

  const says = (el: Element, text: string | undefined): boolean => {
    const now = (el.textContent || '').replace(/\s+/g, ' ').trim()

    return (
      !text || text.includes('[redacted]') || (text.endsWith('…') ? now.startsWith(text.slice(0, -1)) : now === text)
    )
  }

  /** The new copy of a mark's element, once the page has put one up. */
  const successor = (pin: LivePin): Element | null => {
    const el = pinned(pin.trail)
    // Two comments can be on one element: they name it the same way.
    const taken = livePins.some(
      other =>
        other !== pin &&
        other.el === el &&
        !other.off &&
        (other.trail.selector !== pin.trail.selector || other.trail.inside !== pin.trail.inside)
    )

    return el && !(taken && !pin.off) && isNew(el, pin) && says(el, pin.trail.text) ? el : null
  }

  const settle = (pin: LivePin) => {
    const now = Date.now()
    let here = !!pin.el && visibility.live(pin.el)

    // A framework can swap the element for a new copy, and a page can put it up
    // only after its address changed. Looked for now and then, not every frame.
    if (!here && pin.trail.selector && Math.abs(now - (pin.looked ?? 0)) >= 250) {
      const el = successor(pin)
      pin.looked = el ? undefined : now
      pin.el = el || pin.el
      here = !!el

      if (el) {
        follow(el)
      }
    }

    const rect = viewOf(pin)

    if (here) {
      pin.cut = cutOff(pin.el!, rect)
      pin.seen = births()?.pass
    }

    // An area has a place of its own to fall back to. An element's mark stays
    // away while there is none, rather than pointing at something else.
    const away = here || pin.off ? pin.cut : !!(pin.el || pin.trail.selector)

    pin.page = toPage(rect)
    place(pin.wrap, rect)
    style(pin.wrap, { display: away ? 'none' : 'block' })
  }

  const settleAll = () => {
    const born = livePins.length ? births() : undefined

    born?.note(born.watch.takeRecords())
    inOneGo(() => livePins.forEach(settle))

    if (born) {
      born.pass++
    }
  }

  /** A page can zoom itself in its style (`html { zoom: .8 }`). Where things are is told without that,
   *  so the overlay takes it back. */
  const unzoom = () => {
    const { currentCSSZoom = 1 } = doc.documentElement as Element & { currentCSSZoom?: number }

    if (host && Number(host.style.getPropertyValue('zoom') || 1) * currentCSSZoom !== 1) {
      style(host, { zoom: String(1 / currentCSSZoom) })
    }
  }

  const relocate = () => {
    unzoom()
    settleAll()

    if (liveDraft && draftBox && draftBox.style.getPropertyValue('display') !== 'none') {
      const rect = viewOf(liveDraft)
      liveDraft.page = toPage(rect)
      place(draftBox, rect)
      const key = [rect.x, rect.y, rect.width, rect.height].join(',')

      if (key !== lastDraftKey) {
        lastDraftKey = key
        emit({ page: liveDraft.page, rect, type: 'reposition' })
      }
    }
  }

  const loop = () => {
    if (!host || !host.isConnected) {
      raf = 0

      return
    }

    relocate()

    if (win) {
      raf = win.requestAnimationFrame(loop)
    }
  }

  const ensureLoop = () => {
    if (win && !raf) {
      raf = win.requestAnimationFrame(loop)
    }
  }

  const paintOutline = (el: HTMLElement, heavy: boolean) => {
    style(el, {
      background: heavy ? fill : 'transparent',
      border: `${stroke} solid ${blue}`,
      'border-radius': '4px',
      'box-shadow': heavy ? `0 0 0 1px ${blue}, 0 8px 24px rgba(15, 23, 42, 0.18)` : `0 0 0 1px ${blue}`,
      'box-sizing': 'border-box',
      'pointer-events': 'none',
      position: 'fixed'
    })
  }

  /** `press`: a saved comment's mark opens it, by mouse and by keyboard. */
  const makeMarker = (number: number, press?: () => void): HTMLElement => {
    const mark = doc.createElement(press ? 'button' : 'div')
    mark.setAttribute('data-annotate-marker', String(number))
    mark.textContent = String(number)
    style(mark, {
      'align-items': 'center',
      background: blue,
      border: '2px solid #fff',
      'border-radius': '999px',
      'box-shadow': '0 2px 8px rgba(15, 23, 42, 0.28)',
      color: '#fff',
      display: 'flex',
      'font-family': "-apple-system, 'Segoe UI', sans-serif",
      'font-size': '11px',
      'font-weight': '700',
      height: `${markerSize}px`,
      'justify-content': 'center',
      left: `${-markerSize / 2}px`,
      'letter-spacing': '0',
      'line-height': '1',
      'pointer-events': 'none',
      position: 'absolute',
      top: `${-markerSize / 2}px`,
      width: `${markerSize}px`,
      'z-index': '2'
    })

    if (press) {
      style(mark, { cursor: 'pointer', padding: '0', 'pointer-events': 'auto' })
      mark.addEventListener('click', press)
    }

    return mark
  }

  const ensure = () => {
    if (host && shadow && hoverBox && draftBox && marquee && pinsLayer) {
      return
    }

    const stale = doc.querySelectorAll('hermes-annotate')

    for (let i = 0; i < stale.length; i++) {
      stale[i].remove()
    }

    host = doc.createElement('hermes-annotate')
    host.setAttribute('data-annotate-host', 'true')
    style(host, {
      background: 'transparent',
      border: '0',
      cursor: 'crosshair',
      display: 'block',
      height: '100%',
      inset: '0',
      margin: '0',
      overflow: 'visible',
      padding: '0',
      'pointer-events': 'auto',
      position: 'fixed',
      'user-select': 'none',
      width: '100%',
      'z-index': '2147483000'
    })

    shadow = host.attachShadow({ mode: 'open' })
    hoverBox = doc.createElement('div')
    hoverBox.setAttribute('data-annotate-outline', 'hover')
    paintOutline(hoverBox, false)
    style(hoverBox, { display: 'none', opacity: '0.85' })

    draftBox = doc.createElement('div')
    draftBox.setAttribute('data-annotate-outline', 'draft')
    paintOutline(draftBox, true)
    style(draftBox, { display: 'none' })
    draftBox.appendChild(makeMarker(1))

    marquee = doc.createElement('div')
    marquee.setAttribute('data-annotate-marquee', 'true')
    style(marquee, {
      background: fill,
      border: `1.5px dashed ${blue}`,
      'border-radius': '2px',
      display: 'none',
      'pointer-events': 'none',
      position: 'fixed'
    })

    pinsLayer = doc.createElement('div')
    style(pinsLayer, { inset: '0', 'pointer-events': 'none', position: 'fixed' })

    shadow.appendChild(hoverBox)
    shadow.appendChild(draftBox)
    shadow.appendChild(marquee)
    shadow.appendChild(pinsLayer)
    doc.documentElement.appendChild(host)
    unzoom()
  }

  /** From where a drag began to here, or to the edge of the page past which
   *  the mouse has gone. */
  const dragged = (from: { x: number; y: number }, event: MouseEvent): AnnotatePageRect => {
    const x = Math.max(0, Math.min(event.clientX, win ? win.innerWidth : event.clientX))
    const y = Math.max(0, Math.min(event.clientY, win ? win.innerHeight : event.clientY))

    return { height: Math.abs(y - from.y), width: Math.abs(x - from.x), x: Math.min(from.x, x), y: Math.min(from.y, y) }
  }

  const onMove = (event: MouseEvent) => {
    if (!hoverBox || (!drag && event.target !== host)) {
      return
    }

    if (drag && marquee) {
      style(marquee, { display: 'block' })
      place(marquee, dragged(drag, event))
      style(hoverBox, { display: 'none' })

      return
    }

    const hit = underPoint(event.clientX, event.clientY)

    if (!hit) {
      style(hoverBox, { display: 'none' })

      return
    }

    style(hoverBox, { display: 'block' })
    place(hoverBox, box(hit))
  }

  const onDown = (event: MouseEvent) => {
    // A saved comment's mark takes its own clicks.
    if (event.button !== 0 || (event.composedPath()[0] as Element).localName === 'button') {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    drag = { x: event.clientX, y: event.clientY }
    areaForced = event.shiftKey
  }

  const onUp = (event: MouseEvent) => {
    if (!drag) {
      return
    }

    event.preventDefault()
    event.stopPropagation()

    const start = drag
    drag = null
    const area = dragged(start, event)
    const isArea = areaForced || area.width > 8 || area.height > 8
    areaForced = false

    if (marquee) {
      style(marquee, { display: 'none' })
    }

    if (isArea) {
      const rect = { ...area, height: Math.max(8, area.height), width: Math.max(8, area.width) }

      // The area belongs to what is in its middle, and scrolls along with it.
      const el = underPoint(rect.x + rect.width / 2, rect.y + rect.height / 2)
      const at = el && box(el)

      liveDraft = {
        el,
        off: at ? { x: rect.x - at.x, y: rect.y - at.y } : undefined,
        page: toPage(rect)
      }
      lastDraftKey = ''
      const { inside, selector, text } = el ? identityOf(el) : ({} as Trail)
      emit({ anchor: { inside, off: liveDraft.off, selector, text }, page: liveDraft.page, rect, type: 'pick-area' })

      return
    }

    const hit = underPoint(event.clientX, event.clientY)

    if (!hit) {
      return
    }

    const rect = box(hit)

    if (![rect.height, rect.width, rect.x, rect.y].every(Number.isFinite)) {
      emit({ type: 'lost' })

      return
    }

    liveDraft = { el: hit, page: toPage(rect) }
    lastDraftKey = ''
    emit({ identity: identityOf(hit), rect, type: 'pick-element' })
  }

  const onWheel = (event: WheelEvent) => {
    event.preventDefault()
    let scroller = underPoint(event.clientX, event.clientY)

    while (scroller) {
      // The page inside a frame scrolls without saying so in its style.
      const inner = /^i?frame$/.test(scroller.localName) && (scroller as HTMLIFrameElement).contentDocument
      const page = inner ? inner.scrollingElement : null
      const pageScrolls = !!page && (page.scrollHeight > page.clientHeight || page.scrollWidth > page.clientWidth)

      if (pageScrolls || canScroll(scroller, 'y') || canScroll(scroller, 'x')) {
        const target = pageScrolls ? page! : scroller
        target.scrollTop += event.deltaY
        target.scrollLeft += event.deltaX
        relocate()

        return
      }

      scroller = secrets.above(scroller)
    }

    if (win) {
      win.scrollBy(event.deltaX, event.deltaY)
    } else {
      const root = doc.scrollingElement || doc.documentElement
      root.scrollTop += event.deltaY
      root.scrollLeft += event.deltaX
    }

    relocate()
  }

  const onKey = (event: KeyboardEvent) => {
    if (event.key === 'Escape') {
      event.preventDefault()
      emit({ type: 'end' })
    }
  }

  const bind = () => {
    if (!host) {
      return
    }

    host.addEventListener('mousedown', onDown, true)
    // On the window: a drag can go on, and end, over the page's scrollbar,
    // which the overlay itself never hears of.
    win?.addEventListener('mousemove', onMove, true)
    win?.addEventListener('mouseup', onUp, true)
    host.addEventListener('wheel', onWheel, { passive: false })
    win?.addEventListener('keydown', onKey, true)
    win?.addEventListener('scroll', relocate, true)
    win?.addEventListener('resize', relocate)
    doc.addEventListener('scroll', relocate, true)
    win?.visualViewport?.addEventListener('scroll', relocate)
    win?.visualViewport?.addEventListener('resize', relocate)
  }

  const unbind = () => {
    host?.removeEventListener('mousedown', onDown, true)
    win?.removeEventListener('mousemove', onMove, true)
    win?.removeEventListener('mouseup', onUp, true)
    host?.removeEventListener('wheel', onWheel)
    win?.removeEventListener('keydown', onKey, true)
    win?.removeEventListener('scroll', relocate, true)
    win?.removeEventListener('resize', relocate)
    doc.removeEventListener('scroll', relocate, true)
    win?.visualViewport?.removeEventListener('scroll', relocate)
    win?.visualViewport?.removeEventListener('resize', relocate)

    if (win && raf) {
      win.cancelAnimationFrame(raf)
      raf = 0
    }
  }

  /** Leave with the page what finds the marks again, for a later session. */
  const shelve = () => {
    if (!shelf) {
      return
    }

    shelf.__hermesAnnotatePins = [...livePins, ...parked].map(
      ({ cut, el, number, off, page, rect, seen }): KeptPin => ({ cut, el, number, off, page, rect, seen })
    )

    if (!shelf.__hermesAnnotatePins.length) {
      shelf.__hermesAnnotateBirths?.watch.disconnect()
      delete shelf.__hermesAnnotateBirths
      delete shelf.__hermesAnnotatePins
    }
  }

  const showPins = (pins: AnnotatePinChrome[], keepDraft = false, others = false) => {
    ensure()

    if (!pinsLayer) {
      return
    }

    // Numbers start over with a new chat, so the number alone is not the pin.
    const same = (one: { number: number; rect: AnnotatePageRect }, other: typeof one): boolean =>
      one.number === other.number && one.rect.x === other.rect.x && one.rect.y === other.rect.y

    const previous = [...livePins, ...parked]
    parked = others ? previous.filter(item => !pins.some(pin => same(item, pin))) : []
    // The marks are drawn anew: the one the keyboard was on keeps it.
    const focused = shadow?.activeElement?.getAttribute('data-annotate-marker')
    pinsLayer.replaceChildren()
    livePins = []

    for (const pin of pins) {
      const old = previous.find(item => same(item, pin))
      // Only the comment just saved, the last one, is what the draft was on, unless that was a saved one.
      const isNewest = !keepDraft && pin === pins[pins.length - 1] && liveDraft && !('number' in liveDraft)
      const known: null | Track = (isNewest && liveDraft) || old || null
      const wrap = doc.createElement('div')

      const live: LivePin = {
        ...known,
        el: known?.el ?? null,
        looked: undefined,
        number: pin.number,
        off: known?.off ?? pin.off,
        page: known?.page || pin.page || toPage(pin.rect),
        rect: pin.rect,
        trail: { inside: pin.inside, selector: pin.selector, text: pin.text },
        wrap
      }

      wrap.setAttribute('data-annotate-pin', String(pin.number))
      paintOutline(wrap, true)
      wrap.appendChild(
        makeMarker(pin.number, () => {
          liveDraft = live
          lastDraftKey = ''
          emit({ number: pin.number, rect: viewOf(live), type: 'open-pin' })
        })
      )
      pinsLayer.appendChild(wrap)
      livePins.push(live)

      if (live.el) {
        follow(live.el)
      }
    }

    settleAll()
    shelve()

    if (focused) {
      pinsLayer.querySelector<HTMLElement>(`button[data-annotate-marker="${focused}"]`)?.focus({ preventScroll: true })
    }

    if (!keepDraft) {
      liveDraft = null
      lastDraftKey = ''
    }

    ensureLoop()
  }

  const showDraft = (rect: AnnotatePageRect, number: number) => {
    ensure()

    if (!draftBox) {
      return
    }

    if (!liveDraft) {
      liveDraft = { el: null, page: toPage(rect) }
    }

    draftBox.replaceChildren(makeMarker(number))
    style(draftBox, { display: 'block' })
    place(draftBox, liveDraft.el && liveDraft.el.isConnected ? box(liveDraft.el) : viewOf(liveDraft))

    if (hoverBox) {
      style(hoverBox, { display: 'none' })
    }

    ensureLoop()
  }

  const hideDraft = () => {
    liveDraft = null
    lastDraftKey = ''

    if (draftBox) {
      style(draftBox, { display: 'none' })
    }
  }

  /**
   * Two frames. `executeJavaScript` resolving only means the style property is
   * set — the compositor has not drawn it yet, and `capturePage` grabs whatever
   * is on screen. Capturing straight after `showDraft` therefore photographs
   * the page one frame before the marker exists, which is why saved crops came
   * back outlined but unnumbered. One rAF schedules us before the next paint;
   * the second lands after it.
   */
  const afterPaint = (): Promise<void> =>
    new Later(resolve => {
      if (!win) {
        resolve()

        return
      }

      win.requestAnimationFrame(() => win.requestAnimationFrame(() => resolve()))
    })

  /**
   * Dress the page for one crop: the draft's own marker, nothing else.
   *
   * Saved pins live in the page, so a neighbour's marker lands inside this
   * crop whenever the two elements sit within the crop padding of each other —
   * a comment on a heading came back carrying the marker of the comment on the
   * paragraph below it, and "Image 2 marks the target in blue" then pointed at
   * a 1. Hover chrome is transient but would be captured just the same.
   *
   * What the comment's text leaves out is covered, wherever it is in view: the
   * crop shows the neighbours too. Compared again after the paint, and once
   * more when the picture is taken, since the page can move at any time.
   */
  const beginCapture = async (): Promise<boolean> => {
    if (!host || !host.isConnected) {
      return false
    }

    showAgentMarks(false)

    if (pinsLayer) {
      style(pinsLayer, { display: 'none' })
    }

    if (hoverBox) {
      style(hoverBox, { display: 'none' })
    }

    const boxes = cover.covers()
    covered = keyOf(boxes)

    if (boxes.length) {
      drawCovers(boxes)
    }

    await afterPaint()

    return stillCovered()
  }

  /** The agent's pointer and labels (watch-in-page.ts) are no part of the page, nor of the user's comment. */
  const showAgentMarks = (shown: boolean) => {
    const marks = doc.querySelectorAll<HTMLElement>('hermes-watch')

    for (let i = 0; i < marks.length; i++) {
      style(marks[i], { display: shown ? 'block' : 'none' })
    }
  }

  const keyOf = (boxes: AnnotatePageRect[]): string =>
    boxes.map(({ height, width, x, y }) => [x, y, width, height].join(',')).join(' ')

  /** Opaque boxes above everything, an open dialog or popover of the page too,
   *  with only the draft's own marker on top of them. */
  const drawCovers = (boxes: AnnotatePageRect[]) => {
    coverLayer = doc.createElement('div')
    coverLayer.setAttribute('data-annotate-covers', '')
    coverLayer.setAttribute('popover', 'manual')
    style(coverLayer, {
      background: 'transparent',
      border: '0',
      display: 'block',
      height: '100vh',
      inset: '0',
      margin: '0',
      'max-height': 'none',
      'max-width': 'none',
      overflow: 'visible',
      padding: '0',
      'pointer-events': 'none',
      position: 'fixed',
      width: '100vw'
    })

    for (const rect of boxes) {
      const lid = doc.createElement('div')
      style(lid, { background: '#111', position: 'fixed' })
      place(lid, rect)
      coverLayer.appendChild(lid)
    }

    shadow!.appendChild(coverLayer)
    coverLayer.showPopover?.()

    if (draftBox) {
      coverLayer.appendChild(draftBox)
    }
  }

  /** Did all that is covered stay where it is, with nothing new beside it? */
  const stillCovered = (): boolean => {
    const drawn =
      !coverLayer || (coverLayer.isConnected && (!coverLayer.showPopover || coverLayer.matches(':popover-open')))

    return drawn && covered !== null && (!covered || !!coverLayer) && covered === keyOf(cover.covers())
  }

  const endCapture = (): boolean => {
    let kept = false

    try {
      kept = stillCovered()
    } catch {
      // Then it is not known to be covered.
    }

    covered = null
    showAgentMarks(true)

    if (coverLayer) {
      if (draftBox && shadow) {
        shadow.appendChild(draftBox)
      }

      coverLayer.remove()
      coverLayer = null
    }

    if (pinsLayer) {
      style(pinsLayer, { display: 'block' })
    }

    return kept
  }

  const teardown = () => {
    unbind()
    showAgentMarks(true)
    emit({ type: 'end' })
    host?.remove()
    host = null
    shadow = null
    hoverBox = null
    draftBox = null
    marquee = null
    pinsLayer = null
    coverLayer = null
    covered = null
    drag = null
    liveDraft = null
    shelve()
    livePins = []
    waiting = null
    queued.length = 0
  }

  return {
    beginCapture,
    endCapture,
    getMarkerNumbers: () => {
      if (!shadow) {
        return []
      }

      return Array.from(shadow.querySelectorAll('[data-annotate-pin] [data-annotate-marker]')).map(node =>
        Number(node.getAttribute('data-annotate-marker') || '0')
      )
    },
    getOutlineColor: () => {
      const outline = shadow?.querySelector('[data-annotate-outline], [data-annotate-pin]') as HTMLElement | null

      return outline?.style.getPropertyValue('border-color') || outline?.style.borderColor || blue
    },
    hideDraft,
    install: () => {
      ensure()
      bind()
      ensureLoop()
    },
    isInstalled: () => Boolean(host && host.isConnected),
    relocate,
    showDraft,
    showPins,
    teardown,
    wait: () => {
      if (queued.length) {
        return Later.resolve(queued.shift() as AnnotatePageEvent)
      }

      return new Later(resolve => {
        waiting = resolve
      })
    }
  }
}

/** Source for `executeJavaScript` — the guest page has no module graph. */
export function annotateInPageSource(): string {
  return `(function (secrets) {
  var visibility = (${visibilityKit.toString()})(document, window, secrets, ${spotsKit.toString()});
  var cover = (${coverKit.toString()})(document, window, secrets, visibility);
  return (${annotateInPageCore.toString()})(document, secrets, visibility, cover);
})((${secretKit.toString()})())`
}
