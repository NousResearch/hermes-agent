/**
 * SECRET-SHAPED — the one rule for which parts of a preview page must never be
 * read back to the host: a password box (also after a show-password toggle
 * made it plain text), a hidden input, a field whose name or id says
 * key/token/secret, a node whose autocomplete says so or that is marked
 * `data-secret`.
 *
 * Shared by the annotate overlay (which redacts what a comment captures) and
 * the act engine (which names and reports elements to the agent), so the two
 * cannot drift apart.
 *
 * SELF-CONTAINMENT. Both consumers are stringified into the guest page and
 * receive this kit as an argument, injected as `(${secretKit})()` next to
 * them. The factory closes over nothing and declares everything inside itself:
 * a free identifier would be a ReferenceError in the page, and an import named
 * by a consumer would be renamed by the minifier in packaged builds only.
 */

/** One document or open shadow tree, with the trees nested in it: the shadow
 *  roots and same-origin frame documents its elements hold, in page order. */
export interface PageTree {
  inner: { host: Element; tree: PageTree }[]
  root: Document | ShadowRoot
}

export interface SecretKit {
  /** The element around `node` as the page is drawn: the slot it is put into,
   *  else its parent, else the component or same-origin frame it is the top of.
   *  Every question about what surrounds a node goes up this way. */
  above(node: Node): Element | null
  /** Has no box of its own (`display: contents`, the default of a slot). The
   *  browser calls it not visible, yet what is inside it is on show. */
  boxless(el: Element): boolean
  /** Every element matching `selector` under `root`, open shadow trees and
   *  same-origin frames included, each tree listed at its host's place. */
  deepQuery(root: Document | ShadowRoot, selector: string): Element[]
  /** Does `text` contain what secret control `node` currently holds? A page
   *  can mirror what was typed into the control's own attributes. */
  echoes(node: Element, text: string): boolean
  /** A form control or node whose contents must never leave the page. */
  isSecretControl(node: Element): boolean
  /** What `node` is drawn with, the way back from `above`: a slot shows what was
   *  put into it, else its own fallback, and a component its shadow tree. Every
   *  question about what sits inside a node goes down this way. */
  inside(node: Node): ArrayLike<Node>
  /** Is this text on the page to be read, whatever its parents are? */
  inked(text: Text): boolean
  /** Does a name, id, or autocomplete token read like a credential? */
  looksSecret(value: string): boolean
  /** Walk the page once for the trees `search` then queries natively. */
  plant(root: Document | ShadowRoot): PageTree
  /** Does `text` contain any of `held`, the contents `ties` gave for an
   *  element? With `cut`, also when `text` ends partway through one of them. */
  repeats(held: string[], text: string, cut?: boolean): boolean
  /** `deepQuery` over trees already found. */
  search(tree: PageTree, selector: string): Element[]
  /** The open shadow trees of one document, in the order the page text tells
   *  them. Those in frames are not among them. */
  shadows(doc: Document): ShadowRoot[]
  /** Is `node` marked as secret, or anything around it? */
  sheltered(node: Node): boolean
  /** The origin a frame was pointed at, never its path or query, which can
   *  carry a sign-in token. Empty for a frame with no address of its own. */
  siteOf(frame: Element): string
  /** `node`'s text, with the text of every secret control inside it left out,
   *  and none at all when `node` sits inside one. Bounded: `whole` is false
   *  when the walk stopped before the end of a very large subtree. What is
   *  inside `except`, when that is another node, is left out too. */
  textOf(node: Node, except?: Node): { text: string; whole: boolean }
  /** One pass's lookup of the password-type fields an element is tied to by
   *  markup, answered with what those fields hold now. See `ties` below. */
  ties(doc: Document): SecretTies
}

/** What the fields `node` is tied to hold: fields that `node` or one of its
 *  ancestors labels, describes or is an output for, and with `inner` also the
 *  fields that an element inside `node` does. Empty when there are none. */
export type SecretTies = (node: Element, inner?: boolean) => string[]

export function secretKit(): SecretKit {
  const secretName = /key|token|secret|password|auth|session|credential|one-time-code/

  const looksSecret = (value: string): boolean => secretName.test(value.toLowerCase())

  // Every trip into the page builds a fresh kit, and a show-password toggle
  // turns a box seen as a password into `type=text` holding the same contents.
  // So boxes seen as passwords are remembered on the page's own window. Page
  // script can put anything under that key; whatever is not a real WeakSet
  // counts as nothing remembered rather than breaking the whole trip.
  const local = new WeakSet<Element>()
  const has = WeakSet.prototype.has
  const add = WeakSet.prototype.add

  const passwordBoxes = (node: Element): WeakSet<Element> => {
    const view = node.ownerDocument ? node.ownerDocument.defaultView : null

    if (!view) {
      return local
    }

    const store = view as unknown as Record<symbol, unknown>
    const key = Symbol.for('hermes.preview.password-boxes')

    try {
      const found = store[key]

      if (found) {
        has.call(found as WeakSet<Element>, node)

        return found as WeakSet<Element>
      }

      const made = new WeakSet<Element>()
      store[key] = made

      return made
    } catch {
      return local
    }
  }

  /** False when the preload says yes. The frames around `node` are asked first:
   *  that has the preload of the page listen in the blank ones. */
  const ask = (node: Element): boolean => {
    const frame = holderOf(node.ownerDocument)

    if (frame) {
      ask(frame)
    }

    const question = new CustomEvent('hermes-was-password', { cancelable: true, composed: true })

    return EventTarget.prototype.dispatchEvent.call(node, question)
  }

  const wasPasswordBox = (node: Element): boolean => {
    const tag = node.tagName.toLowerCase()
    const type = (node.getAttribute('type') || '').toLowerCase()
    const seen = passwordBoxes(node)

    if (tag === 'input' && type === 'password') {
      add.call(seen, node)

      return true
    }

    if (has.call(seen, node)) {
      return true
    }

    // The page may have done all that before anyone looked. The guest preload
    // knows: it cancels this event (electron/preview-guest-passwords.ts).
    if (tag === 'input' || tag === 'textarea') {
      try {
        if (!ask(node)) {
          add.call(seen, node)

          return true
        }
      } catch {
        // A page that broke its own events: go by what is in the page.
      }
    }

    return false
  }

  /** What holds a whole tree: a shadow root's host, a document's frame. */
  const holderOf = (root: Node): Element | null => {
    if (root.nodeType === 11) {
      return (root as ShadowRoot).host || null
    }

    const view = root.nodeType === 9 ? (root as Document).defaultView : null

    return view ? view.frameElement : null
  }

  // A form answers `getAttribute` with its control of that name, and any
  // element's surroundings can be a form.
  const attr = (node: Element, name: string): null | string => Element.prototype.getAttribute.call(node, name)

  const marked = (node: Element): boolean =>
    attr(node, 'data-secret') !== null || looksSecret(attr(node, 'autocomplete') || '')

  // A component is marked on its host or on what it wraps its slot in, not on
  // the control inside; an embedded form, on its frame or around it.
  const surrounded = (node: Element): boolean => {
    for (let up = above(node); up; up = above(up)) {
      if (marked(up) || (attr(up, 'type') || '').toLowerCase() === 'password') {
        return true
      }
    }

    return false
  }

  const isSecretControl = (node: Element): boolean => {
    const tag = node.tagName.toLowerCase()
    const type = (node.getAttribute('type') || '').toLowerCase()

    if (
      wasPasswordBox(node) ||
      (tag === 'input' && type === 'hidden') ||
      marked(node)
    ) {
      return true
    }

    if (
      (tag === 'input' || tag === 'textarea' || tag === 'select') &&
      (looksSecret(node.getAttribute('name') || '') || looksSecret(node.id || ''))
    ) {
      return true
    }

    // Whatever has a value to report answers for what is around it too.
    return typeof (node as HTMLInputElement).value === 'string' && surrounded(node)
  }

  const sheltered = (node: Node): boolean => {
    for (let at = node.nodeType === 1 ? (node as Element) : above(node); at; at = above(at)) {
      if (isSecretControl(at)) {
        return true
      }
    }

    return false
  }

  const above = (node: Node): Element | null => {
    const near = (node as Element).assignedSlot || node.parentElement

    return near || (node.parentNode ? holderOf(node.parentNode) : null)
  }

  const inside = (node: Node): ArrayLike<Node> => {
    const { localName, shadowRoot } = node as Element

    if (localName === 'slot') {
      const given = (node as HTMLSlotElement).assignedNodes()

      return given.length ? given : node.childNodes
    }

    return shadowRoot && shadowRoot.nodeType === 11 ? shadowRoot.childNodes : node.childNodes
  }

  const styleOf = (el: Element) => el.ownerDocument.defaultView!.getComputedStyle(el)

  const boxless = (el: Element): boolean => !!el.ownerDocument.defaultView && styleOf(el).display === 'contents'

  const inked = (text: Text): boolean => {
    const host = text.parentElement

    // Text put into a component that has no slot for it is shown nowhere.
    if (host && host.shadowRoot && host.shadowRoot.nodeType === 11 && !text.assignedSlot) {
      return false
    }

    const near = above(text)
    let box = near

    while (box && boxless(box)) {
      box = above(box)
    }

    if (!near || !box || styleOf(near).visibility !== 'visible' || styleOf(box).contentVisibility === 'hidden') {
      return false
    }

    const seen = (box as Element & { checkVisibility?: () => boolean }).checkVisibility
    const range = text.ownerDocument.createRange()

    range.selectNodeContents(text)

    return !(
      (typeof seen === 'function' ? !seen.call(box) : styleOf(box).display === 'none') ||
      (box.localName === 'details' && !box.hasAttribute('open')) ||
      (range.getClientRects && !range.getClientRects().length)
    )
  }

  /** The document a frame shows, or null for anything but a readable frame. */
  const shownIn = (el: Element): Document | null => {
    if (el.localName !== 'iframe' && el.localName !== 'frame') {
      return null
    }

    const inner = (el as HTMLIFrameElement).contentDocument

    return inner && inner.nodeType === 9 ? inner : null
  }

  const plant = (root: Document | ShadowRoot): PageTree => {
    const inner: PageTree['inner'] = []
    const all = root.querySelectorAll('*')
    const frames = root.querySelector('iframe, frame') !== null

    // Runs for every picture of a page, so each element costs one look.
    for (let i = 0; i < all.length; i++) {
      const el = all[i]
      const shadow = el.shadowRoot

      // A form answers `shadowRoot` with its control of that name, hence the
      // node type check.
      const below = shadow && shadow.nodeType === 11 ? shadow : frames ? shownIn(el) : null

      if (below) {
        inner.push({ host: el, tree: plant(below) })
      }
    }

    return { inner, root }
  }

  const search = (tree: PageTree, selector: string): Element[] => {
    const own = tree.root.querySelectorAll(selector)
    const found: Element[] = []
    let at = 0

    for (const { host, tree: below } of tree.inner) {
      // 4 is DOCUMENT_POSITION_FOLLOWING: everything up to the host goes first.
      while (at < own.length && !(host.compareDocumentPosition(own[at]) & 4)) {
        found.push(own[at++])
      }

      for (const nested of search(below, selector)) {
        found.push(nested)
      }
    }

    while (at < own.length) {
      found.push(own[at++])
    }

    return found
  }

  const shadows = (doc: Document): ShadowRoot[] => {
    const under = ({ inner }: PageTree): ShadowRoot[] =>
      inner.flatMap(({ tree }) => (tree.root.nodeType === 11 ? [tree.root as ShadowRoot, ...under(tree)] : []))

    return under(plant(doc))
  }

  const deepQuery = (root: Document | ShadowRoot, selector: string): Element[] => search(plant(root), selector)

  const siteOf = (frame: Element): string => {
    try {
      const { origin } = new URL(frame.getAttribute('src') || '', frame.ownerDocument.baseURI)

      return frame.getAttribute('src') && !frame.hasAttribute('srcdoc') && origin !== 'null' ? origin : ''
    } catch {
      return ''
    }
  }

  // The walk stops after a fixed number of nodes, so a huge subtree costs
  // about what reading its `textContent` did. A cut-short text is flagged: it
  // can hold part of a mirrored value that the whole text would give away.
  const gather = (node: Node, skip: (el: Element) => boolean): { text: string; whole: boolean } => {
    let text = ''
    let budget = 2000

    const take = (at: Node) => {
      budget--

      if (at.nodeType === 3) {
        text += at.nodeValue || ''
      } else if (at.nodeType !== 1 || !(/^(script|style)$/.test((at as Element).localName) || skip(at as Element))) {
        const nodes = inside(at)

        for (let i = 0; i < nodes.length && budget >= 0; i++) {
          take(nodes[i])
        }
      }
    }

    take(node)

    return { text, whole: budget >= 0 }
  }

  const textOf = (node: Node, except?: Node): { text: string; whole: boolean } =>
    sheltered(node)
      ? { text: '', whole: true }
      : gather(node, el => isSecretControl(el) || (el === except && el !== node))

  const flat = (text: string): string => text.replace(/\s+/g, ' ').trim().toLowerCase()

  const holds = (node: Element): string => {
    const held = (node as HTMLInputElement).value

    return flat(typeof held === 'string' ? held : gather(node, () => false).text)
  }

  const echoes = (node: Element, text: string): boolean => {
    if (!isSecretControl(node)) {
      return false
    }

    const current = holds(node)

    return !!current && flat(text).indexOf(current) !== -1
  }

  const repeats = (held: string[], text: string, cut?: boolean): boolean => {
    const said = held.length ? flat(text) : ''

    return held.some(current => {
      let match = said.indexOf(current) !== -1

      for (let n = current.length - 1; cut && !match && n > 0; n--) {
        match = said.endsWith(current.slice(0, n))
      }

      return match
    })
  }

  // A page can copy what a password field holds into a separate element that
  // its markup ties to the field: a label, a hint, an output, a legend. Such
  // an element is listed and captured on its own, so it must not be named
  // after the copy. Only fields whose contents are a password by type count
  // here (a password box, also after it was switched to plain text; a
  // credential `autocomplete`; `data-secret`), and only while they hold
  // something: a hidden input or a field that merely has a secret-sounding
  // name often holds a short ordinary value that unrelated text repeats.
  //
  // The index is built once per pass, on first use, from the fields outward,
  // and costs one tree walk and three fast queries on a page with no such
  // field. Ids are looked up with `getElementById`, never through a selector built from them, so no
  // id can make the lookup throw. Walks up the tree stop after `reach` steps.
  const ties = (doc: Document): SecretTies => {
    const reach = 256
    // An id list is split on ASCII whitespace only, as the browser splits it:
    // any other space, a no-break space for one, is part of an id.
    const spaces = /[ \t\n\f\r]+/
    const none: never[] = []
    let index: Map<Element, Element[]> | undefined
    const around = new Map<Element, Element[]>()

    const note = (map: Map<Element, Element[]>, at: Element, field: Element) => {
      const fields = map.get(at)

      if (!fields) {
        map.set(at, [field])
      } else if (fields.indexOf(field) === -1) {
        fields.push(field)
      }
    }

    const build = (): Map<Element, Element[]> => {
      const made = new Map<Element, Element[]>()
      const guarded = new Set<Element>()

      const mark = (at: Element | null, field: Element) => {
        if (!at || at === field) {
          return
        }

        note(made, at, field)

        let up = above(at)

        for (let n = 0; up && n < reach; n++, up = above(up)) {
          note(around, up, field)
        }
      }

      const take = (node: Element) => {
        // A form answers a property with its control of that name, so nothing
        // can be read from one safely; a form is not a field either.
        if (Object.prototype.toString.call(node) === '[object HTMLFormElement]') {
          return
        }

        const type = (node.getAttribute('type') || '').toLowerCase()
        const input = node.tagName.toLowerCase() === 'input'

        const password =
          wasPasswordBox(node) ||
          marked(node) ||
          surrounded(node)

        if (!password || (input && type === 'hidden') || guarded.has(node) || !holds(node)) {
          return
        }

        guarded.add(node)

        for (const label of (node as HTMLInputElement).labels || none) {
          mark(label, node)
        }


        // Ids are scoped to the tree the field lives in.
        const home = node.getRootNode() as Document

        for (const attr of ['aria-labelledby', 'aria-describedby']) {
          for (const id of (node.getAttribute(attr) || '').split(spaces)) {
            mark(home.getElementById(id), node)
          }
        }

        let up = above(node)

        for (let n = 0; up && n < reach; n++, up = above(up)) {
          if (up.localName === 'label') {
            mark(up, node)
          } else if (up.localName === 'fieldset') {
            mark(up.querySelector(':scope > legend'), node)
          }
        }
      }

      const tree = plant(doc)

      // One simple selector at a time: the browser answers each from a fast
      // path that a combined selector list does not get.
      for (const kind of ['input', 'textarea', '[data-secret]', '[autocomplete]']) {
        search(tree, kind).forEach(take)
      }

      for (const node of guarded.size ? search(tree, 'output[for]') : none) {
        for (const id of (node.getAttribute('for') || '').split(spaces)) {
          const field = (node.getRootNode() as Document).getElementById(id)

          if (field && guarded.has(field)) {
            mark(node, field)
          }
        }
      }

      return made
    }

    return (node, inner) => {
      index = index || build()

      if (!index.size) {
        return none
      }

      const fields = inner ? (around.get(node) || none).slice() : []
      let up: Element | null = node

      for (let n = 0; up && n < reach; n++, up = above(up)) {
        for (const field of index.get(up) || none) {
          if (fields.indexOf(field) === -1) {
            fields.push(field)
          }
        }
      }

      return fields.map(holds).filter(Boolean)
    }
  }

  return {
    above,
    boxless,
    deepQuery,
    echoes,
    inked,
    inside,
    isSecretControl,
    looksSecret,
    plant,
    repeats,
    search,
    shadows,
    sheltered,
    siteOf,
    textOf,
    ties
  }
}
