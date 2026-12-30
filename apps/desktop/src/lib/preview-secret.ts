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
  /** The element above `node`, stepping from an open shadow tree to its host
   *  and from a same-origin frame's document to the frame. */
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

  const wasPasswordBox = (node: Element): boolean => {
    const tag = node.tagName.toLowerCase()
    const type = (node.getAttribute('type') || '').toLowerCase()
    const seen = passwordBoxes(node)

    if (tag === 'input' && type === 'password') {
      add.call(seen, node)

      return true
    }

    return has.call(seen, node)
  }

  /** What holds a whole tree: a shadow root's host, a document's frame. */
  const holderOf = (root: Node): Element | null => {
    if (root.nodeType === 11) {
      return (root as ShadowRoot).host || null
    }

    const view = root.nodeType === 9 ? (root as Document).defaultView : null

    return view ? view.frameElement : null
  }

  // A component is marked on its host, not on the control it builds inside the
  // host's shadow tree; an embedded form, on its frame or around it.
  const hostMarked = (node: Element): boolean => {
    for (let host = holderOf(node.getRootNode()); host; host = holderOf(host.getRootNode())) {
      if (
        host.closest('[data-secret]') ||
        (host.getAttribute('type') || '').toLowerCase() === 'password' ||
        looksSecret(host.getAttribute('autocomplete') || '')
      ) {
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
      node.hasAttribute('data-secret') ||
      looksSecret(node.getAttribute('autocomplete') || '')
    ) {
      return true
    }

    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      return looksSecret(node.getAttribute('name') || '') || looksSecret(node.id || '') || hostMarked(node)
    }

    return false
  }

  const above = (node: Node): Element | null => {
    if (node.parentElement) {
      return node.parentElement
    }

    return node.parentNode ? holderOf(node.parentNode) : null
  }

  const styleOf = (el: Element) => el.ownerDocument.defaultView!.getComputedStyle(el)

  const boxless = (el: Element): boolean => !!el.ownerDocument.defaultView && styleOf(el).display === 'contents'

  const inked = (text: Text): boolean => {
    const host = text.parentElement

    // Text put into a component that has no slot for it is shown nowhere.
    if (host && host.shadowRoot && host.shadowRoot.nodeType === 11 && !text.assignedSlot) {
      return false
    }

    const near = text.assignedSlot || above(text)
    let box = near

    while (box && boxless(box)) {
      box = box.assignedSlot || above(box)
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

    root.querySelectorAll('*').forEach(el => {
      // A form answers `shadowRoot` with its control of that name, hence the
      // node type check.
      const below = el.shadowRoot && el.shadowRoot.nodeType === 11 ? el.shadowRoot : shownIn(el)

      if (below) {
        inner.push({ host: el, tree: plant(below) })
      }
    })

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
  const textOf = (node: Node, except?: Node): { text: string; whole: boolean } => {
    for (let up = above(node); up; up = above(up)) {
      if (isSecretControl(up)) {
        return { text: '', whole: true }
      }
    }

    let text = ''
    let budget = 2000
    let at: Node | null = node

    while (at && budget-- > 0) {
      const secret: boolean = at.nodeType === 1 && isSecretControl(at as Element)

      if (at.nodeType === 3) {
        text += at.nodeValue || ''
      }

      let next: Node | null = secret || (at === except && at !== node) ? null : at.firstChild

      while (!next && at && at !== node) {
        next = at.nextSibling

        if (!next) {
          at = at.parentNode
        }
      }

      at = next
    }

    return { text, whole: !at }
  }

  const flat = (text: string): string => text.replace(/\s+/g, ' ').trim().toLowerCase()

  const holds = (node: Element): string => {
    const held = (node as HTMLInputElement).value

    return flat(typeof held === 'string' ? held : node.textContent || '')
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
  // and costs one tree walk and three fast queries on a page with no such field. Ids are looked
  // up with `getElementById`, never through a selector built from them, so no
  // id can make the lookup throw. Walks up the tree stop after `reach` steps.
  const ties = (doc: Document): SecretTies => {
    const reach = 256
    // An id list is split on ASCII whitespace only, as the browser splits it:
    // any other space, a no-break space for one, is part of an id.
    const spaces = /[ \t\n\f\r]+/
    const none: never[] = []
    const up = Element.prototype.closest
    let marked: Map<Element, Element[]> | undefined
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
          node.hasAttribute('data-secret') ||
          looksSecret(node.getAttribute('autocomplete') || '') ||
          hostMarked(node)

        if (!password || (input && type === 'hidden') || guarded.has(node) || !holds(node)) {
          return
        }

        guarded.add(node)

        for (const label of (node as HTMLInputElement).labels || none) {
          mark(label, node)
        }

        mark(node.closest('label'), node)

        // Ids are scoped to the tree the field lives in.
        const home = node.getRootNode() as Document

        for (const attr of ['aria-labelledby', 'aria-describedby']) {
          for (const id of (node.getAttribute(attr) || '').split(spaces)) {
            mark(home.getElementById(id), node)
          }
        }

        for (let set: Element | null = node.closest('fieldset'); set; set = set.parentElement && up.call(set.parentElement, 'fieldset')) {
          mark(set.querySelector(':scope > legend'), node)
        }
      }

      const tree = plant(doc)

      // One simple selector at a time: the browser answers each from a fast
      // path that a combined selector list does not get.
      for (const kind of ['input', '[data-secret]', '[autocomplete]']) {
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
      marked = marked || build()

      if (!marked.size) {
        return none
      }

      const fields = inner ? (around.get(node) || none).slice() : []
      let up: Element | null = node

      for (let n = 0; up && n < reach; n++, up = above(up)) {
        for (const field of marked.get(up) || none) {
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
    isSecretControl,
    looksSecret,
    plant,
    repeats,
    search,
    siteOf,
    textOf,
    ties
  }
}
