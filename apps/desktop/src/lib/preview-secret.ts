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

export interface SecretKit {
  /** Does `text` contain what secret control `node` currently holds? A page
   *  can mirror what was typed into the control's own attributes. */
  echoes(node: Element, text: string): boolean
  /** A form control or node whose contents must never leave the page. */
  isSecretControl(node: Element): boolean
  /** Does a name, id, or autocomplete token read like a credential? */
  looksSecret(value: string): boolean
  /** `node`'s text, with the text of every secret control inside it left out,
   *  and none at all when `node` sits inside one. Bounded: `whole` is false
   *  when the walk stopped before the end of a very large subtree. */
  textOf(node: Node): { text: string; whole: boolean }
}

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

  const isSecretControl = (node: Element): boolean => {
    const tag = node.tagName.toLowerCase()
    const type = (node.getAttribute('type') || '').toLowerCase()
    const seen = passwordBoxes(node)

    if (tag === 'input' && type === 'password') {
      add.call(seen, node)

      return true
    }

    if (
      has.call(seen, node) ||
      (tag === 'input' && type === 'hidden') ||
      node.hasAttribute('data-secret') ||
      looksSecret(node.getAttribute('autocomplete') || '')
    ) {
      return true
    }

    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      return looksSecret(node.getAttribute('name') || '') || looksSecret(node.id || '')
    }

    return false
  }

  // The walk stops after a fixed number of nodes, so a huge subtree costs
  // about what reading its `textContent` did. A cut-short text is flagged: it
  // can hold part of a mirrored value that the whole text would give away.
  const textOf = (node: Node): { text: string; whole: boolean } => {
    for (let up = node.parentElement; up; up = up.parentElement) {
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

      let next: Node | null = secret ? null : at.firstChild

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

  const echoes = (node: Element, text: string): boolean => {
    if (!isSecretControl(node)) {
      return false
    }

    const held = (node as HTMLInputElement).value
    const current = flat(typeof held === 'string' ? held : node.textContent || '')

    return !!current && flat(text).indexOf(current) !== -1
  }

  return { echoes, isSecretControl, looksSecret, textOf }
}
