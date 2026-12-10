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
  /** `node`'s text, with the text of every secret control inside it left out. */
  textOf(node: Node): string
}

export function secretKit(): SecretKit {
  const secretName = /key|token|secret|password|auth|session|credential|one-time-code/

  const looksSecret = (value: string): boolean => secretName.test(value.toLowerCase())

  // Every trip into the page builds a fresh kit, and a show-password toggle
  // turns a box seen as a password into `type=text` holding the same contents.
  // So boxes seen as passwords are remembered on the page's own window.
  const local = new WeakSet<Element>()

  const passwordBoxes = (node: Element): WeakSet<Element> => {
    const view = node.ownerDocument ? node.ownerDocument.defaultView : null

    if (!view) {
      return local
    }

    const store = view as unknown as Record<symbol, WeakSet<Element> | undefined>
    const key = Symbol.for('hermes.preview.password-boxes')

    return store[key] || (store[key] = new WeakSet<Element>())
  }

  const isSecretControl = (node: Element): boolean => {
    const tag = node.tagName.toLowerCase()
    const type = (node.getAttribute('type') || '').toLowerCase()
    const seen = passwordBoxes(node)

    if (tag === 'input' && type === 'password') {
      seen.add(node)

      return true
    }

    if (
      seen.has(node) ||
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

  const textOf = (node: Node): string => {
    if (node.nodeType === 3) {
      return node.nodeValue || ''
    }

    if (node.nodeType === 1 && isSecretControl(node as Element)) {
      return ''
    }

    let out = ''

    for (let child = node.firstChild; child; child = child.nextSibling) {
      out += textOf(child)
    }

    return out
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
