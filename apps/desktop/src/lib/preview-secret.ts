/**
 * SECRET-SHAPED — the one rule for which parts of a preview page must never be
 * read back to the host: a password box, a hidden input, a field whose name,
 * id or autocomplete says key/token/secret, a node marked `data-secret`.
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
  /** A form control or node whose contents must never leave the page. */
  isSecretControl(node: Element): boolean
  /** Does a name, id, or autocomplete token read like a credential? */
  looksSecret(value: string): boolean
}

export function secretKit(): SecretKit {
  const secretName = /key|token|secret|password|auth|session|credential/

  const looksSecret = (value: string): boolean => secretName.test(value.toLowerCase())

  const isSecretControl = (node: Element): boolean => {
    const tag = node.tagName.toLowerCase()
    const type = (node.getAttribute('type') || '').toLowerCase()

    if (tag === 'input' && (type === 'password' || type === 'hidden')) {
      return true
    }

    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      return (
        looksSecret(node.getAttribute('name') || '') ||
        looksSecret(node.id || '') ||
        looksSecret(node.getAttribute('autocomplete') || '')
      )
    }

    return node.hasAttribute('data-secret')
  }

  return { isSecretControl, looksSecret }
}
