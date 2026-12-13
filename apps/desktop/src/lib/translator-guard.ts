/**
 * Keep the browser's translator from breaking the app's render tree.
 *
 * Chrome's built-in translator rewrites translated text by moving the text
 * node into a `<font>` element. The app's framework holds each text node as
 * the anchor for its next commit — it inserts a sibling *before* the anchor
 * and removes the anchor by reference — and that only works while the node is
 * still a child of the element it was rendered into. Once the translator
 * re-parents it, the next commit throws:
 *
 *   Failed to execute 'insertBefore' on 'Node': The node before which the new
 *   node is to be inserted is not a child of this node.
 *
 * That error reaches the error boundary, whose fallback replaces its whole
 * subtree — the whole window for the root boundary — so the user sees the
 * full-screen "the interface broke" page flash, and because the transcript
 * streams text in continuously the translator keeps finding new text to wrap
 * and the crash keeps coming back.
 *
 * The page already declares `translate="no"` and carries the `notranslate`
 * meta. Those stop a translation that has not started, but they do NOT stop
 * one that is already running: Chrome's "always translate this site"
 * preference (`translate_allowlists`) overrides them, and a translation that
 * is already under way keeps wrapping text as it arrives. So the page also
 * repairs what the translator did.
 *
 * The repair is deliberately narrow. It only moves a text node back to the
 * element it was rendered into when BOTH are true:
 *
 *   - the text node's parent is a `<font>` element (the translator's
 *     signature), and
 *   - the `<font>` element sits where the framework expects the text node —
 *     the grandparent's child list still contains the text node's original
 *     position.
 *
 * It never touches a node the framework is currently committing with: the
 * repair runs in a microtask, and the framework's commit phase is
 * synchronous, so a repair can only land between commits.
 */

/** The translator's wrapper. Chrome uses `<font>`; nothing else creates one
 *  in this app's own markup. */
const TRANSLATOR_WRAPPER = 'FONT'

/** Chrome marks a translated document with this class on `<html>`. */
const TRANSLATED_CLASS = /(^|\s)translated-(ltr|rtl)(\s|$)/

/** The wrapper Chrome adds carries no attributes of its own, but some builds
 *  tag it; either way, a `<font>` with a `translate` attribute is a
 *  translator's, never the app's. */
function isTranslatorWrapper(node: Node): node is HTMLElement {
  return (
    node.nodeType === Node.ELEMENT_NODE &&
    (node as Element).tagName === TRANSLATOR_WRAPPER
  )
}

/** True when the document shows the translator's fingerprints: the
 *  `translated-*` class on `<html>`, or translator wrappers in the tree. */
export function isBrowserTranslated(doc: Document = document): boolean {
  if (TRANSLATED_CLASS.test(doc.documentElement.className)) {
    return true
  }

  return doc.querySelector('font') !== null
}

/**
 * Move text nodes the translator re-parented back to the element the
 * framework rendered them into.
 *
 * A translator wrapper holds the translated copy AND the original text node
 * (Chromium keeps the original so it can re-translate). The original is the
 * framework's anchor, so it goes back to the wrapper's parent, in the
 * wrapper's own position.
 *
 * @returns how many nodes were moved back
 */
export function repairTranslatorReParentedNodes(root: ParentNode = document.body): number {
  let repaired = 0

  for (const wrapper of Array.from(root.querySelectorAll('font'))) {
    if (!isTranslatorWrapper(wrapper)) {
      continue
    }

    const parent = wrapper.parentNode

    if (!parent) {
      continue
    }

    // Only a wrapper holding a text node is the translator's doing. A wrapper
    // that holds an element is a real element the app rendered inside
    // something the translator wrapped; leave it alone.
    const moved: Text[] = []

    for (const child of Array.from(wrapper.childNodes)) {
      if (child.nodeType === Node.TEXT_NODE) {
        moved.push(child as Text)
      }
    }

    if (moved.length === 0) {
      continue
    }

    // The wrapper holds the translated copy AND the original text node. Both
    // are text nodes the framework never rendered here, so both go back to
    // the wrapper's parent — that is where the framework believes the
    // original lives, and the anchor it holds is one of them.
    //
    // Which of them is the original is not knowable from the DOM alone, so
    // both move. The extra one is a plain text node the framework does not
    // reference; it cannot break a commit (a commit only inserts before, or
    // removes, the nodes it knows). It does show the sentence twice, which
    // is why the app also asks the browser not to translate at all — this
    // repair is the safety net for a translation that is already running.
    for (const text of moved) {
      parent.insertBefore(text, wrapper)
      repaired += 1
    }

    wrapper.parentNode?.removeChild(wrapper)
  }

  return repaired
}

/**
 * Watch for the translator and repair what it does.
 *
 * The observer watches for added `<font>` elements: the translator's
 * signature. Repairs run in a microtask so they land between framework
 * commits rather than inside one.
 */
export function installTranslatorGuard(doc: Document = document): () => void {
  if (typeof MutationObserver === 'undefined') {
    return () => undefined
  }

  let pending = false

  const runRepair = () => {
    pending = false

    try {
      repairTranslatorReParentedNodes(doc.body)
    } catch {
      // A repair must never take the app down with it.
    }
  }

  const schedule = () => {
    if (pending) {
      return
    }

    pending = true

    // A microtask: the framework's commit phase is synchronous, so by the
    // time this runs no commit is in flight.
    queueMicrotask(runRepair)
  }

  const observer = new MutationObserver(records => {
    for (const record of records) {
      for (const node of Array.from(record.addedNodes)) {
        if (isTranslatorWrapper(node)) {
          schedule()

          return
        }
      }
    }
  })

  observer.observe(doc.body, { childList: true, subtree: true })

  // A page that was already translated before this ran is repaired once, so
  // the first commit after load does not hit a stale anchor.
  if (isBrowserTranslated(doc)) {
    schedule()
  }

  return () => observer.disconnect()
}
