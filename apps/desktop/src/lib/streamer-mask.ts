import './streamer-mask.css'

import { privateTextSpans } from './browser-client-log-redaction'

const HIGHLIGHT = 'hermes-streamer-mask'

// Text is matched per block, so an address split across inline elements still matches as one.
// A code editor's lines are one block: a private key spans several of them.
const BLOCK =
  ':is(p,li,td,th,pre,h1,h2,h3,h4,h5,h6,dt,dd,button,label,div,section,body,[data-streamer-private]):not(.cm-content *)'
// Elements that start a new line with no newline in the text: "key<br>sk-…" is two words.
const LINE = 'br,.cm-line,[data-find-row]'
const FIELD = 'input,textarea'

/**
 * Paint over private text anywhere in this document until the returned function runs.
 * Ranges in a CSS highlight need no change to the components that render the text, and the
 * observer runs before the next paint, so new text is never shown first.
 */
export function startStreamerMask(): () => void {
  const root = document.documentElement
  const mask = typeof Highlight === 'function' && CSS.highlights ? new Highlight() : null
  const byBlock = new WeakMap<Element, Range[]>()

  const scanBlock = (block: Element) => {
    if (!mask) {
      return
    }

    byBlock.get(block)?.forEach(range => mask.delete(range))
    byBlock.delete(block)

    // Nested blocks are scanned on their own.
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT, node =>
      node instanceof Text
        ? NodeFilter.FILTER_ACCEPT
        : (node as Element).matches(BLOCK)
          ? NodeFilter.FILTER_REJECT
          : (node as Element).matches(LINE)
            ? NodeFilter.FILTER_ACCEPT
            : NodeFilter.FILTER_SKIP
    )

    const nodes: { node: Text; start: number }[] = []
    let text = ''

    while (walker.nextNode()) {
      const node = walker.currentNode

      if (node instanceof Text) {
        nodes.push({ node, start: text.length })
        text += node.data
      } else {
        text += '\n'
      }
    }

    if (!nodes.length) {
      return
    }

    const spans = block.hasAttribute('data-streamer-private') ? [[0, text.length] as const] : privateTextSpans(text)

    const ranges = spans.map(([start, end]) => {
      const range = document.createRange()
      const from = nodes.findLast(entry => entry.start <= start)!
      const to = nodes.findLast(entry => entry.start < end)!

      range.setStart(from.node, start - from.start)
      range.setEnd(to.node, Math.min(end - to.start, to.node.length))
      mask.add(range)

      return range
    })

    if (ranges.length) {
      byBlock.set(block, ranges)
    }
  }

  const scanField = (field: Element) => {
    const { value } = field as HTMLInputElement
    field.toggleAttribute('data-streamer-match', privateTextSpans(value).length > 0)
  }

  const scanTree = (element: Element) => {
    const block = element.closest(BLOCK)

    if (block) {
      scanBlock(block)
    }

    element.querySelectorAll(BLOCK).forEach(scanBlock)
    element.querySelectorAll(FIELD).forEach(scanField)

    if (element.matches(FIELD)) {
      scanField(element)
    }
  }

  const observer = new MutationObserver(records => {
    const blocks = new Set<Element>()
    let removed = false

    for (const { addedNodes, removedNodes, target, type } of records) {
      const element = target instanceof Element ? target : target.parentElement

      // A textarea's new value arrives as changed child text. Other elements (<progress>) have a `value` too.
      if (element?.matches(FIELD)) {
        scanField(element)
      }

      if (type === 'attributes') {
        continue
      }

      removed ||= removedNodes.length > 0
      const block = element?.closest(BLOCK)

      if (block) {
        blocks.add(block)
      }

      addedNodes.forEach(node => node instanceof Element && node.isConnected && scanTree(node))
    }

    blocks.forEach(scanBlock)

    if (removed) {
      mask?.forEach(range => range.collapsed && mask.delete(range))
    }
  })

  const onInput = ({ target }: Event) => target instanceof Element && target.matches(FIELD) && scanField(target)

  root.toggleAttribute('data-streamer-mode', true)

  if (mask) {
    // Above the search and text-effect highlights, which set a text color of their own.
    mask.priority = 1000
    CSS.highlights.set(HIGHLIGHT, mask)
  }

  scanTree(document.body)
  observer.observe(document.body, {
    // React mirrors a controlled input's value into this attribute.
    attributeFilter: ['value'],
    characterData: true,
    childList: true,
    subtree: true
  })
  document.addEventListener('input', onInput, true)

  return () => {
    observer.disconnect()
    document.removeEventListener('input', onInput, true)
    CSS.highlights?.delete(HIGHLIGHT)
    root.removeAttribute('data-streamer-mode')
  }
}
