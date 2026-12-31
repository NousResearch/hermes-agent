// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { actInPage, type PreviewActHolder } from './act-in-page'

/** jsdom lays nothing out, so every rect is 0×0 and the engine's visibility
 *  check would reject the whole page. Give elements a plausible box, honouring
 *  an explicit width/height so a test can lay out a 1px one, and let
 *  `display: none` (which jsdom DOES compute) carry the hiding. */
function layOutTheDocument() {
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    const style = getComputedStyle(this)
    const width = style.display === 'none' ? 0 : parseFloat(style.width) || 40
    const height = style.display === 'none' ? 0 : parseFloat(style.height) || 40
    const left = parseFloat(style.left) || 0

    return { bottom: height, height, left, right: left + width, top: 0, width, x: left, y: 0 } as DOMRect
  })
}

function page(html: string): PreviewActHolder {
  document.body.innerHTML = html

  return {}
}

/** Take the inventory the agent would take before acting. */
function inventory(holder: PreviewActHolder) {
  return actInPage(document, holder, { kind: 'elements' })
}

beforeEach(() => {
  vi.restoreAllMocks()
  layOutTheDocument()
  Element.prototype.scrollIntoView = vi.fn()
  // jsdom has no hit-testing at all, so the engine skips the occlusion check
  // here by default. Tests that stand one in must not leak it into the next.
  delete (document as unknown as { elementFromPoint?: unknown }).elementFromPoint
})

describe('a selector whose control has left the page', () => {
  const part = (id: string, name: string) => {
    const host = document.getElementById(id)!
    const root = host.shadowRoot ?? host.attachShadow({ mode: 'open' })
    root.innerHTML = `<button id="save">${name}</button>`

    return { button: root.querySelector('button')!, host }
  }

  /** `#save` is told for one part, a twin comes up in another, the first goes; listed after each step. */
  const orphan = (holder: PreviewActHolder) => {
    const first = part('a', 'Save order')
    expect(inventory(holder).elements![0].selector).toBe('#save')
    const twin = part('b', 'Delete account')
    const clicked = vi.fn()
    twin.button.addEventListener('click', clicked)
    inventory(holder)
    first.host.remove()
    expect(inventory(holder).delta?.removed).toEqual(['btn-save-order'])

    return clicked
  }

  const shell = '<div id="a"></div><div id="b"></div>' + '<button>Other</button>'.repeat(8)

  it('is refused for its twin elsewhere until the agent is told it for that one', () => {
    const holder = page(shell)
    const clicked = orphan(holder)
    const refused = actInPage(document, holder, { kind: 'click', selector: '#save' })

    expect(refused.error).toContain('was listed for a control that has left the page')
    expect(refused.error).toContain('elements list')
    expect(clicked).not.toHaveBeenCalled()

    const listed = actInPage(document, holder, { full: true, kind: 'elements' }).elements!
    expect(listed.find(entry => entry.label === 'Delete account')?.selector).toBe('#save')
    expect(actInPage(document, holder, { kind: 'click', selector: '#save' }).success).toBe(true)
    expect(clicked).toHaveBeenCalledOnce()
  })

  it('is not remembered without limit', () => {
    const holder = page('<main></main>' + '<button>Other</button>'.repeat(300))

    for (let n = 0; n < 230; n++) {
      document.querySelector('main')!.innerHTML = `<button id="n${n}">Row ${n}</button>`
      inventory(holder)
    }

    expect(holder.gone!.length).toBe(200)
  })
})
