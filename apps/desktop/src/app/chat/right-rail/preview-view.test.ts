// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { placeView, type PreviewView, previewViewScript } from './preview-view'

const LINE = 20

/** jsdom lays nothing out. Every `data-y` element is one line tall at that
 *  height, and a text node is as tall as its own lines. */
function layOut(html: string) {
  document.body.innerHTML = html

  const topOf = (node: Node) => Number(node.parentElement?.closest('[data-y]')?.getAttribute('data-y') ?? 0)

  Range.prototype.getBoundingClientRect = function () {
    const text = this.startContainer.nodeValue ?? ''
    const lines = (upTo: number) => text.slice(0, upTo).split('\n').length - 1
    const top = topOf(this.startContainer) + lines(this.startOffset) * LINE
    const bottom = topOf(this.startContainer) + (lines(this.endOffset) + 1) * LINE

    return new DOMRect(0, top, 200, bottom - top)
  }
}

/** Run the way the guest runs it, with nothing in scope but the page. */
const look = () => new Function('return ' + previewViewScript())() as PreviewView

const place = (text: string) => placeView(text, 0, text.length, look())

describe('what the user is looking at', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    document.body.replaceChildren()
  })

  it('reports the part scrolled into view, not what a sticky header stretches it to', () => {
    layOut(
      '<p data-y="0" style="position:fixed">Menu</p><p data-y="-900">Gone Twice</p><p data-y="100">Twice</p>' +
        '<p data-y="140">shown here</p><p data-y="5000">Below Twice</p>'
    )

    const text = 'MENU\n\nGone Twice\n\nTwice\n\nshown  here\n\nBelow Twice'
    const placed = place(text)

    expect(placed.visible_text).toBe('Twice\n\nshown  here')
    expect(text.slice(placed.visible_start, placed.visible_end)).toBe(placed.visible_text)
  })

  it('cuts one long text down to the lines on screen', () => {
    const lines = Array.from({ length: 300 }, (_, n) => `row${n}.`)
    layOut(`<pre data-y="-2000">${lines.join('\n')}</pre>`)

    const placed = place(lines.join('\n'))

    expect(placed.visible_text?.startsWith('row100.')).toBe(true)
    expect(placed.visible_text?.endsWith(`row${100 + Math.ceil(window.innerHeight / LINE) - 1}.`)).toBe(true)
  })

  it('leaves the text out when the whole page shows, and says nothing about text it cannot find', () => {
    layOut('<p data-y="0">Short page</p>')

    expect(place('Short page')).toEqual({ visible_end: 10, visible_start: 0 })
    expect(place('Something else')).toEqual({})
  })

  it('passes on selected page text, but not the same letters from a place the page text leaves out', () => {
    layOut(
      '<p id="p">Amber is a colour</p><p>Do not share this with anyone.</p><p>Your code: <b id="code" data-secret><i id="half">Amber</i><i>Sample342</i></b></p>' +
        '<p id="last">and it expires</p><input id="note" value="Amber">'
    )

    // As a page read answers once the protected element is left out.
    const text = 'Amber is a colour\n\nDo not share this with anyone.\n\nYour code:\n\nand it expires'

    const select = (from: string, to = from) => {
      const range = document.createRange()
      range.setStart(document.getElementById(from)!, 0)
      range.setEndAfter(document.getElementById(to)!.lastChild!)
      getSelection()!.removeAllRanges()
      getSelection()!.addRange(range)

      return place(text).selected_text
    }

    expect(select('p')).toBe('Amber is a colour')
    expect(['code', 'half'].map(id => select(id))).toEqual([undefined, undefined])
    expect(select('last')).toBe('and it expires')
    expect(select('p', 'last')).toBeUndefined()

    getSelection()!.removeAllRanges()
    const field = document.getElementById('note') as HTMLInputElement
    field.focus()
    field.select()

    expect(place(text).selected_text).toBeUndefined()
  })

  it('does not call text on screen that the component around it clips away', () => {
    layOut('<p data-y="0">Around</p><x-box><p data-y="40">Clipped</p></x-box><p data-y="80">Below</p>')
    document.querySelector('x-box')!.attachShadow({ mode: 'open' }).innerHTML =
      '<div style="overflow-x:hidden;overflow-y:hidden"><slot></slot></div>'

    expect(look().shown.pieces.join()).not.toContain('Clipped')
  })

  it('still says what is on screen when the selection is inside a component', () => {
    layOut('<p data-y="0">Around</p><x-box></x-box><p data-y="5000">Below</p>')
    const root = document.querySelector('x-box')!.attachShadow({ mode: 'open' })
    root.innerHTML = '<p>Inner words</p>'
    const range = document.createRange()
    range.selectNodeContents(root.firstChild!)
    vi.spyOn(window, 'getSelection').mockReturnValue({
      getRangeAt: () => range,
      isCollapsed: false,
      rangeCount: 1
    } as unknown as Selection)

    expect(place('Around\n\nBelow')).toMatchObject({ visible_text: 'Around' })
  })

  it('reports text a component draws as on screen, and as selected, by what the page text tells of it', () => {
    layOut('<p data-y="0">Shop</p><x-box></x-box>')
    const root = document.querySelector('x-box')!.attachShadow({ mode: 'open' })
    root.innerHTML =
      '<p data-y="-900">Above it</p><p data-y="40" id="t">Terms of the offer</p><p data-y="60" data-secret>s3cret words here</p>'
    const range = document.createRange()
    range.selectNodeContents(root.getElementById('t')!)
    const selection = { getRangeAt: () => range, isCollapsed: false, rangeCount: 1 }
    Object.assign(root, { getSelection: () => selection })

    // As a page read answers: components after the page, the marked part left out.
    const text = 'Shop\n\nAbove it\n\nTerms of the offer'

    expect(place(text)).toMatchObject({ selected_text: 'Terms of the offer', visible_text: 'Terms of the offer' })

    range.selectNodeContents(root.lastChild!)
    expect(place(text).selected_text).toBeUndefined()
  })

  it('still places the visible part when the page text leaves some of it out', () => {
    layOut('<p data-y="0">First line</p><p data-y="40" data-secret>s3cret</p><p data-y="80">Last line</p>')

    expect(place('First line\n\nLast line\n\nmore').visible_text).toBe('First line\n\nLast line')
  })

  it('gives offsets only for what lies outside the returned text', () => {
    layOut('<p data-y="-900">Far above</p><p data-y="0" id="here">Shown and selected</p>')
    getSelection()!.selectAllChildren(document.getElementById('here')!)
    const text = 'Far above\n\nShown and selected'

    expect(placeView(text, 0, 9, look())).toEqual({ visible_end: 29, visible_start: 11 })
    expect(placeView(text, 9, 29, look()).selected_text).toBe('Shown and selected')
  })
})
