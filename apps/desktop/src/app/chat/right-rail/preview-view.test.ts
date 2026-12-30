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
    const placed = placeView(text, look())

    expect(placed.visible_text).toBe('Twice\n\nshown  here')
    expect(text.slice(placed.visible_start, placed.visible_end)).toBe(placed.visible_text)
  })

  it('cuts one long text down to the lines on screen', () => {
    const lines = Array.from({ length: 300 }, (_, n) => `row${n}.`)
    layOut(`<pre data-y="-2000">${lines.join('\n')}</pre>`)

    const placed = placeView(lines.join('\n'), look())

    expect(placed.visible_text?.startsWith('row100.')).toBe(true)
    expect(placed.visible_text?.endsWith(`row${100 + Math.ceil(window.innerHeight / LINE) - 1}.`)).toBe(true)
  })

  it('leaves the text out when the whole page shows, and says nothing about text it cannot find', () => {
    layOut('<p data-y="0">Short page</p>')

    expect(placeView('Short page', look())).toEqual({ visible_end: 10, visible_start: 0 })
    expect(placeView('Something else', look())).toEqual({})
  })

  it('passes on a selection, but never one in a protected field or the label that repeats it', () => {
    layOut(
      '<p id="p">plain words</p><input id="note" value="free note"><input id="key" name="api_key" value="sk-made-up">' +
        '<label id="echo" for="pw">hunter2-made-up</label><input id="pw" type="password" value="hunter2-made-up">'
    )

    const select = (id: string) => {
      const range = document.createRange()
      range.selectNodeContents(document.getElementById(id)!)
      getSelection()!.removeAllRanges()
      getSelection()!.addRange(range)

      return look().selected
    }

    const inField = (id: string) => {
      const field = document.getElementById(id) as HTMLInputElement
      field.focus()
      field.setSelectionRange(0, 4)

      return look().selected
    }

    expect(select('p')).toBe('plain words')
    expect(select('echo')).toBe('')
    expect(inField('note')).toBe('free')
    expect(inField('key')).toBe('')
  })
})
