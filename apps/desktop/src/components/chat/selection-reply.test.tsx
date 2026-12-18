// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const insertRefs = vi.hoisted(() => vi.fn())
const markActive = vi.hoisted(() => vi.fn())
const writeClipboard = vi.hoisted(() => vi.fn(async () => {}))

vi.mock('@/app/chat/composer/focus', () => ({
  markActiveComposer: markActive,
  requestComposerInsertRefs: insertRefs
}))

vi.mock('@/lib/clipboard', () => ({ writeClipboardText: writeClipboard }))

import { encodeQuote } from '@/lib/reply-quote'

import { SelectionReply } from './selection-reply'

const box = (top: number, bottom: number, left = 200, right = 400) => ({ bottom, height: bottom - top, left, right, top, width: right - left, x: left, y: top, toJSON: () => ({}) }) as DOMRect

const RECT = { bottom: 220, height: 20, left: 200, right: 400, top: 200, width: 200, x: 200, y: 200, toJSON: () => ({}) }

function Surface({ target = 'main' }: { target?: string }) {
  return (
    <div data-composer-target={target}>
      <div data-slot="aui_assistant-message-root">
        <p data-testid="reply">Jackson still has the softer opponent in the semifinal.</p>
      </div>
      <input data-testid="field" defaultValue="typed words" />
      <SelectionReply target={target} />
    </div>
  )
}

const select = (node: Node, start = 0, end = node.textContent?.length ?? 0) => {
  const range = window.document.createRange()

  range.setStart(node, start)
  range.setEnd(node, end)
  window.getSelection()?.removeAllRanges()
  window.getSelection()?.addRange(range)
}

const release = async () => {
  await act(async () => {
    window.document.dispatchEvent(new Event('pointerdown', { bubbles: true }))
    window.document.dispatchEvent(new Event('pointerup', { bubbles: true }))
    await new Promise(resolve => setTimeout(resolve, 30))
  })
}

beforeEach(() => {
  vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => window.setTimeout(() => cb(0), 0))
  Range.prototype.getBoundingClientRect = () => RECT as DOMRect
  Range.prototype.getClientRects = () => [RECT] as unknown as DOMRectList
})

afterEach(() => {
  cleanup()
  window.getSelection()?.removeAllRanges()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe('SelectionReply', () => {
  it('stays hidden until text in a message is selected', async () => {
    render(<Surface />)
    await release()

    expect(screen.queryByRole('toolbar')).toBeNull()
  })

  it('offers Reply and Copy text over a selection in a message', async () => {
    render(<Surface />)
    select(screen.getByTestId('reply').firstChild!, 0, 14)
    await release()

    expect(screen.getByRole('toolbar')).toBeTruthy()
    expect(screen.getByText('Reply')).toBeTruthy()
    expect(screen.getByText('Copy text')).toBeTruthy()
  })

  it('Reply sends the highlighted text to this surface’s composer as a quote, then dismisses', async () => {
    render(<Surface target="tile:abc" />)
    select(screen.getByTestId('reply').firstChild!, 0, 13)
    await release()

    await act(async () => screen.getByText('Reply').click())

    expect(markActive).toHaveBeenCalledWith('tile:abc')
    expect(insertRefs).toHaveBeenCalledWith([{ kind: 'quote', value: `\`${encodeQuote('Jackson still')}\`` }], { target: 'tile:abc' })
    expect(screen.queryByRole('toolbar')).toBeNull()
  })

  it('Copy text writes the plain selection to the clipboard', async () => {
    render(<Surface />)
    select(screen.getByTestId('reply').firstChild!, 0, 13)
    await release()

    await act(async () => screen.getByText('Copy text').click())

    expect(writeClipboard).toHaveBeenCalledWith('Jackson still')
    expect(screen.getByText('Copied')).toBeTruthy()
  })

  describe('keyboard', () => {
    const press = async (key: string, init: KeyboardEventInit = {}, on: EventTarget = window.document) =>
      act(async () => {
        on.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key, ...init }))
      })

    const open = async (target = 'main') => {
      render(<Surface target={target} />)
      select(screen.getByTestId('reply').firstChild!, 0, 13)
      await release()
    }

    it('R replies and C copies while the toolbar is showing, and the buttons say so', async () => {
      await open('tile:abc')
      expect(screen.getByText(/R$/, { selector: 'kbd' })).toBeTruthy()
      expect(screen.getByText(/C$/, { selector: 'kbd' })).toBeTruthy()

      await press('c')
      expect(writeClipboard).toHaveBeenCalledWith('Jackson still')

      await press('R')
      expect(insertRefs).toHaveBeenCalledWith([{ kind: 'quote', value: `\`${encodeQuote('Jackson still')}\`` }], { target: 'tile:abc' })
      expect(screen.queryByRole('toolbar')).toBeNull()
    })

    it('Option+R and Option+C work with the cursor in a text field (the composer keeps focus)', async () => {
      await open()
      const field = screen.getByTestId('field')

      field.focus()
      select(screen.getByTestId('reply').firstChild!, 0, 13)
      await release()
      expect(window.document.activeElement).toBe(field)
      await press('ç', { altKey: true, code: 'KeyC' }, field)
      expect(writeClipboard).toHaveBeenCalledWith('Jackson still')

      await press('®', { altKey: true, code: 'KeyR' }, field)
      expect(insertRefs).toHaveBeenCalledTimes(1)
    })

    it('does nothing without a toolbar', async () => {
      render(<Surface />)
      await press('r')
      await press('c')

      expect(insertRefs).not.toHaveBeenCalled()
      expect(writeClipboard).not.toHaveBeenCalled()
    })

    it('leaves Cmd and Ctrl alone (Cmd+C is the native copy) and other Option letters', async () => {
      await open()
      await press('c', { metaKey: true })
      await press('r', { ctrlKey: true })
      await press('x', { altKey: true, code: 'KeyX' })

      expect(insertRefs).not.toHaveBeenCalled()
      expect(writeClipboard).not.toHaveBeenCalled()
    })

    it('never steals bare letters while typing in a field', async () => {
      await open()
      const field = screen.getByTestId('field')

      field.focus()
      await press('r', {}, field)
      await press('c', {}, field)

      expect(insertRefs).not.toHaveBeenCalled()
      expect(writeClipboard).not.toHaveBeenCalled()
    })
  })

  it('ignores selections outside a message (a text field, page chrome)', async () => {
    render(<Surface />)
    const field = screen.getByTestId('field') as HTMLInputElement

    field.focus()
    field.setSelectionRange(0, 5)
    await release()

    expect(screen.queryByRole('toolbar')).toBeNull()
  })

  it('does not answer for a selection that lives in another chat surface', async () => {
    render(
      <>
        <Surface target="main" />
        <div data-composer-target="tile:other">
          <div data-slot="aui_user-message-root">
            <p data-testid="other">some other chat entirely</p>
          </div>
        </div>
      </>
    )
    select(screen.getByTestId('other').firstChild!, 0, 4)
    await release()

    expect(screen.queryByRole('toolbar')).toBeNull()
  })

  it('works on the user’s own messages too', async () => {
    render(
      <div data-composer-target="main">
        <div data-slot="aui_user-message-root">
          <p data-testid="mine">my own earlier question</p>
        </div>
        <SelectionReply target="main" />
      </div>
    )
    select(screen.getByTestId('mine').firstChild!, 0, 6)
    await release()

    expect(screen.getByRole('toolbar')).toBeTruthy()
  })

  describe('selections that straddle surfaces', () => {
    it('shows no toolbar when a drag starts in this tile and ends in another (both directions)', async () => {
      render(
        <>
          <Surface target="main" />
          <div data-composer-target="tile:other">
            <div data-slot="aui_user-message-root">
              <p data-testid="other">some other chat entirely</p>
            </div>
          </div>
        </>
      )
      const here = screen.getByTestId('reply').firstChild!
      const there = screen.getByTestId('other').firstChild!

      for (const [anchor, focus] of [
        [here, there],
        [there, here]
      ] as const) {
        window.getSelection()?.removeAllRanges()
        window.getSelection()?.setBaseAndExtent(anchor, 2, focus, 6)
        await release()

        expect(screen.queryByRole('toolbar')).toBeNull()
      }
    })
  })

  describe('placement', () => {
    it('hides when the selection has scrolled out of the transcript, and returns when it scrolls back', async () => {
      render(
        <div data-composer-target="main">
          <div data-testid="scroller" style={{ overflowY: 'auto' }}>
            <div data-slot="aui_assistant-message-root">
              <p data-testid="reply">Jackson still has the softer opponent in the semifinal.</p>
            </div>
          </div>
          <SelectionReply target="main" />
        </div>
      )
      const scroller = screen.getByTestId('scroller')

      scroller.getBoundingClientRect = () => box(100, 600, 0, 1000)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()
      expect(screen.getByRole('toolbar')).toBeTruthy()

      // Scrolled up past the transcript's top edge (under the header).
      Range.prototype.getClientRects = () => [box(20, 40)] as unknown as DOMRectList
      Range.prototype.getBoundingClientRect = () => box(20, 40)
      await act(async () => {
        window.dispatchEvent(new Event('scroll'))
        await new Promise(resolve => setTimeout(resolve, 30))
      })
      expect(screen.queryByRole('toolbar')).toBeNull()

      Range.prototype.getClientRects = () => [box(300, 320)] as unknown as DOMRectList
      Range.prototype.getBoundingClientRect = () => box(300, 320)
      await act(async () => {
        window.dispatchEvent(new Event('scroll'))
        await new Promise(resolve => setTimeout(resolve, 30))
      })
      expect(screen.getByRole('toolbar')).toBeTruthy()
    })

    it('keeps the toolbar inside the window for a selection taller than the window', async () => {
      Range.prototype.getBoundingClientRect = () => box(20, 820)
      Range.prototype.getClientRects = () => [box(20, 820)] as unknown as DOMRectList

      render(<Surface />)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()

      const top = parseFloat((screen.getByRole('toolbar') as HTMLElement).style.top)

      expect(top).toBeGreaterThanOrEqual(8)
      expect(top + 44).toBeLessThanOrEqual(window.innerHeight - 8)
    })

    it('anchors beside the end of the drag, not the middle of a multi-line selection', async () => {
      const lines = [box(100, 120, 100, 700), box(120, 140, 100, 300)]

      Range.prototype.getBoundingClientRect = () => box(100, 140, 100, 700)
      Range.prototype.getClientRects = () => lines as unknown as DOMRectList

      render(<Surface />)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()

      // Forward selection ends on the last line: centred on its 100–300 span.
      expect(parseFloat((screen.getByRole('toolbar') as HTMLElement).style.left)).toBe(200)
    })
  })

  describe('Escape', () => {
    it('stays dismissed through a scroll until the selection changes', async () => {
      render(<Surface />)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()
      expect(screen.getByRole('toolbar')).toBeTruthy()

      await act(async () => {
        window.document.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' }))
      })
      expect(screen.queryByRole('toolbar')).toBeNull()

      await act(async () => {
        window.dispatchEvent(new Event('scroll'))
        await new Promise(resolve => setTimeout(resolve, 30))
      })
      expect(screen.queryByRole('toolbar')).toBeNull()

      select(screen.getByTestId('reply').firstChild!, 0, 30)
      await release()
      expect(screen.getByRole('toolbar')).toBeTruthy()
    })
  })

  describe('Copy text', () => {
    it('copies the selection exactly as selected, indentation included', async () => {
      render(
        <div data-composer-target="main">
          <div data-slot="aui_assistant-message-root">
            <p data-testid="code">{'    indented();'}</p>
          </div>
          <SelectionReply target="main" />
        </div>
      )
      select(screen.getByTestId('code').firstChild!)
      await release()
      await act(async () => screen.getByText('Copy text').click())

      expect(writeClipboard).toHaveBeenCalledWith('    indented();')
    })

    it('an old Copied timer never clears a newer selection', async () => {
      render(<Surface />)
      const text = screen.getByTestId('reply').firstChild!

      select(text, 0, 14)
      await release()
      await act(async () => screen.getByText('Copy text').click())
      expect(screen.getByText('Copied')).toBeTruthy()

      select(text, 15, 40)
      await release()
      await act(async () => {
        await new Promise(resolve => setTimeout(resolve, 1000))
      })

      expect(window.getSelection()?.toString()).toBe(text.textContent!.slice(15, 40))
      expect(screen.getByRole('toolbar')).toBeTruthy()
    })

    it('a keyboard Select All during the Copied tick is not wiped by the old timer', async () => {
      render(<Surface />)
      const text = screen.getByTestId('reply').firstChild!

      select(text, 0, 14)
      await release()
      await act(async () => screen.getByText('Copy text').click())
      expect(screen.getByText('Copied')).toBeTruthy()

      // No pointer events: just the selection changing under the pending timer.
      select(text, 0, 40)
      await act(async () => {
        window.document.dispatchEvent(new Event('selectionchange'))
        await new Promise(resolve => setTimeout(resolve, 1000))
      })

      expect(window.getSelection()?.toString()).toBe(text.textContent!.slice(0, 40))
      expect(screen.getByRole('toolbar')).toBeTruthy()
    })

    it('the same words at a different place are a different selection too', async () => {
      render(
        <div data-composer-target="main">
          <div data-slot="aui_assistant-message-root">
            <p data-testid="twice">same words, same words</p>
          </div>
          <SelectionReply target="main" />
        </div>
      )
      const text = screen.getByTestId('twice').firstChild!

      select(text, 0, 10)
      await release()
      await act(async () => screen.getByText('Copy text').click())
      select(text, 12, 22)
      await act(async () => {
        window.document.dispatchEvent(new Event('selectionchange'))
        await new Promise(resolve => setTimeout(resolve, 1000))
      })

      expect(window.getSelection()?.toString()).toBe('same words')
    })

    it('Escape ends the pending Copied feedback', async () => {
      render(<Surface />)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()
      await act(async () => screen.getByText('Copy text').click())
      await act(async () => {
        window.document.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' }))
      })

      expect(screen.queryByText('Copied')).toBeNull()
      expect(screen.queryByRole('toolbar')).toBeNull()
    })

    it('does not claim Copied when nothing was selected any more', async () => {
      render(<Surface />)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()
      window.getSelection()?.removeAllRanges()
      await act(async () => screen.getByText('Copy text').click())

      expect(writeClipboard).not.toHaveBeenCalled()
      expect(screen.queryByText('Copied')).toBeNull()
    })

    it('shows a failure, not Copied, when the write is rejected', async () => {
      writeClipboard.mockRejectedValueOnce(new Error('denied'))
      render(<Surface />)
      select(screen.getByTestId('reply').firstChild!, 0, 14)
      await release()
      await act(async () => screen.getByText('Copy text').click())

      expect(screen.queryByText('Copied')).toBeNull()
      expect(screen.getByText('Copy failed')).toBeTruthy()
    })

    it('a slow write finishing after the selection moved on does not tick the new one', async () => {
      let finish: () => void = () => {}

      writeClipboard.mockImplementationOnce(() => new Promise<void>(resolve => (finish = resolve)))
      render(<Surface />)
      const text = screen.getByTestId('reply').firstChild!

      select(text, 0, 14)
      await release()
      await act(async () => screen.getByText('Copy text').click())

      select(text, 15, 40)
      await release()
      await act(async () => finish())

      expect(screen.queryByText('Copied')).toBeNull()
      expect(screen.getByRole('toolbar')).toBeTruthy()
    })
  })
})
