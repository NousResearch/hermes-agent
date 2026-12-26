// @vitest-environment jsdom
import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { WorkFoldAnchor } from './work-fold-anchor'

function mount() {
  const el = globalThis.document.createElement('div')
  const reader = { current: (): HTMLElement | null => el }
  const tree = (running: boolean, folded: boolean, session = 'one') => (
    <>
      <WorkFoldAnchor reader={reader} running={running} session={session} />
      <div data-slot="aui_response-group">
        {folded && <div data-slot="aui_turn-work-summary" />}
        <div data-reply-content="">Answer</div>
      </div>
    </>
  )
  const { rerender } = render(tree(true, false), { container: el })
  el.scrollTop = 500
  el.getBoundingClientRect = () => new DOMRect(0, 0, 800, 600)
  const answer = el.querySelector('[data-reply-content]')!
  answer.getBoundingClientRect = () =>
    new DOMRect(0, el.querySelector('[data-slot="aui_turn-work-summary"]') ? 158 : 200, 600, 200)

  return { el, reader, update: (...args: Parameters<typeof tree>) => rerender(tree(...args)) }
}

describe('automatic work fold', () => {
  it('holds the visible answer only on completion, not when the reader toggles the fold', () => {
    const { el, update } = mount()
    update(false, true)
    expect(el.scrollTop).toBe(458)
    update(false, false)
    update(false, true)
    expect(el.scrollTop).toBe(458)
  })

  it('does not compensate a different chat or an unheld reader', () => {
    const { el, update, reader } = mount()
    update(false, true, 'two')
    expect(el.scrollTop).toBe(500)
    update(true, false)
    reader.current = () => null
    update(false, true)
    expect(el.scrollTop).toBe(500)
  })
})
