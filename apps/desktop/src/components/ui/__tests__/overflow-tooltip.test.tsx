import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { OverflowTip, RootTooltipProvider, Tip } from '@/components/ui/tooltip'

const TITLE = 'A session title that is definitely wider than its row'

afterEach(cleanup)

function Harness({ hoverable, label }: { hoverable?: boolean; label?: string }) {
  return (
    <button data-testid="row">
      <OverflowTip hoverable={hoverable} label={label}>
        <span data-testid="title">{TITLE}</span>
      </OverflowTip>
    </button>
  )
}

/** jsdom has no layout; model the measured box directly. */
function measure(
  el: HTMLElement,
  box: { clientHeight?: number; clientWidth: number; scrollHeight?: number; scrollWidth: number }
) {
  Object.defineProperty(el, 'clientWidth', { configurable: true, value: box.clientWidth })
  Object.defineProperty(el, 'scrollWidth', { configurable: true, value: box.scrollWidth })
  Object.defineProperty(el, 'clientHeight', { configurable: true, value: box.clientHeight ?? 20 })
  Object.defineProperty(el, 'scrollHeight', { configurable: true, value: box.scrollHeight ?? 20 })
}

/** jsdom returns `false` for `:focus-visible` unconditionally, so each test
 *  states the focus ring Chromium would have painted. */
function stubFocusVisible(el: Element, visible: boolean) {
  const native = el.matches.bind(el)

  Object.defineProperty(el, 'matches', {
    configurable: true,
    value: (selector: string) => (selector === ':focus-visible' ? visible : native(selector))
  })
}

describe('OverflowTip keyboard focus', () => {
  it('opens immediately when a keyboard focus ring reaches the row', () => {
    render(<Harness label={TITLE} />)

    const title = screen.getByTestId('title')
    const row = screen.getByTestId('row')

    measure(title, { clientWidth: 120, scrollWidth: 420 })
    stubFocusVisible(row, true)
    fireEvent.keyDown(title, { key: 'Tab' })

    act(() => row.focus())

    expect(screen.getByRole('tooltip').textContent).toContain(TITLE)
  })

  it('stays closed on a programmatic focus that paints no focus ring', () => {
    render(<Harness label={TITLE} />)

    const title = screen.getByTestId('title')
    const row = screen.getByTestId('row')

    measure(title, { clientWidth: 120, scrollWidth: 420 })
    stubFocusVisible(row, false)
    fireEvent.keyDown(title, { key: 'Tab' })

    act(() => row.focus())

    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('still binds the row after the label arrives late', () => {
    const { rerender } = render(<Harness label={undefined} />)

    rerender(<Harness label={TITLE} />)

    const title = screen.getByTestId('title')
    const row = screen.getByTestId('row')

    measure(title, { clientWidth: 120, scrollWidth: 420 })
    stubFocusVisible(row, true)
    fireEvent.keyDown(title, { key: 'Tab' })

    act(() => row.focus())

    expect(screen.getByRole('tooltip').textContent).toContain(TITLE)
  })
})

describe('OverflowTip truncation on both axes', () => {
  it('opens when a vertical rail clips the title instead of its width', () => {
    render(<Harness label={TITLE} />)

    const title = screen.getByTestId('title')
    const row = screen.getByTestId('row')

    measure(title, { clientHeight: 20, clientWidth: 120, scrollHeight: 64, scrollWidth: 120 })
    stubFocusVisible(row, true)
    fireEvent.keyDown(title, { key: 'Tab' })

    act(() => row.focus())

    expect(screen.getByRole('tooltip').textContent).toContain(TITLE)
  })

  it('dismisses an open tip when the pointer leaves the document', () => {
    render(<Harness label={TITLE} />)

    const title = screen.getByTestId('title')
    const row = screen.getByTestId('row')

    measure(title, { clientWidth: 120, scrollWidth: 420 })
    stubFocusVisible(row, true)
    fireEvent.keyDown(title, { key: 'Tab' })

    act(() => row.focus())
    expect(screen.getByRole('tooltip')).toBeTruthy()

    act(() => void fireEvent.pointerLeave(window.document.documentElement))

    expect(screen.queryByRole('tooltip')).toBeNull()
  })
})

describe('OverflowTip dismissal', () => {
  /** Opens the tip the fast, deterministic way: keyboard focus on the row. */
  function openTip() {
    const title = screen.getByTestId('title')
    const row = screen.getByTestId('row')

    measure(title, { clientWidth: 120, scrollWidth: 420 })
    stubFocusVisible(row, true)
    fireEvent.keyDown(title, { key: 'Tab' })

    act(() => row.focus())
    expect(screen.getByRole('tooltip')).toBeTruthy()

    return title
  }

  it('closes on Escape', () => {
    render(<Harness label={TITLE} />)
    openTip()

    act(() => void fireEvent.keyDown(window.document.body, { code: 'Escape', key: 'Escape' }))

    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('closes when the pointer leaves a non-hoverable tab label', () => {
    render(<Harness hoverable={false} label={TITLE} />)

    const title = openTip()

    act(() => void fireEvent.pointerLeave(title))

    expect(screen.queryByRole('tooltip')).toBeNull()
  })
})

describe('OverflowTip and the shared warm window', () => {
  it('leaves the page cold: a plain Tip hovered after the cooldown still waits its delay', async () => {
    render(
      <RootTooltipProvider>
        <Harness label={TITLE} />
        <Tip label="Plain">
          <button type="button">Plain</button>
        </Tip>
      </RootTooltipProvider>
    )

    // A title that fits never opens its tip, the common case for a sidebar row.
    const title = screen.getByTestId('title')
    measure(title, { clientWidth: 420, scrollWidth: 420 })
    fireEvent.pointerEnter(title)
    fireEvent.pointerMove(title, { pointerType: 'mouse' })
    await new Promise(resolve => setTimeout(resolve, 50))
    fireEvent.pointerLeave(title)

    // Well past the 300ms cooldown: the page must be cold again.
    await new Promise(resolve => setTimeout(resolve, 400))
    fireEvent.pointerMove(screen.getByRole('button', { name: 'Plain' }), { pointerType: 'mouse' })

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect((await screen.findByRole('tooltip')).textContent).toContain('Plain')
  })

  it('leaves the page cold after keyboard focus on a directly focusable trigger that fits', async () => {
    render(
      <RootTooltipProvider>
        <OverflowTip label={TITLE}>
          <button data-testid="tab" type="button">
            {TITLE}
          </button>
        </OverflowTip>
        <Tip label="Plain">
          <button type="button">Plain</button>
        </Tip>
      </RootTooltipProvider>
    )

    const tab = screen.getByTestId('tab')
    measure(tab, { clientWidth: 420, scrollWidth: 420 })
    stubFocusVisible(tab, true)
    fireEvent.keyDown(tab, { key: 'Tab' })
    act(() => tab.focus())

    expect(screen.queryByRole('tooltip')).toBeNull()

    act(() => tab.blur())
    // Well past the 300ms cooldown: the page must be cold again.
    await new Promise(resolve => setTimeout(resolve, 400))
    fireEvent.pointerMove(screen.getByRole('button', { name: 'Plain' }), { pointerType: 'mouse' })

    expect(screen.queryByRole('tooltip')).toBeNull()
    expect((await screen.findByRole('tooltip')).textContent).toContain('Plain')
  })

  describe('after the tip really opened from a hover', () => {
    const wait = (ms: number) => act(() => new Promise<void>(resolve => setTimeout(resolve, ms)))

    /** Rests the pointer on a truncated title until its own 350ms delay opens the tip. */
    async function openByHover() {
      render(
        <RootTooltipProvider>
          <Harness label={TITLE} />
          <Tip label="Plain">
            <button type="button">Plain</button>
          </Tip>
        </RootTooltipProvider>
      )

      const title = screen.getByTestId('title')
      measure(title, { clientWidth: 120, scrollWidth: 420 })
      fireEvent.pointerEnter(title, { pointerType: 'mouse' })
      fireEvent.pointerMove(title, { pointerType: 'mouse' })
      await wait(250)
      expect(title.dataset.state).toBe('closed')
      await wait(200)
      expect(title.dataset.state).not.toBe('closed')

      return title
    }

    function hoverPlain() {
      const plain = screen.getByRole('button', { name: 'Plain' })
      fireEvent.pointerMove(plain, { pointerType: 'mouse' })

      return plain.dataset.state
    }

    function leave(title: HTMLElement) {
      fireEvent.pointerLeave(title, { pointerType: 'mouse' })
      // The bubble is hoverable: it closes once the pointer is clear of the path to it.
      fireEvent.pointerMove(window.document.body, { clientX: 900, clientY: 900 })
    }

    it('warms the page: a neighbour hovered inside the cooldown opens instantly', async () => {
      leave(await openByHover())
      await wait(100)

      expect(hoverPlain()).toBe('instant-open')
    })

    it('cools the page again: a neighbour hovered after the cooldown waits its delay', async () => {
      leave(await openByHover())
      await wait(400)

      expect(hoverPlain()).toBe('closed')
    })

    it.each([
      ['the window loses focus', () => fireEvent.blur(window)],
      ['the pointer leaves the window', () => fireEvent.pointerLeave(window.document.documentElement)],
      ['the row loses focus', () => fireEvent.blur(screen.getByTestId('row'))]
    ])('cools the page when %s with the tip open', async (_name, dismiss) => {
      const title = await openByHover()

      act(() => void dismiss())
      expect(title.dataset.state).toBe('closed')
      await wait(400)

      expect(hoverPlain()).toBe('closed')
    })

    it('stays cold on a warm page when a truncated title is only brushed past', async () => {
      const title = await openByHover()
      leave(title)
      await wait(100)

      // Warm now, so Radix would open instantly; the title still waits its own delay.
      fireEvent.pointerEnter(title, { pointerType: 'mouse' })
      fireEvent.pointerMove(title, { pointerType: 'mouse' })
      expect(title.dataset.state).toBe('closed')
      leave(title)
      await wait(400)

      expect(hoverPlain()).toBe('closed')
    })
  })

  // Radix drops a hover it thinks it already handled, or one that starts inside another tip's grace
  // area. Our delay fires once per hover, so a dropped open would leave the title without its tip.
  it.each([
    [
      'the pointer is still in the grace area of the tip it left',
      (first: HTMLElement) => fireEvent.pointerLeave(first, { clientX: 0, clientY: 0, pointerType: 'mouse' }),
      'second'
    ],
    ['the last hover ended without a pointerleave', () => fireEvent.blur(window), 'first'],
    [
      'the last press was cancelled, so no pointerup came',
      (first: HTMLElement) => {
        fireEvent.pointerDown(first, { pointerType: 'mouse' })
        fireEvent.pointerCancel(first, { pointerType: 'mouse' })
        fireEvent.pointerLeave(first, { clientX: 900, clientY: 900, pointerType: 'mouse' })
      },
      'first'
    ]
  ])('opens on the next hover when %s', async (_name, endFirstHover, next) => {
    const wait = (ms: number) => act(() => new Promise<void>(resolve => setTimeout(resolve, ms)))

    render(
      <RootTooltipProvider>
        {['first', 'second'].map(id => (
          <OverflowTip key={id} label={`${TITLE} ${id}`}>
            <span data-testid={id}>{TITLE}</span>
          </OverflowTip>
        ))}
      </RootTooltipProvider>
    )

    const hover = async (id: string) => {
      const title = screen.getByTestId(id)
      measure(title, { clientWidth: 120, scrollWidth: 420 })
      fireEvent.pointerEnter(title, { clientX: 3, clientY: 0, pointerType: 'mouse' })
      fireEvent.pointerMove(title, { clientX: 3, clientY: 0, pointerType: 'mouse' })
      await wait(450)

      return title
    }

    const first = await hover('first')
    expect(first.dataset.state).not.toBe('closed')
    act(() => void endFirstHover(first))

    expect((await hover(next)).dataset.state).not.toBe('closed')
    expect(window.document.querySelectorAll('[data-slot="tooltip-content"]')).toHaveLength(1)
  })
})
