// @vitest-environment jsdom
import './portal-sidebar.css'

import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PortalDisclosure } from './portal-disclosure'
import { useAgentOutline, useCaretFlip, useCountFade } from './portal-sidebar-motion'
import { FakeAnimations } from './test-fake-animations'

const fake = new FakeAnimations()
const originalAnimate = Object.getOwnPropertyDescriptor(Element.prototype, 'animate')
const originalRect = Element.prototype.getBoundingClientRect
const originalScrollHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollHeight')

beforeEach(() => {
  fake.calls.length = 0
  Element.prototype.getBoundingClientRect = () =>
    ({ bottom: 120, height: 120, left: 0, right: 240, top: 0, width: 240, x: 0, y: 0 }) as DOMRect
  Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { configurable: true, get: () => 120 })
  fake.install()
})

afterEach(() => {
  cleanup()

  if (originalAnimate) {
    Object.defineProperty(Element.prototype, 'animate', originalAnimate)
  } else {
    Reflect.deleteProperty(Element.prototype, 'animate')
  }

  Element.prototype.getBoundingClientRect = originalRect

  if (originalScrollHeight) {
    Object.defineProperty(HTMLElement.prototype, 'scrollHeight', originalScrollHeight)
  } else {
    Reflect.deleteProperty(HTMLElement.prototype, 'scrollHeight')
  }

  window.document.documentElement.removeAttribute('data-renderer-animations-paused')
})

function Harness({ open }: { open: boolean }) {
  return (
    <div>
      <button id="owner" type="button">
        Owner
      </button>
      <PortalDisclosure className="clip" open={open} ownerSelector="#owner">
        {() => (
          <div>
            <button className="portal-session-row" type="button">
              First chat
            </button>
            <button className="portal-session-row" type="button">
              Second chat
            </button>
          </div>
        )}
      </PortalDisclosure>
    </div>
  )
}

const clip = (container: HTMLElement) => container.querySelector<HTMLElement>('.clip')
const clipCalls = () => fake.calls.filter(call => call.element.classList.contains('clip'))
const rowCalls = () => fake.calls.filter(call => call.element.classList.contains('portal-session-row'))

describe('PortalDisclosure', () => {
  it('animates height and rows in together, with the first row ahead of the second', () => {
    const { container, rerender } = render(<Harness open={false} />)

    expect(clip(container)).toBeNull()

    rerender(<Harness open />)

    expect(clipCalls()[0]!.keyframes).toEqual([{ height: '0px' }, { height: '120px' }])

    const rows = rowCalls()
    expect(rows).toHaveLength(2)
    expect(rows[0]!.keyframes[0]).toMatchObject({ opacity: '0' })
    expect(rows[0]!.keyframes[1]).toMatchObject({ opacity: '1' })
    expect(rows[0]!.options.delay).toBe(0)
    expect(rows[1]!.options.delay).toBeGreaterThan(0)
  })

  it('retracts on collapse and starts the bottom row first', () => {
    const { rerender } = render(<Harness open />)

    rerender(<Harness open={false} />)

    const height = clipCalls().at(-1)!
    expect(height.keyframes[0]).toMatchObject({ height: '120px' })
    expect(height.keyframes.at(-1)).toMatchObject({ height: '0px' })

    const rows = rowCalls()
    expect(rows[0]!.options.delay).toBeGreaterThan(0)
    expect(rows[1]!.options.delay).toBe(0)
  })

  it('keeps the body mounted while it folds, makes it inert immediately, then unmounts it', async () => {
    const { container, rerender } = render(<Harness open />)
    const body = clip(container)!

    rerender(<Harness open={false} />)

    expect(clip(container)).toBe(body)
    expect(body.hasAttribute('inert')).toBe(true)

    await act(async () => {
      fake.finishAll()
    })

    expect(clip(container)).toBeNull()
  })

  it('reopens un-inert after a fresh mount', () => {
    const { container, rerender } = render(<Harness open={false} />)

    rerender(<Harness open />)

    expect(clip(container)!.hasAttribute('inert')).toBe(false)
  })

  it('reverses from the sampled height and row styles instead of snapping', () => {
    const { container, rerender } = render(<Harness open />)
    const first = container.querySelector<HTMLElement>('.portal-session-row')!

    rerender(<Harness open={false} />)
    const closeClip = clipCalls().at(-1)!

    first.style.opacity = '0.4'
    rerender(<Harness open />)

    expect(closeClip.cancel).toHaveBeenCalled()
    expect(clipCalls().at(-1)!.keyframes[0]).toEqual({ height: '120px' })
    expect(rowCalls().at(-2)!.keyframes[0]).toMatchObject({ opacity: '0.4' })
  })

  it('returns focus to the disclosure owner when a collapse traps it inside', () => {
    const { container, rerender } = render(<Harness open />)
    const row = container.querySelector<HTMLButtonElement>('.portal-session-row')!
    const owner = container.querySelector<HTMLButtonElement>('#owner')!

    row.focus()
    expect(window.document.activeElement).toBe(row)

    rerender(<Harness open={false} />)

    expect(window.document.activeElement).toBe(owner)
  })

  it('returns focus to the owner before settling a collapse under prefers-reduced-motion', () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'matchMedia')
    const media = { addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() }

    Object.defineProperty(window, 'matchMedia', { configurable: true, writable: true, value: vi.fn(() => media) })

    try {
      const { container, rerender } = render(<Harness open />)
      const row = container.querySelector<HTMLButtonElement>('.portal-session-row')!
      const owner = container.querySelector<HTMLButtonElement>('#owner')!

      row.focus()
      rerender(<Harness open={false} />)

      expect(window.document.activeElement).toBe(owner)
      expect(clip(container)).toBeNull()
    } finally {
      if (previous) {
        Object.defineProperty(window, 'matchMedia', previous)
      } else {
        Reflect.deleteProperty(window, 'matchMedia')
      }
    }
  })

  it('settles instantly when prefers-reduced-motion is on', () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'matchMedia')
    const media = { addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() }

    Object.defineProperty(window, 'matchMedia', { configurable: true, writable: true, value: vi.fn(() => media) })

    try {
      const { container, rerender } = render(<Harness open />)

      expect(clip(container)!.style.height).toBe('auto')
      expect(fake.calls).toHaveLength(0)

      rerender(<Harness open={false} />)
      expect(clip(container)).toBeNull()
      expect(fake.calls).toHaveLength(0)
    } finally {
      if (previous) {
        Object.defineProperty(window, 'matchMedia', previous)
      } else {
        Reflect.deleteProperty(window, 'matchMedia')
      }
    }
  })

  it('settles an in-flight expansion when data-renderer-animations-paused appears', async () => {
    const { container, rerender } = render(<Harness open={false} />)

    rerender(<Harness open />)
    const expansion = [...clipCalls(), ...rowCalls()]

    await act(async () => {
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      await Promise.resolve()
    })

    expect(expansion.every(call => call.cancel.mock.calls.length > 0)).toBe(true)
    expect(clip(container)!.style.height).toBe('auto')

    rerender(<Harness open={false} />)
    expect(clip(container)).toBeNull()
  })
})

function CaretProbe({ open }: { open: boolean }) {
  const ref = useCaretFlip(open)

  return <span className="portal-caret-flip" data-testid="caret" ref={ref} />
}

function CountProbe({ enabled = true, open }: { enabled?: boolean; open: boolean }) {
  const count = useCountFade(open, enabled)

  return count.mounted && enabled ? (
    <span aria-hidden="true" data-testid="count" ref={count.ref}>
      3 agents
    </span>
  ) : null
}

function OutlineProbe({ deviceOpen, selected }: { deviceOpen: boolean; selected: boolean }) {
  const ref = useAgentOutline(selected, deviceOpen)

  return (
    <div data-slot="agent-heading">
      <svg>
        <rect data-testid="outline" pathLength={1} ref={ref} />
      </svg>
    </div>
  )
}

describe('HADESK-436 sidebar motion hooks', () => {
  it('fades the device count out, unmounts it, then fades it back in', async () => {
    const { getByTestId, queryByTestId, rerender } = render(<CountProbe open={false} />)

    expect(getByTestId('count').textContent).toBe('3 agents')

    rerender(<CountProbe open />)

    const out = fake.calls.at(-1)!
    expect(out.keyframes.at(-1)).toEqual({ opacity: '0' })

    await act(async () => {
      fake.finishAll()
    })

    expect(queryByTestId('count')).toBeNull()

    rerender(<CountProbe open={false} />)

    const back = fake.calls.at(-1)!
    expect(back.keyframes.at(-1)).toEqual({ opacity: '1' })
  })

  it('settles the outline of the chat on screen at its final state without an entry draw', () => {
    const { getByTestId } = render(<OutlineProbe deviceOpen selected />)
    const rect = getByTestId('outline')

    expect(fake.calls).toHaveLength(0)
    expect(rect.style.opacity).toBe('0.6')
    expect(rect.style.strokeDashoffset).toBe('0')
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(true)
  })

  it('draws the outline when the chat comes on screen and drops it when another agent takes over', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen selected={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen selected />)

    const draw = fake.calls.at(-1)!
    expect(draw.keyframes[0]).toMatchObject({ opacity: '0', strokeDashoffset: '1' })
    expect(draw.keyframes.at(-1)).toMatchObject({ opacity: '.60', strokeDashoffset: '0' })
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(true)

    await act(async () => {
      fake.finishAll()
    })

    rerender(<OutlineProbe deviceOpen selected={false} />)
    await act(async () => {
      fake.finishAll()
    })

    expect(rect.style.opacity).toBe('0')
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(false)
  })

  it('fades the outline out without retracing it when the device hides', async () => {
    const { rerender } = render(<OutlineProbe deviceOpen selected={false} />)

    rerender(<OutlineProbe deviceOpen selected />)
    await act(async () => {
      fake.finishAll()
    })

    rerender(<OutlineProbe deviceOpen={false} selected />)

    const fade = fake.calls.at(-1)!
    expect(fade.keyframes[1]).toMatchObject({ opacity: '0', strokeDashoffset: '0' })
    expect(fade.keyframes[1]!.strokeDashoffset).toBe(fade.keyframes[0]!.strokeDashoffset)
  })

  it('leaves no outline behind when the pause flag lands while it fades', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen selected={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen selected />)
    rerender(<OutlineProbe deviceOpen selected={false} />)

    await act(async () => {
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      await Promise.resolve()
    })

    expect(rect.style.opacity).toBe('0')
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(false)
  })

  it('never replays a draw when the pause flag clears after settling', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen selected={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen selected />)
    const draw = fake.calls.at(-1)!

    await act(async () => {
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      await Promise.resolve()
    })

    expect(draw.cancel).toHaveBeenCalled()
    expect(rect.style.opacity).toBe('0.6')
    const calls = fake.calls.length

    await act(async () => {
      window.document.documentElement.removeAttribute('data-renderer-animations-paused')
      await Promise.resolve()
    })

    expect(fake.calls).toHaveLength(calls)
    expect(rect.style.opacity).toBe('0.6')
    expect(rect.style.strokeDashoffset).toBe('0')
  })

  it('settles the caret, count and outline when the renderer pauses animations', async () => {
    const { getByTestId, rerender } = render(
      <>
        <CaretProbe open={false} />
        <CountProbe open={false} />
        <OutlineProbe deviceOpen selected />
      </>
    )

    rerender(
      <>
        <CaretProbe open />
        <CountProbe open={false} />
        <OutlineProbe deviceOpen selected />
      </>
    )

    await act(async () => {
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      await Promise.resolve()
    })

    expect(getByTestId('caret').style.transform).toBe('scaleY(-1)')
    expect(getByTestId('count').textContent).toBe('3 agents')
    expect(getByTestId('outline').style.opacity).toBe('0.6')
  })
})

function DeviceRowsHarness({ open }: { open: boolean }) {
  return (
    <PortalDisclosure className="clip device" open={open} ownerSelector="#owner">
      {() => (
        <div>
          <div data-slot="agent-heading">Agent heading</div>
          <button className="portal-session-row" type="button">
            First chat
          </button>
          <button className="portal-session-row" type="button">
            Second chat
          </button>
        </div>
      )}
    </PortalDisclosure>
  )
}

describe('HADESK-436 device and agent row order', () => {
  it('leads a device expansion with the agent heading and follows with visible chats', () => {
    const { rerender } = render(<DeviceRowsHarness open={false} />)

    rerender(<DeviceRowsHarness open />)

    const rows = fake.calls.filter(call => !call.element.classList.contains('clip'))
    expect(rows).toHaveLength(3)
    expect(rows[0]!.options.delay).toBe(0)
    expect(rows[1]!.options.delay).toBeGreaterThan(0)
    expect(rows[1]!.options.delay).toBeLessThan(rows[2]!.options.delay!)
  })

  it('fades the agent heading last on a device collapse', () => {
    const { rerender } = render(<DeviceRowsHarness open />)

    rerender(<DeviceRowsHarness open={false} />)

    const rowCalls = fake.calls.filter(call => !call.element.classList.contains('clip'))
    const heading = rowCalls.find(call => call.element.getAttribute('data-slot') === 'agent-heading')!
    const chats = rowCalls.filter(call => call.element.classList.contains('portal-session-row'))

    expect(heading.options.delay!).toBeGreaterThan(chats[0]!.options.delay!)
    expect(chats[0]!.options.delay!).toBeGreaterThan(chats[1]!.options.delay!)
  })
})

describe('HADESK-436 rapid reversal sampling', () => {
  it('samples the caret transform before cancelling the previous animation', () => {
    const { getByTestId, rerender } = render(<CaretProbe open={false} />)
    const caret = getByTestId('caret')

    rerender(<CaretProbe open />)
    const first = fake.calls.at(-1)!

    caret.style.transform = 'scaleY(0.4)'
    first.cancel.mockImplementation(() => {
      caret.style.transform = 'scaleY(1)'
    })

    rerender(<CaretProbe open={false} />)

    expect(first.cancel).toHaveBeenCalled()
    expect(fake.calls.at(-1)!.keyframes[0]).toEqual({ transform: 'scaleY(0.4)' })
  })

  it('samples the count opacity before cancelling the previous animation', () => {
    const { getByTestId, rerender } = render(<CountProbe open={false} />)
    const count = getByTestId('count')

    rerender(<CountProbe open />)
    const first = fake.calls.at(-1)!

    count.style.opacity = '0.35'
    first.cancel.mockImplementation(() => {
      count.style.opacity = '0'
    })

    rerender(<CountProbe open={false} />)

    expect(first.cancel).toHaveBeenCalled()
    expect(fake.calls.at(-1)!.keyframes[0]).toEqual({ opacity: '0.35' })
  })

  it('does not replay the caret or count when the pause flag clears', async () => {
    const { getByTestId, queryByTestId, rerender } = render(
      <>
        <CaretProbe open={false} />
        <CountProbe open={false} />
      </>
    )

    rerender(
      <>
        <CaretProbe open />
        <CountProbe open />
      </>
    )

    await act(async () => {
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      await Promise.resolve()
    })

    const calls = fake.calls.length

    await act(async () => {
      window.document.documentElement.removeAttribute('data-renderer-animations-paused')
      await Promise.resolve()
    })

    expect(fake.calls).toHaveLength(calls)
    expect(getByTestId('caret').style.transform).toBe('scaleY(-1)')
    expect(queryByTestId('count')).toBeNull()
  })

  it('does not keep stale mounted count text when an expanded device later gains agents', () => {
    const { queryByTestId, rerender } = render(<CountProbe enabled open={false} />)

    expect(queryByTestId('count')).toBeTruthy()

    rerender(<CountProbe enabled={false} open />)
    expect(queryByTestId('count')).toBeNull()

    rerender(<CountProbe enabled open />)
    expect(queryByTestId('count')).toBeNull()
  })

  it('settles every hook instantly under prefers-reduced-motion', () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'matchMedia')
    const media = { addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() }

    Object.defineProperty(window, 'matchMedia', { configurable: true, writable: true, value: vi.fn(() => media) })

    try {
      const { getByTestId, queryByTestId, rerender } = render(
        <>
          <CaretProbe open={false} />
          <CountProbe open={false} />
          <OutlineProbe deviceOpen selected />
        </>
      )

      rerender(
        <>
          <CaretProbe open />
          <CountProbe open />
          <OutlineProbe deviceOpen selected />
        </>
      )

      expect(fake.calls).toHaveLength(0)
      expect(getByTestId('caret').style.transform).toBe('scaleY(-1)')
      expect(queryByTestId('count')).toBeNull()
      expect(getByTestId('outline').style.opacity).toBe('0.6')
    } finally {
      if (previous) {
        Object.defineProperty(window, 'matchMedia', previous)
      } else {
        Reflect.deleteProperty(window, 'matchMedia')
      }
    }
  })
})

function ExtendedRowsHarness({ open }: { open: boolean }) {
  return (
    <PortalDisclosure className="clip extended" open={open} ownerSelector="#owner">
      {() => (
        <div>
          <div className="portal-agent-section">
            <div className="portal-section-header">Section</div>
          </div>
          <div className="portal-project-item">Project</div>
          <div className="portal-project-import-banner">Import</div>
          <div className="portal-project-loading">Loading</div>
          <div className="portal-project-empty-new">Start</div>
          <div className="portal-session-more-row">More</div>
        </div>
      )}
    </PortalDisclosure>
  )
}

describe('HADESK-436 extended disclosure rows', () => {
  it('animates project, pager and Bot Mode section rows with the chats', () => {
    const { rerender } = render(<ExtendedRowsHarness open={false} />)

    rerender(<ExtendedRowsHarness open />)

    const rows = fake.calls.filter(call => !call.element.classList.contains('clip'))
    expect(rows.map(call => call.element.className)).toEqual([
      'portal-section-header',
      'portal-project-item',
      'portal-project-import-banner',
      'portal-project-loading',
      'portal-project-empty-new',
      'portal-session-more-row'
    ])
  })

  it('keeps idle .portal-caret-flip free of permanent will-change and still flips vertically on open', () => {
    const { getByTestId, rerender } = render(<CaretProbe open={false} />)
    const caret = getByTestId('caret')
    const style = window.getComputedStyle(caret)

    expect(style.display).toBe('inline-flex')
    expect(style.transformOrigin).toBe('center')
    expect(style.willChange).not.toContain('transform')

    rerender(<CaretProbe open />)
    const flip = fake.calls.find(call => call.element === caret)
    expect(flip).toBeDefined()
    expect(JSON.stringify(flip!.keyframes)).toContain('scaleY(-1)')
    expect(window.getComputedStyle(caret).willChange).not.toContain('transform')
  })
})
