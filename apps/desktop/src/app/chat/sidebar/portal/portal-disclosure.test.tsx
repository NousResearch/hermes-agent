// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { PortalDisclosure } from './portal-disclosure'
import { useAgentOutline, useCaretFlip, useCountFade } from './portal-sidebar-motion'

interface FakeCall {
  animation: Animation
  cancel: Mock
  element: Element
  finish: () => void
  keyframes: Keyframe[]
  options: KeyframeAnimationOptions
}

class FakeAnimations {
  readonly calls: FakeCall[] = []

  install() {
    const calls = this.calls

    Object.defineProperty(Element.prototype, 'animate', {
      configurable: true,
      writable: true,
      value: function (
        this: Element,
        keyframes: Keyframe[] | PropertyIndexedKeyframes,
        options?: number | KeyframeAnimationOptions
      ) {
        const { promise, reject, resolve } = Promise.withResolvers<void>()
        const cancel = vi.fn(() => reject(new Error('cancelled')))
        const animation = { cancel, finished: promise } as unknown as Animation

        calls.push({
          animation,
          cancel,
          element: this,
          finish: resolve,
          keyframes: (Array.isArray(keyframes) ? keyframes : [keyframes]) as Keyframe[],
          options: typeof options === 'number' ? { duration: options } : (options ?? {})
        })

        return animation
      }
    })
  }

  finishAll() {
    for (const call of this.calls) {
      call.finish()
    }
  }
}

const fake = new FakeAnimations()
const originalAnimate = Object.getOwnPropertyDescriptor(Element.prototype, 'animate')
const originalRect = Element.prototype.getBoundingClientRect
const originalScrollHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'scrollHeight')
const rect = (top: number, bottom: number, left = 0, right = 240) =>
  ({ bottom, height: bottom - top, left, right, top, width: right - left, x: left, y: top }) as DOMRect

beforeEach(() => {
  fake.calls.length = 0
  Element.prototype.getBoundingClientRect = () => rect(0, 120)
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

const nextFrame = () => {
  const { promise, resolve } = Promise.withResolvers<void>()

  requestAnimationFrame(() => resolve())

  return promise
}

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

function SiblingHarness({ open }: { open: boolean }) {
  return (
    <div className="portal-sidebar">
      <button id="owner" type="button">
        Owner
      </button>
      <div className="portal-section-scroll">
        <div className="card">
          <PortalDisclosure className="clip" open={open} ownerSelector="#owner">
            {() => (
              <button className="portal-session-row" type="button">
                First chat
              </button>
            )}
          </PortalDisclosure>
          <div className="sibling" />
        </div>
        <div className="next-machine" />
      </div>
    </div>
  )
}

function NestedHarness({ innerOpen = true, open }: { innerOpen?: boolean; open: boolean }) {
  return (
    <div>
      <button id="owner" type="button">
        Owner
      </button>
      <PortalDisclosure className="outer-clip" open={open} ownerSelector="#owner">
        {() => (
          <div>
            <button className="portal-session-row" type="button">
              Outer chat
            </button>
            <PortalDisclosure className="inner-clip" open={innerOpen} ownerSelector="#owner">
              {() => (
                <button className="portal-session-row inner-row" type="button">
                  Inner chat
                </button>
              )}
            </PortalDisclosure>
          </div>
        )}
      </PortalDisclosure>
    </div>
  )
}

const clip = (container: HTMLElement) => container.querySelector<HTMLElement>('.clip')
const clipCalls = () => fake.calls.filter(call => call.element.classList.contains('clip'))
const rowCalls = () => fake.calls.filter(call => call.element.classList.contains('portal-session-row'))
const siblingCalls = () =>
  fake.calls.filter(call => call.element.classList.contains('sibling') || call.element.classList.contains('next-machine'))

describe('PortalDisclosure', () => {
  it('animates the clip and rows in together, with the first row ahead of the second', () => {
    const { container, rerender } = render(<Harness open={false} />)

    expect(clip(container)).toBeNull()

    rerender(<Harness open />)

    expect(clipCalls()[0]!.keyframes).toEqual([
      { clipPath: 'inset(0px 0px 120px 0px)' },
      { clipPath: 'inset(0px)' }
    ])
    expect(clipCalls()[0]!.options).toMatchObject({ duration: 400, easing: 'cubic-bezier(.45,0,.55,1)' })

    const rows = rowCalls()
    expect(rows).toHaveLength(2)
    expect(rows[0]!.keyframes[0]).toEqual({ opacity: '0', transform: 'translateY(-5px)' })
    expect(rows[0]!.keyframes[1]).toEqual({ opacity: '1', transform: 'translateY(0px)' })
    expect(rows[0]!.options).toMatchObject({ delay: 0, duration: 210, easing: 'cubic-bezier(.42,0,.8,.55)' })
    expect(rows[1]!.options.delay).toBe(150)
  })

  it('never animates height: every keyframe is clipPath, opacity or transform', () => {
    const { rerender } = render(<Harness open={false} />)

    rerender(<Harness open />)
    rerender(<Harness open={false} />)

    for (const call of fake.calls) {
      expect(JSON.stringify(call.keyframes)).not.toContain('height')

      for (const keyframe of call.keyframes) {
        expect(Object.keys(keyframe).every(key => ['clipPath', 'offset', 'opacity', 'transform'].includes(key))).toBe(true)
      }
    }
  })

  it('holds then retracts on collapse with a decelerating curve and starts the bottom row first', () => {
    const { container, rerender } = render(<Harness open />)

    rerender(<Harness open={false} />)

    const hold = clipCalls().at(-1)!
    // Frame 0 keeps the layout height; only the clip retracts, so nothing relayouts mid-fold.
    expect(clip(container)!.style.height).toBe('120px')
    expect(hold.keyframes).toEqual([
      { clipPath: 'inset(0px 0px 0px 0px)', offset: 0 },
      { clipPath: 'inset(0px 0px 0px 0px)', offset: 0.16 },
      { clipPath: 'inset(0px 0px 120px 0px)', offset: 1 }
    ])
    expect(hold.options).toMatchObject({ duration: 190, easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)' })

    const rows = rowCalls()
    expect(rows[0]!.options.delay).toBe(90)
    expect(rows[1]!.options.delay).toBe(0)
    expect(rows[0]!.options).toMatchObject({ duration: 100, easing: 'ease-in-out' })
  })

  it('FLIPs following siblings on the same curve at every ancestor level, then clears them', async () => {
    const { container, rerender } = render(<SiblingHarness open={false} />)
    const root = container.querySelector<HTMLElement>('.portal-sidebar')!

    rerender(<SiblingHarness open />)

    const expand = siblingCalls()
    expect(expand).toHaveLength(2)
    expect(expand[0]!.element.className).toBe('sibling')
    expect(expand[1]!.element.className).toBe('next-machine')

    for (const call of expand) {
      expect(call.keyframes).toEqual([
        { transform: 'translateY(-120px)' },
        { transform: 'translateY(0px)' }
      ])
      expect(call.options).toMatchObject({ composite: 'add', duration: 400, easing: 'cubic-bezier(.45,0,.55,1)' })
    }

    expect(root.hasAttribute('data-portal-motion')).toBe(true)
    const siblingElement = root.querySelector<HTMLElement>('.sibling')!
    expect(siblingElement.style.willChange).toBe('transform')
    expect(clip(container)!.style.willChange).toBe('clip-path')

    // WAAPI owns the transform; an inline transform written mid-flight (dnd-kit) must survive.
    siblingElement.style.transform = 'translate3d(0, 4px, 0)'

    await act(async () => {
      fake.finishAll()
      await nextFrame()
    })

    expect(root.hasAttribute('data-portal-motion')).toBe(false)
    expect(siblingElement.style.willChange).toBe('')
    expect(siblingElement.style.transform).toBe('translate3d(0, 4px, 0)')
    siblingElement.style.transform = ''
    expect(clip(container)!.style.willChange).toBe('')
    expect(clip(container)!.style.height).toBe('auto')
    expect(clip(container)!.style.clipPath).toBe('inset(0px)')

    rerender(<SiblingHarness open={false} />)

    const fold = siblingCalls().slice(-2)
    expect(fold[0]!.keyframes).toEqual([
      { transform: 'translateY(0px)', offset: 0 },
      { transform: 'translateY(0px)', offset: 0.16 },
      { transform: 'translateY(-120px)', offset: 1 }
    ])
    expect(fold[0]!.options).toMatchObject({ duration: 190, easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)' })
  })

  it('keeps the body mounted while it folds, makes it inert immediately, then unmounts it next frame', async () => {
    const { container, rerender } = render(<Harness open />)
    const body = clip(container)!

    rerender(<Harness open={false} />)

    expect(clip(container)).toBe(body)
    expect(body.hasAttribute('inert')).toBe(true)

    await act(async () => {
      fake.finishAll()
      await nextFrame()
      await nextFrame()
    })

    expect(clip(container)).toBeNull()
  })

  it('reopens un-inert after a fresh mount', () => {
    const { container, rerender } = render(<Harness open={false} />)

    rerender(<Harness open />)

    expect(clip(container)!.hasAttribute('inert')).toBe(false)
  })

  it('reverses from the current clip and row styles instead of snapping', () => {
    const { container, rerender } = render(<Harness open />)
    const content = clip(container)!
    const first = container.querySelector<HTMLElement>('.portal-session-row')!

    rerender(<Harness open={false} />)
    const closeClip = clipCalls().at(-1)!

    // A mid-flight collapse would be at 80 of 120px; jsdom does not tick the fake animation, so the
    // test writes the computed values the browser would have reported.
    content.style.clipPath = 'inset(0px 0px 40px 0px)'
    first.style.opacity = '0.4'
    rerender(<Harness open />)

    expect(closeClip.cancel).toHaveBeenCalled()
    expect(clipCalls().at(-1)!.keyframes[0]).toEqual({ clipPath: 'inset(0px 0px 40px 0px)' })
    expect(rowCalls().at(-2)!.keyframes[0]).toMatchObject({ opacity: '0.4' })
  })

  it('settles an expansion instantly when focus lands in the still-clipped body', async () => {
    const { container, rerender } = render(<Harness open={false} />)

    rerender(<Harness open />)
    const expansion = clipCalls().at(-1)!
    const row = container.querySelector<HTMLButtonElement>('.portal-session-row')!

    await act(async () => {
      row.focus()
    })

    expect(expansion.cancel).toHaveBeenCalled()
    expect(clip(container)!.style.height).toBe('auto')
    expect(clip(container)!.style.willChange).toBe('')
    expect(window.document.activeElement).toBe(row)
  })

  it('leaves a settled open nested agent untouched while the machine folds, and on reversal', () => {
    const { container, rerender } = render(<NestedHarness open />)
    const inner = container.querySelector<HTMLElement>('.inner-clip')!

    rerender(<NestedHarness open={false} />)

    expect(inner.style.height).toBe('auto')
    expect(container.querySelector('.inner-row')).toBeTruthy()
    expect(fake.calls.filter(call => call.element.classList.contains('inner-row'))).toHaveLength(0)

    rerender(<NestedHarness open />)

    expect(container.querySelector<HTMLElement>('.inner-clip')).toBe(inner)
    expect(inner.style.height).toBe('auto')
    expect(container.querySelector('.inner-row')).toBeTruthy()
  })

  it('settles an in-flight nested body to its own collapsing state before the parent folds', () => {
    const { container, rerender } = render(<NestedHarness innerOpen open />)

    rerender(<NestedHarness innerOpen={false} open={false} />)

    expect(container.querySelector<HTMLElement>('.inner-clip')!.style.height).toBe('0px')
  })

  it('settles an in-flight nested expansion open when the parent folds', () => {
    const { container, rerender } = render(<NestedHarness innerOpen={false} open />)

    rerender(<NestedHarness innerOpen open />)
    const inner = container.querySelector<HTMLElement>('.inner-clip')!
    const innerClip = fake.calls.filter(call => call.element.classList.contains('inner-clip')).at(-1)!

    rerender(<NestedHarness innerOpen open={false} />)

    expect(innerClip.cancel).toHaveBeenCalled()
    expect(inner.style.height).toBe('auto')
    expect(container.querySelector('.inner-row')).toBeTruthy()
  })

  it('releases a sibling will-change layer when the disclosure unmounts mid-flight', () => {
    const { container, rerender, unmount } = render(<SiblingHarness open={false} />)

    rerender(<SiblingHarness open />)

    const sibling = container.querySelector<HTMLElement>('.sibling')!

    expect(sibling.style.willChange).toBe('transform')
    unmount()
    expect(sibling.style.willChange).toBe('')
  })

  it('refcounts the sibling layer across an interruption, then clears it at settle', async () => {
    const { container, rerender } = render(<SiblingHarness open={false} />)

    rerender(<SiblingHarness open />)
    const sibling = container.querySelector<HTMLElement>('.sibling')!
    const expansion = siblingCalls()[0]!

    rerender(<SiblingHarness open={false} />)

    expect(expansion.cancel).toHaveBeenCalled()
    expect(sibling.style.willChange).toBe('transform')

    await act(async () => {
      fake.finishAll()
      await nextFrame()
      await nextFrame()
    })

    expect(sibling.style.willChange).toBe('')
  })

  it('culls row animations to the scroller viewport plus one buffer', () => {
    const { container, rerender } = render(
      <div className="portal-section-scroll">
        <Harness open />
      </div>
    )

    const scroller = container.querySelector<HTMLElement>('.portal-section-scroll')!
    const rows = [...container.querySelectorAll<HTMLElement>('.portal-session-row')]

    scroller.getBoundingClientRect = () => rect(0, 100)
    rows[0]!.getBoundingClientRect = () => rect(10, 30)
    rows[1]!.getBoundingClientRect = () => rect(500, 520)

    rerender(
      <div className="portal-section-scroll">
        <Harness open={false} />
      </div>
    )

    expect(rowCalls()).toHaveLength(1)
    expect(rows[1]!.style.opacity).toBe('0')
    expect(rows[1]!.style.transform).toBe('translateY(-5px)')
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

  it('settles instantly when prefers-reduced-motion is on, leaving no clip or layer behind', () => {
    const previous = Object.getOwnPropertyDescriptor(window, 'matchMedia')
    const media = { addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() }

    Object.defineProperty(window, 'matchMedia', { configurable: true, writable: true, value: vi.fn(() => media) })

    try {
      const { container, rerender } = render(<Harness open />)

      expect(clip(container)!.style.height).toBe('auto')
      expect(clip(container)!.style.clipPath).toBe('inset(0px)')
      expect(clip(container)!.style.willChange).toBe('')
      expect(container.querySelector('[data-portal-motion]')).toBeNull()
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
    expect(clip(container)!.style.clipPath).toBe('inset(0px)')

    rerender(<Harness open={false} />)
    expect(clip(container)).toBeNull()
  })
})

function CaretProbe({ open }: { open: boolean }) {
  const ref = useCaretFlip(open)

  return <span data-testid="caret" ref={ref} />
}

function CountProbe({ enabled = true, open }: { enabled?: boolean; open: boolean }) {
  const count = useCountFade(open, enabled)

  return count.mounted && enabled ? (
    <span aria-hidden="true" data-testid="count" ref={count.ref}>
      3 agents
    </span>
  ) : null
}

function OutlineProbe({ deviceOpen, open }: { deviceOpen: boolean; open: boolean }) {
  const ref = useAgentOutline(open, deviceOpen)

  return (
    <div data-slot="agent-heading">
      <svg>
        <rect data-testid="outline" pathLength={1} ref={ref} />
      </svg>
    </div>
  )
}

describe('HADESK-436 sidebar motion hooks', () => {
  it('flips the caret vertically over 240ms without rotating or moving it', () => {
    const { getByTestId, rerender } = render(<CaretProbe open={false} />)
    const caret = getByTestId('caret')

    expect(caret.style.transform).toBe('scaleY(1)')
    expect(fake.calls).toHaveLength(0)

    rerender(<CaretProbe open />)

    const call = fake.calls.at(-1)!
    expect(call.options).toMatchObject({ duration: 240, easing: 'ease-in-out' })
    expect(call.keyframes.at(-1)).toEqual({ transform: 'scaleY(-1)' })
    expect(JSON.stringify(call.keyframes)).not.toContain('rotate')
  })

  it('fades the device count out in 120ms, unmounts it, then fades it back in over 180ms', async () => {
    const { getByTestId, queryByTestId, rerender } = render(<CountProbe open={false} />)

    expect(getByTestId('count').textContent).toBe('3 agents')

    rerender(<CountProbe open />)

    const out = fake.calls.at(-1)!
    expect(out.options).toMatchObject({ duration: 120, easing: 'ease-in-out' })
    expect(out.keyframes.at(-1)).toEqual({ opacity: '0' })

    await act(async () => {
      fake.finishAll()
    })

    expect(queryByTestId('count')).toBeNull()

    rerender(<CountProbe open={false} />)

    const back = fake.calls.at(-1)!
    expect(back.options).toMatchObject({ duration: 180, easing: 'ease-in-out' })
    expect(back.keyframes.at(-1)).toEqual({ opacity: '1' })
  })

  it('settles an initially open outline at its final state without an entry draw', () => {
    const { getByTestId } = render(<OutlineProbe deviceOpen open />)
    const rect = getByTestId('outline')

    expect(fake.calls).toHaveLength(0)
    expect(rect.style.opacity).toBe('0.6')
    expect(rect.style.strokeDashoffset).toBe('0')
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(true)
  })

  it('draws the outline when the agent opens and keeps it through a chat close', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen open={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen open />)

    const draw = fake.calls.at(-1)!
    expect(draw.options).toMatchObject({ duration: 360, easing: 'linear' })
    expect(draw.keyframes).toEqual([
      { opacity: '0', strokeDashoffset: '1', offset: 0 },
      { opacity: '.30', strokeDashoffset: '.5', offset: 0.5 },
      { opacity: '.60', strokeDashoffset: '0', offset: 1 }
    ])
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(true)

    await act(async () => {
      fake.finishAll()
    })

    const calls = fake.calls.length

    rerender(<OutlineProbe deviceOpen open={false} />)

    expect(fake.calls).toHaveLength(calls)
    expect(rect.style.opacity).toBe('0.6')
  })

  it('fades a visible outline over 90ms then draws it again over 360ms', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen open={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen open />)
    await act(async () => {
      fake.finishAll()
    })

    rerender(<OutlineProbe deviceOpen open={false} />)
    rerender(<OutlineProbe deviceOpen open />)

    const redraw = fake.calls.at(-1)!
    expect(redraw.options).toMatchObject({ duration: 450, easing: 'linear' })
    expect(redraw.keyframes[1]).toMatchObject({ opacity: '0', offset: 0.2 })
    expect(redraw.keyframes[2]).toMatchObject({ opacity: '0', strokeDashoffset: '1', offset: 0.2 })
    expect(redraw.keyframes[3]).toMatchObject({ opacity: '.60', strokeDashoffset: '0', offset: 1 })
    expect(rect.style.opacity).toBe('0.6')
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(true)
  })

  it('fades the outline out over 140ms when the device hides', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen open={false} />)

    rerender(<OutlineProbe deviceOpen open />)
    await act(async () => {
      fake.finishAll()
    })

    rerender(<OutlineProbe deviceOpen={false} open />)

    const fade = fake.calls.at(-1)!
    expect(fade.options).toMatchObject({ duration: 140 })
    expect(fade.keyframes[1]).toMatchObject({ opacity: '0', strokeDashoffset: '0' })
    expect(fade.keyframes[1]!.strokeDashoffset).toBe(fade.keyframes[0]!.strokeDashoffset)
    expect(getByTestId('outline')).toBeTruthy()
  })

  it('keeps a chat-collapsed outline visible when the pause flag lands', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen open={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen open />)
    rerender(<OutlineProbe deviceOpen open={false} />)

    expect(rect.style.opacity).toBe('0.6')

    await act(async () => {
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      await Promise.resolve()
    })

    expect(rect.style.opacity).toBe('0.6')
    expect(rect.closest('[data-slot="agent-heading"]')?.hasAttribute('data-outline-visible')).toBe(true)
  })

  it('never replays a draw when the pause flag clears after settling', async () => {
    const { getByTestId, rerender } = render(<OutlineProbe deviceOpen open={false} />)
    const rect = getByTestId('outline')

    rerender(<OutlineProbe deviceOpen open />)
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
    const { getByTestId, rerender } = render(<>
      <CaretProbe open={false} />
      <CountProbe open={false} />
      <OutlineProbe deviceOpen open />
    </>)

    rerender(<>
      <CaretProbe open />
      <CountProbe open={false} />
      <OutlineProbe deviceOpen open />
    </>)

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
    expect(rows[2]!.options.delay).toBe(150)
    expect(rows[1]!.options.delay).toBeLessThan(rows[2]!.options.delay!)
  })

  it('fades the agent heading last on a device collapse', () => {
    const { rerender } = render(<DeviceRowsHarness open />)

    rerender(<DeviceRowsHarness open={false} />)

    const rowCalls = fake.calls.filter(call => !call.element.classList.contains('clip'))
    const heading = rowCalls.find(call => call.element.getAttribute('data-slot') === 'agent-heading')!
    const chats = rowCalls.filter(call => call.element.classList.contains('portal-session-row'))

    expect(heading.options.delay).toBe(90)
    expect(chats[0]!.options.delay).toBe(45)
    expect(chats[1]!.options.delay).toBe(0)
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

  it('keeps a mid-draw outline and redraws it with the 90ms fade after a chat close', () => {
    const { rerender } = render(<OutlineProbe deviceOpen open={false} />)

    rerender(<OutlineProbe deviceOpen open />)
    rerender(<OutlineProbe deviceOpen open={false} />)
    rerender(<OutlineProbe deviceOpen open />)

    const redraw = fake.calls.at(-1)!
    expect(redraw.options).toMatchObject({ duration: 450 })
    expect(redraw.keyframes[1]).toMatchObject({ opacity: '0', offset: 0.2 })
  })

  it('does not replay the caret or count when the pause flag clears', async () => {
    const { getByTestId, queryByTestId, rerender } = render(<>
      <CaretProbe open={false} />
      <CountProbe open={false} />
    </>)

    rerender(<>
      <CaretProbe open />
      <CountProbe open />
    </>)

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
      const { getByTestId, queryByTestId, rerender } = render(<>
        <CaretProbe open={false} />
        <CountProbe open={false} />
        <OutlineProbe deviceOpen open />
      </>)

      rerender(<>
        <CaretProbe open />
        <CountProbe open />
        <OutlineProbe deviceOpen open />
      </>)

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
    expect(rows[0]!.options.delay).toBe(0)
    expect(rows.at(-1)!.options.delay).toBe(150)
  })
})
