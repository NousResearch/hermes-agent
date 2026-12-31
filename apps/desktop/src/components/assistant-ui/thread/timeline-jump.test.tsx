import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from './timeline-data'

const view = { $messages: atom<ChatMessage[]>([]) }

vi.mock('@/app/chat/session-view', () => ({ useSessionView: () => view }))
vi.mock('@/components/pane-shell/pane-visibility', () => ({ usePaneVisible: () => true }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: () => {} }))
vi.mock('./use-timeline-history', () => ({
  useTimelineHistory: () => ({ entries: undefined, complete: true, failed: false, loadMore: async () => {} })
}))
vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ thread: () => ({ getState: () => ({ messages: [] }) }) }),
  useAuiState: (selector: (state: { thread: { messages: ChatMessage[] } }) => unknown) =>
    selector({ thread: { messages: view.$messages.get() } })
}))
// One plain button per mark, so a click reaches the component's own jump.
vi.mock('./timeline-rail', () => ({
  TimelineRail: ({ entries, onJump }: { entries: { id: string }[]; onJump: (id: string) => void }) => (
    <div>
      {entries.map(entry => (
        <button data-timeline-id={entry.id} key={entry.id} onClick={() => onJump(entry.id)} type="button" />
      ))}
    </div>
  )
}))

const { ThreadTimeline } = await import('./timeline')

beforeEach(() => {
  vi.stubGlobal('requestAnimationFrame', () => 0)
  vi.stubGlobal('cancelAnimationFrame', () => {})
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    }
  )
})

afterEach(() => {
  cleanup()
  window.document.body.innerHTML = ''
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

function mount(count: number) {
  view.$messages.set(
    Array.from({ length: count }, (_, index) => ({
      id: `u${index}`,
      role: 'user',
      parts: [{ type: 'text', text: `prompt ${index}` }]
    }))
  )
  const root = window.document.createElement('div')
  root.dataset.sessionAnchor = 'owned'
  const viewport = window.document.createElement('div')
  viewport.dataset.slot = 'aui_thread-viewport'
  const host = window.document.createElement('div')
  root.append(viewport, host)
  window.document.body.append(root)

  // The list answers each reveal request; this test holds every one open.
  const requests: TimelineRevealRequest[] = []
  viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
    requests.push((event as CustomEvent<TimelineRevealRequest>).detail)
  })

  const ui = render(<ThreadTimeline />, { container: host })

  return { ...ui, host, requests, viewport }
}

describe('timeline jump marker', () => {
  it('keeps the marker for a jump that replaced a pending one', async () => {
    const { host, requests, viewport } = mount(12)
    const [first, second] = [...host.querySelectorAll<HTMLButtonElement>('[data-timeline-id]')]

    await act(async () => {
      fireEvent.click(first)
      await Promise.resolve()
    })
    expect(requests).toHaveLength(1)
    expect(viewport.dataset.timelineJumping).toBe('true')

    // The second click aborts the first reveal; the first jump's own
    // continuation runs after the second jump marked the viewport.
    await act(async () => {
      fireEvent.click(second)

      for (let tick = 0; tick < 5; tick += 1) {
        await Promise.resolve()
      }
    })

    expect(requests).toHaveLength(2)
    expect(requests[0].signal.aborted).toBe(true)
    expect(requests[1].signal.aborted).toBe(false)
    expect(viewport.dataset.timelineJumping).toBe('true')
  })

  it('clears the marker on the viewport it marked when the rail unmounts mid-jump', async () => {
    // A kept-alive neighbour pane's viewport comes first in the document.
    const neighbour = window.document.createElement('div')
    neighbour.dataset.slot = 'aui_thread-viewport'
    window.document.body.prepend(neighbour)

    const { host, requests, unmount, viewport } = mount(12)
    const [first] = [...host.querySelectorAll<HTMLButtonElement>('[data-timeline-id]')]

    await act(async () => {
      fireEvent.click(first)
      await Promise.resolve()
    })
    expect(requests).toHaveLength(1)

    // Hiding the pane unmounts the rail while its viewport stays alive.
    unmount()

    expect(requests[0].signal.aborted).toBe(true)
    expect(viewport.dataset.timelineJumping).toBeUndefined()
  })

  it('clears the marker when the only pending jump finds nothing to reveal', async () => {
    const { host, requests, viewport } = mount(12)
    const [first] = [...host.querySelectorAll<HTMLButtonElement>('[data-timeline-id]')]

    await act(async () => {
      fireEvent.click(first)
      await Promise.resolve()
    })
    await act(async () => {
      requests[0].complete(false)

      for (let tick = 0; tick < 5; tick += 1) {
        await Promise.resolve()
      }
    })

    expect(viewport.dataset.timelineJumping).toBeUndefined()
  })

  it('never moves away from its target when the first frame began before the click', async () => {
    const frames: FrameRequestCallback[] = []
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => frames.push(callback))
    vi.stubGlobal('matchMedia', () => ({ matches: false }))
    const { host, requests, viewport } = mount(12)
    const target = window.document.createElement('div')
    target.dataset.messageId = 'u0'
    viewport.append(target)
    viewport.scrollTop = 1_000
    vi.spyOn(target, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, -1_000, 800, 100))

    await act(async () => {
      fireEvent.click(host.querySelector<HTMLButtonElement>('[data-timeline-id="u0"]')!)
      await Promise.resolve()
    })
    frames.length = 0
    await act(async () => {
      requests[0].complete('u0')

      for (let tick = 0; tick < 5; tick += 1) {
        await Promise.resolve()
      }
    })
    frames.at(-1)!(0) // before the click, however long this test takes

    expect(viewport.scrollTop).toBe(1_000)
  })
})
