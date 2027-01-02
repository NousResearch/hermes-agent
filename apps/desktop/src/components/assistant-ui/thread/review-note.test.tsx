import {
  AssistantRuntimeProvider,
  type ThreadMessage,
  ThreadPrimitive,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { markReviewArrival, resetReviewEntrancesForTests } from '@/lib/review-entrance'
import { $displayTimestamps } from '@/store/display-timestamps'
import { $pendingMemoryDialog, closePendingMemoryDialog } from '@/store/pending-memory'

import { stubThreadEnvironment } from '../test-utils'

import { SystemMessage } from './system-message'

import { Thread } from '.'

$displayTimestamps.set(true)
stubThreadEnvironment()

const REVIEW = "review:Self-improvement review: Skill 'linear' created · Skill 'linear' patched"
const LABEL = 'Self-improvement review'
const DETAIL = "Skill 'linear' created · Skill 'linear' patched"
const PAUSED = 'data-renderer-animations-paused'
// eslint-disable-next-line no-restricted-globals -- the paused switch is the live :root attribute
const documentRoot = () => document.documentElement

function systemMessage(id: string, text: string): ThreadMessage {
  return {
    id,
    role: 'system',
    content: [{ type: 'text', text }],
    createdAt: new Date('2026-05-01T00:00:00.000Z'),
    metadata: { custom: {} }
  } as unknown as ThreadMessage
}

/** One chat's transcript, rendered through the real SystemMessage. */
function Chat({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages, isRunning: false, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Messages components={{ Message: SystemMessage }} />
    </AssistantRuntimeProvider>
  )
}

const row = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-review-entrance]')
const phase = (container: HTMLElement) => row(container)?.getAttribute('data-review-entrance')
const sparkles = (container: HTMLElement) => container.querySelector('[data-slot="review-entrance-sparkles"]')

// ── matchMedia stub with live change events ──────────────────────────────────
let reducedMotion = false
const mediaListeners = new Set<() => void>()

function setReducedMotion(next: boolean) {
  reducedMotion = next

  for (const listener of mediaListeners) {
    listener()
  }
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ['setTimeout', 'clearTimeout', 'requestAnimationFrame', 'cancelAnimationFrame', 'performance', 'Date']
  })
  resetReviewEntrancesForTests()
  reducedMotion = false
  mediaListeners.clear()
  vi.stubGlobal('matchMedia', (query: string) => ({
    get matches() {
      return query.includes('prefers-reduced-motion') && reducedMotion
    },
    media: query,
    addEventListener: (_: string, listener: () => void) => mediaListeners.add(listener),
    removeEventListener: (_: string, listener: () => void) => mediaListeners.delete(listener),
    addListener: (listener: () => void) => mediaListeners.add(listener),
    removeListener: (listener: () => void) => mediaListeners.delete(listener)
  }))
})

afterEach(() => {
  cleanup()
  documentRoot().removeAttribute(PAUSED)
  vi.useRealTimers()
})

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

describe('self-improvement review entrance (HADESK-590)', () => {
  it('plays once for a newly arriving review, then settles', async () => {
    markReviewArrival('review-summary-1')
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)
    const style = row(container)!.style

    expect(phase(container)).toBe('playing')
    expect(style.getPropertyValue('--review-entrance-offset')).toBe('0ms')
    expect(sparkles(container)).not.toBeNull()

    await advance(949)
    expect(phase(container)).toBe('playing')

    await advance(1)
    expect(phase(container)).toBe('settled')
    expect(sparkles(container)).toBeNull()
    expect(row(container)!.style.getPropertyValue('--review-entrance-offset')).toBe('')
  })

  it('skips the detail layer when the review has no details', () => {
    markReviewArrival('review-summary-1')
    const { container } = render(
      <Chat messages={[systemMessage('review-summary-1', 'review:Self-improvement review')]} />
    )

    expect(phase(container)).toBe('playing')
    expect(container.querySelector('.review-entrance-detail')).toBeNull()
    expect(container.querySelector('.tool-memory-legendary-meta')).toBeNull()
  })

  it('does not play a review loaded from history or hydrated into the thread', () => {
    const { container } = render(<Chat messages={[systemMessage('review-summary-7', REVIEW)]} />)

    expect(phase(container)).toBe('settled')
    expect(sparkles(container)).toBeNull()
    expect(row(container)!.style.getPropertyValue('--review-entrance-offset')).toBe('')
  })

  it('does not replay when the row scrolls back into view (unmount → remount) after playing', async () => {
    markReviewArrival('review-summary-1')
    const first = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(1000)
    first.unmount()

    const again = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    expect(phase(again.container)).toBe('settled')
  })

  it('continues the one timeline (never restarts) when remounted mid-flight', async () => {
    markReviewArrival('review-summary-1')
    const first = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(300)
    first.unmount()

    const again = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    expect(phase(again.container)).toBe('playing')
    expect(row(again.container)!.style.getPropertyValue('--review-entrance-offset')).toBe('-300ms')

    await advance(650)
    expect(phase(again.container)).toBe('settled')
  })

  it('does not replay when the row text updates', async () => {
    markReviewArrival('review-summary-1')
    const view = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(400)
    view.rerender(<Chat messages={[systemMessage('review-summary-1', `${REVIEW} · Memory updated`)]} />)
    await advance(0)

    expect(row(view.container)!.style.getPropertyValue('--review-entrance-offset')).toBe('0ms')
    expect(view.container.textContent).toContain('Memory updated')

    await advance(550)
    expect(phase(view.container)).toBe('settled')

    view.rerender(<Chat messages={[systemMessage('review-summary-1', `${REVIEW} · Memory saved`)]} />)
    await advance(0)
    expect(view.container.textContent).toContain('Memory saved')
    expect(phase(view.container)).toBe('settled')
  })

  it('does not replay when switching chats away and back', async () => {
    markReviewArrival('review-summary-1')
    const view = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(1000)
    view.rerender(<Chat messages={[systemMessage('other-chat-1', 'review:Self-improvement review: Memory updated')]} />)
    view.rerender(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    expect(phase(view.container)).toBe('settled')
  })

  it('does not play a review that arrived in a background chat and is opened later', async () => {
    markReviewArrival('review-summary-1')

    await advance(5000)
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    expect(phase(container)).toBe('settled')
  })

  it('renders the finished row immediately under prefers-reduced-motion', () => {
    reducedMotion = true
    markReviewArrival('review-summary-1')
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    expect(phase(container)).toBe('settled')
    expect(sparkles(container)).toBeNull()
  })

  it('renders the finished row immediately while renderer animations are paused', () => {
    documentRoot().setAttribute(PAUSED, '')
    markReviewArrival('review-summary-1')
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    expect(phase(container)).toBe('settled')
    expect(sparkles(container)).toBeNull()
  })

  it('settles at once — and for good — when renderer animations pause mid-flight', async () => {
    markReviewArrival('review-summary-1')
    const view = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(250)
    expect(phase(view.container)).toBe('playing')

    documentRoot().setAttribute(PAUSED, '')
    await advance(0)
    expect(phase(view.container)).toBe('settled')
    expect(sparkles(view.container)).toBeNull()

    // Unpausing never resumes or replays it.
    documentRoot().removeAttribute(PAUSED)
    await advance(0)
    expect(phase(view.container)).toBe('settled')

    view.unmount()
    const again = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)
    expect(phase(again.container)).toBe('settled')
  })

  it('settles at once when reduced motion turns on mid-flight', async () => {
    markReviewArrival('review-summary-1')
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(120)
    act(() => setReducedMotion(true))

    expect(phase(container)).toBe('settled')

    act(() => setReducedMotion(false))
    expect(phase(container)).toBe('settled')
  })

  it('cancels its timers and frames on unmount mid-flight', async () => {
    // Control: whatever a settled row leaves behind (runtime/store timers) is not the entrance's.
    const control = render(<Chat messages={[systemMessage('review-summary-7', REVIEW)]} />)

    await advance(200)
    control.unmount()
    const leftByThread = vi.getTimerCount()
    await advance(5000)

    markReviewArrival('review-summary-1')
    const view = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    await advance(200)
    expect(phase(view.container)).toBe('playing')
    view.unmount()

    expect(vi.getTimerCount()).toBe(leftByThread)
  })

  it('keeps the real title and detail text readable throughout; decoration is aria-hidden', async () => {
    markReviewArrival('review-summary-1')
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)

    const check = () => {
      const title = container.querySelector('.review-entrance-title')!
      const detail = container.querySelector('.review-entrance-detail')!

      expect(title.textContent).toBe(LABEL)
      expect(detail.textContent).toBe(DETAIL)
      expect(title.closest('[aria-hidden="true"]')).toBeNull()
      expect(detail.closest('[aria-hidden="true"]')).toBeNull()
      // Decoration contributes no text and no announcements.
      expect(row(container)!.textContent).toBe(`${LABEL} ${DETAIL}`)
      expect(container.querySelector('[aria-live]')).toBeNull()
      expect(container.querySelector('[role="status"], [role="alert"]')).toBeNull()
    }

    check()
    expect(sparkles(container)!.getAttribute('aria-hidden')).toBe('true')

    for (const step of [100, 250, 300, 300]) {
      await advance(step)
      check()
    }

    expect(phase(container)).toBe('settled')
  })

  it('reaches the review branch through the full thread', () => {
    function FullThread() {
      const runtime = useExternalStoreRuntime<ThreadMessage>({
        messages: [systemMessage('review-summary-1', REVIEW)],
        isRunning: false,
        onNew: async () => {}
      })

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <Thread />
        </AssistantRuntimeProvider>
      )
    }

    markReviewArrival('review-summary-1')
    const { container } = render(<FullThread />)

    expect(phase(container)).toBe('playing')
  })

  it('offers Review changes only when the review points at the pending-memory command', () => {
    const { getByRole, unmount } = render(
      <Chat
        messages={[
          systemMessage(
            'memory-review-1',
            'review:Memory review: 2 writes need approval — run /memory pending to review'
          )
        ]}
      />
    )

    fireEvent.click(getByRole('button', { name: 'Review changes' }))
    expect($pendingMemoryDialog.get().open).toBe(true)
    closePendingMemoryDialog()
    unmount()

    const second = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)
    expect(second.queryByRole('button', { name: 'Review changes' })).toBeNull()
  })
})

describe('other system rows are untouched', () => {
  it.each([
    ['steer', 'steer:rerun tests'],
    ['slash', 'slash:/model\nmodel changed'],
    ['plain', 'Review saved.'],
    ['review-looking prose', 'reviewed: nothing']
  ])('%s rows never carry the entrance, even when marked as arriving', (_, text) => {
    markReviewArrival('system-1')
    const { container } = render(<Chat messages={[systemMessage('system-1', text)]} />)

    expect(row(container)).toBeNull()
    expect(container.querySelector('.review-entrance, [data-slot="review-entrance-sparkles"]')).toBeNull()
  })
})
