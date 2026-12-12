import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  AssistantRuntimeProvider,
  type ThreadMessage,
  ThreadPrimitive,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { markReviewArrival, resetReviewEntrancesForTests } from '@/lib/review-entrance'
import { $displayTimestamps } from '@/store/display-timestamps'

import { stubThreadEnvironment } from '../test-utils'

import { REVIEW_ENTRANCE_TIMING, reviewSweepEdges, sparkleLifetime, sparkleSpawnRate } from './review-note'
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
  it('plays once for a newly arriving review with the specified phase timing', async () => {
    markReviewArrival('review-summary-1')
    const { container } = render(<Chat messages={[systemMessage('review-summary-1', REVIEW)]} />)
    const style = row(container)!.style

    expect(phase(container)).toBe('playing')
    expect(style.getPropertyValue('--review-entrance-offset')).toBe('0ms')
    // Icon: 0–200ms fade.
    expect(style.getPropertyValue('--review-entrance-icon-delay')).toBe('0ms')
    expect(style.getPropertyValue('--review-entrance-icon-duration')).toBe('200ms')
    // Title: the sweep starts at 35ms, before the icon has finished.
    expect(style.getPropertyValue('--review-entrance-sweep-delay')).toBe('35ms')
    expect(REVIEW_ENTRANCE_TIMING.titleSweep.delay).toBeLessThan(REVIEW_ENTRANCE_TIMING.iconFade.duration)
    expect(style.getPropertyValue('--review-entrance-sweep-easing')).toMatch(/^linear\(0 0%, .*1 100%\)$/)
    // Details: 550–950ms, one unit, while the last letters still shimmer.
    expect(style.getPropertyValue('--review-entrance-detail-delay')).toBe('550ms')
    expect(style.getPropertyValue('--review-entrance-detail-duration')).toBe('400ms')
    expect(REVIEW_ENTRANCE_TIMING.detailFade.delay).toBeLessThan(REVIEW_ENTRANCE_TIMING.sparkleSettle)
    expect(sparkles(container)).not.toBeNull()

    await advance(949)
    expect(phase(container)).toBe('playing')

    await advance(1)
    expect(phase(container)).toBe('settled')
    expect(sparkles(container)).toBeNull()
    expect(row(container)!.style.getPropertyValue('--review-entrance-offset')).toBe('')
  })

  it('carries the title sweep across the title over ~480ms from 35ms, then lets the band settle', () => {
    expect(reviewSweepEdges(0)).toEqual({ lead: 0, trail: -0.22 })
    expect(reviewSweepEdges(35).lead).toBe(0)

    // Monotonic left-to-right front.
    let previous = -1

    for (let t = 35; t <= 700; t += 5) {
      const { lead } = reviewSweepEdges(t)
      expect(lead).toBeGreaterThanOrEqual(previous)
      previous = lead
    }

    // Leading edge reaches the end of the title ~480ms after it starts…
    expect(reviewSweepEdges(35 + 480).lead).toBeGreaterThan(0.95)
    expect(reviewSweepEdges(35 + 480).lead).toBeLessThan(1.05)
    // …and the dithered trailing band has cleared the last letter well before the details finish.
    expect(reviewSweepEdges(650).trail).toBe(1)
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
      expect(row(container)!.textContent).toBe(`${LABEL}${DETAIL}`)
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

  it('keeps the existing resting markup: glyph, wording, legendary classes and layout', () => {
    const { container } = render(<Chat messages={[systemMessage('review-summary-7', REVIEW)]} />)
    const root = row(container)!

    expect(root.getAttribute('data-role')).toBe('system')
    expect(root.getAttribute('data-slot')).toBe('aui_system-message-root')

    for (const token of ['flex', 'w-full', 'min-w-0', 'max-w-full', 'items-start', 'gap-1.5', 'self-start', 'py-0.5']) {
      expect(root.classList.contains(token)).toBe(true)
    }

    const [glyph, title, detail] = Array.from(root.children) as HTMLElement[]

    expect(glyph.classList.contains('tool-memory-legendary-glyph')).toBe(true)
    expect(glyph.querySelector('svg, i, span')).not.toBeNull()
    expect(title.classList.contains('tool-memory-legendary-title')).toBe(true)
    expect(title.classList.contains('shrink-0')).toBe(true)
    expect(title.classList.contains('text-transparent')).toBe(true)
    expect(detail.classList.contains('tool-memory-legendary-meta')).toBe(true)
    expect(detail.classList.contains('wrap-anywhere')).toBe(true)
    expect(root.children).toHaveLength(3)
  })

  it('reaches the review branch through the full Thread', () => {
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

  it('scopes every entrance rule to the review row so shared memory-tool rows cannot change', () => {
    const css = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), 'review-note.css'), 'utf8')
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/url\([^)]*\)/g, 'url()')

    // Every style rule's selector names the review row; nothing restyles .tool-memory-legendary-* globally.
    const selectors = [...css.matchAll(/(^|})\s*([^{}@]+?)\s*\{/g)]
      .map(match => match[2].trim())
      .filter(selector => selector && !/^(from|to|\d+%)$/.test(selector) && !selector.startsWith('--'))

    expect(selectors.length).toBeGreaterThan(0)

    for (const selector of selectors) {
      expect(selector).toMatch(/review-entrance/)
      expect(selector).not.toMatch(/^\.tool-memory-legendary/)
    }
  })

  it('tapers sparkle spawns and caps sparkle lifetimes so no glitter survives past sparkleSettle', () => {
    const deadline = REVIEW_ENTRANCE_TIMING.sparkleSettle
    const sweepEnd = REVIEW_ENTRANCE_TIMING.titleSweep.delay + REVIEW_ENTRANCE_TIMING.titleSweep.cross * 1.22

    expect(sparkleSpawnRate(REVIEW_ENTRANCE_TIMING.titleSweep.delay - 1)).toBe(0)
    expect(sparkleSpawnRate(sweepEnd)).toBeGreaterThan(0)
    expect(sparkleSpawnRate(sweepEnd + 10)).toBeGreaterThan(0)
    expect(sparkleSpawnRate(sweepEnd + 10)).toBeLessThan(sparkleSpawnRate(sweepEnd))
    expect(sparkleSpawnRate(deadline - 90)).toBe(0)
    expect(sparkleSpawnRate(deadline)).toBe(0)

    for (let t = 0; t <= deadline + 50; t += 15) {
      for (const sample of [0, 0.5, 1]) {
        const life = sparkleLifetime(t, sample)

        expect(life).toBeGreaterThanOrEqual(0)

        if (life > 0) {
          expect(t + life).toBeLessThanOrEqual(deadline)
        }
      }
    }
  })
})
