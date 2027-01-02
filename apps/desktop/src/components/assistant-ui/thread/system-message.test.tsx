import { readdirSync, readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import type { ReplySegment } from '@hermes/shared'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $displayTimestamps } from '@/store/display-timestamps'
import { $cronRunReadOnlyVerdicts, readOnlyRuntimeIdFor, recordCronRunVerdict } from '@/store/read-only-transcript'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

// Timeline timestamps render only when `display.timestamps` is enabled.
$displayTimestamps.set(true)

const timestamp = new Date('2026-05-01T00:00:00.000Z')
stubThreadEnvironment()

function Harness({
  text,
  asyncResult,
  slashSegments
}: {
  text: string
  asyncResult?: string
  slashSegments?: ReplySegment[]
}) {
  const message = {
    id: 'system-1',
    role: 'system',
    content: [{ type: 'text', text }],
    createdAt: timestamp,
    metadata: { custom: { timelineTimestamp: timestamp.getTime() / 1000, asyncResult, slashSegments } }
  } as unknown as ThreadMessage

  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [message],
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

function SlashHarness({ text, extraMessages = [] }: { text: string; extraMessages?: ThreadMessage[] }) {
  const slashMessage = {
    id: 'system-slash',
    role: 'system',
    content: [{ type: 'text', text }],
    createdAt: timestamp,
    metadata: { custom: {} }
  } as unknown as ThreadMessage

  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [slashMessage, ...extraMessages],
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

const FAILED_TURN_NOTICE =
  'Your request was not processed. Send it again if you still want me to carry it out.'

const noticeMessage = (): ThreadMessage =>
  ({
    id: 'notice-1',
    role: 'system',
    content: [{ type: 'text', text: FAILED_TURN_NOTICE }],
    createdAt: timestamp,
    metadata: {
      custom: {
        failedTurnRetry: { prompt: 'do the thing', attachmentRefs: ['@file:/tmp/brief.pdf'] }
      }
    }
  }) as unknown as ThreadMessage

function RetryHarness({
  extraMessages = [],
  isDisabled = false,
  isRunning = false,
  notice = noticeMessage(),
  onRetryFailedTurn
}: {
  extraMessages?: ThreadMessage[]
  isDisabled?: boolean
  isRunning?: boolean
  notice?: ThreadMessage
  onRetryFailedTurn: (parentId: string | null) => Promise<void> | void
}) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [notice, ...extraMessages],
    isDisabled,
    isRunning,
    onNew: async () => {},
    onReload: async parentId => {
      await onRetryFailedTurn(parentId)
    }
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread onRetryFailedTurn={onRetryFailedTurn} />
    </AssistantRuntimeProvider>
  )
}

function laterTurnMessages(): ThreadMessage[] {
  return [
    {
      id: 'user-2',
      role: 'user',
      content: [{ type: 'text', text: 'a newer prompt' }],
      createdAt: timestamp,
      metadata: { custom: { attachmentRefs: [] } }
    } as unknown as ThreadMessage,
    {
      id: 'assistant-2',
      role: 'assistant',
      content: [{ type: 'text', text: 'a newer reply' }],
      createdAt: timestamp,
      status: { type: 'complete', reason: 'stop' },
      metadata: { custom: {} }
    } as unknown as ThreadMessage
  ]
}

function expectTimestampSeparated(container: HTMLElement, precedingText: string) {
  const row = container.querySelector('[data-role="system"]')
  const stamp = row?.querySelector('[data-slot="timeline-timestamp"]')?.textContent

  expect(stamp).toBeTruthy()
  expect(row?.textContent).toContain(`${precedingText} ${stamp}`)
}

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $cronRunReadOnlyVerdicts.set(new Map())
})

const DUMP = [
  'Approved 5 memory write(s).',
  'Agent notes: 456 → 239 of 2,200 characters (1,961 free)',
  'Still waiting for approval: 0',
  ...Array.from({ length: 10 }, (_, n) => `line ${n + 4}`)
].join('\n')

/** jsdom measures every block as 0 tall; this one reports a tall one. */
class TallResizeObserver {
  constructor(private readonly callback: ResizeObserverCallback) {}

  observe(target: Element) {
    if (!target.classList.contains('scrollbar-overlay')) {
      return
    }

    Object.defineProperty(target, 'scrollHeight', { configurable: true, value: 260 })
    this.callback([{ target } as ResizeObserverEntry], this as unknown as ResizeObserver)
  }

  unobserve() {}
  disconnect() {}
}

function SlashHarness({ movedOn }: { movedOn: boolean }) {
  const slash = {
    id: 'slash-1',
    role: 'system',
    content: [{ type: 'text', text: `slash:/memory approve all\n${DUMP}` }],
    createdAt: timestamp,
    metadata: { custom: {} }
  } as unknown as ThreadMessage

  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: movedOn ? [slash, ...laterTurnMessages()] : [slash],
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

// #174384: a command's long answer stayed fully open for the rest of the chat, with no way to fold it.
describe('long command output', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('is open until the next message, then folds in place, and the reader can open and fold it', async () => {
    vi.stubGlobal('ResizeObserver', TallResizeObserver)
    const { container, findByRole, getByRole, queryByRole, rerender } = render(<SlashHarness movedOn={false} />)

    expect(getByRole('button', { name: 'Collapse' })).toBeTruthy()

    rerender(<SlashHarness movedOn />)
    fireEvent.click(await findByRole('button', { name: 'Expand' }))
    fireEvent.click(getByRole('button', { name: 'Collapse' }))
    expect(queryByRole('button', { name: 'Collapse' })).toBeNull()

    // Folded, the preview starts at the summary and fades into whatever it lies on, without a colour of its own.
    const preview = container.querySelector('[data-slot="aui_command-output"] .scrollbar-overlay')!
    expect(preview.textContent?.trimStart().startsWith('Approved 5 memory write(s).')).toBe(true)
    expect(preview.className).toContain('mask-b-from-')
    expect(container.querySelector('[data-slot="aui_command-output"] [class*="ui-chat-surface-background"]')).toBeNull()

    // Folding hides nothing from search or copy, and the row keeps its place above the later turn.
    const text = container.textContent ?? ''
    expect(text).toContain('line 13')
    expect(text.indexOf('line 13')).toBeLessThan(text.indexOf('a newer prompt'))
  })
})

describe('background report inline code', () => {
  // The report body is the same `aui-md prose` markdown renderer the
  // assistant turn uses, rendered with no assistant/room slot ancestor. The
  // real stylesheet's cascade must still reach its `<code>`, or Tailwind
  // Typography's fixed near-black ink wins on every dark theme (#107486).
  const stylesheet = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../../../styles.css'), 'utf8')

  it('themes inline code in an opened report with the chat inline-code tokens', () => {
    const { container, getByRole } = render(
      <>
        <style>{stylesheet}</style>
        <Harness asyncResult="run `discover_models` first" text="1 background agent finished" />
      </>
    )

    fireEvent.click(getByRole('button', { name: '1 background agent finished' }))
    const code = container.querySelector('[data-role="system"] :not(pre) > code')
    expect(code).toBeTruthy()
    const style = getComputedStyle(code as Element)

    expect(style.color).toBe('var(--ui-inline-code-foreground)')
    expect(style.background).toBe('var(--ui-inline-code-background)')
  })
})

describe('background report disclosure', () => {
  it('keeps result bodies out of the transcript until opened and removes them when collapsed', () => {
    const report = '{"blockers":[{"title":"Local-model readiness uses the wrong endpoint"}]}'
    const { container, getByRole } = render(<Harness asyncResult={report} text="2 background agents finished" />)

    expect(container.textContent).not.toContain('blockers')
    expectTimestampSeparated(container, '2 background agents finished')
    const toggle = getByRole('button', { name: '2 background agents finished' })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle)
    expect(toggle.getAttribute('aria-expanded')).toBe('true')
    expect(container.textContent).toContain(report)

    fireEvent.click(toggle)
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(container.textContent).not.toContain('blockers')
  })

  it('renders a long cron report at full height instead of trapping it in a scroll box', () => {
    const report = Array.from({ length: 120 }, (_, index) => `report line ${index + 1}`).join('\n')
    const { container, getByRole } = render(<Harness asyncResult={report} text="Cron job Nightly digest" />)
    const toggle = getByRole('button', { name: 'Cron job Nightly digest' })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')

    fireEvent.click(toggle)
    expect(toggle.getAttribute('aria-expanded')).toBe('true')

    const body = container.querySelector('[data-slot="aui_background-report"]')
    expect(body).toBeTruthy()
    expect(body!.textContent).toContain('report line 120')
    expect(body!.className).not.toContain('max-h-')
    expect(body!.className).not.toContain('overflow-auto')

    fireEvent.click(toggle)
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(container.textContent).not.toContain('report line 120')
  })
})

describe('self-improvement review row', () => {
  // The label/detail split must survive a localized summary.
  const label = (container: HTMLElement) => container.querySelector('.tool-memory-legendary-title')?.textContent
  const detail = (container: HTMLElement) => container.querySelector('.tool-memory-legendary-meta')?.textContent

  it('splits an English summary at its ASCII colon', () => {
    const { container } = render(<Harness text={"review:Self-improvement review: skill 'theme' patched"} />)

    expect(label(container)).toBe('Self-improvement review')
    expect(detail(container)).toBe("skill 'theme' patched")
  })

  it('splits a Chinese summary at its full-width colon', () => {
    const { container } = render(<Harness text={"review:自我改进回顾：技能 'theme' 已修补"} />)

    expect(label(container)).toBe('自我改进回顾')
    expect(detail(container)).toBe("技能 'theme' 已修补")
  })

  // Every bundled language's own sentence, with both colons in the summary too.
  const LOCALES = resolve(dirname(fileURLToPath(import.meta.url)), '../../../../../../locales')
  const SUMMARY = "Skill 'theme' (a: b) · 技能：c"

  const templates = readdirSync(LOCALES).flatMap(file => {
    const line = /^[a-z-]+\.yaml$/.test(file)
      ? /^ {4}summary_callback: "(.+)"$/m.exec(readFileSync(resolve(LOCALES, file), 'utf8'))
      : null

    return line ? [[file, line[1]!] as const] : []
  })

  it('covers the bundled languages', () => expect(templates.length).toBeGreaterThanOrEqual(17))

  it.each(templates)('splits the sentence of %s before its summary', (_file, template) => {
    // As the review.summary event stores it: without the leading emoji.
    const text = template.replace('{summary}', SUMMARY).replace(/^[^\p{L}\p{N}]+/u, '')
    const { container } = render(<Harness text={`review:${text}`} />)

    expect(detail(container)).toBe(SUMMARY)
    expect(label(container)).toBe(text.slice(0, text.indexOf(SUMMARY)).replace(/\s*[:：]\s*$/, ''))
  })

  it('lets a line without a colon wrap', () => {
    const { container } = render(<Harness text="review:Memory updated" />)

    expect(label(container)).toBe('Memory updated')
    expect(container.querySelector('.tool-memory-legendary-title')?.className).not.toContain('shrink-0')
  })
})

describe('system message timestamp text separation', () => {
  it('separates an ordinary system row timestamp in accessible and copied text', () => {
    const { container } = render(<Harness text="Review saved." />)

    expectTimestampSeparated(container, 'Review saved.')
  })

  it('separates a slash-status timestamp in accessible and copied text', () => {
    const { container } = render(<Harness text={'slash:/model\nmodel changed'} />)

    expectTimestampSeparated(container, 'model changed')
  })

  it('separates a steer timestamp in accessible and copied text', () => {
    const { container } = render(<Harness text="steer:rerun tests" />)

    expectTimestampSeparated(container, 'rerun tests')
  })
})

describe('slash output styles', () => {
  const HOSTILE = '**b** _i_ `c` [x](https://e.com) ![p](u)'

  it('sets the runs the gateway styled and never reads a title for formatting', () => {
    const { container } = render(
      <Harness
        slashSegments={[
          { style: 'strong', text: 'Title:' },
          { text: ` ${HOSTILE}\n` },
          { style: 'em', text: '(takes effect on next message)' }
        ]}
        text={`slash:/status\nTitle: ${HOSTILE}\n(takes effect on next message)`}
      />
    )

    const row = container.querySelector('[data-role="system"]')!

    expect(row.querySelector('strong')?.textContent).toBe('Title:')
    expect(row.querySelector('em')?.textContent).toBe('(takes effect on next message)')
    expect(row.querySelector('code, img')).toBeNull()
    expect(row.textContent).toContain(`Title: ${HOSTILE}\n(takes effect`)
  })

  it.each(
    ['www.example.com', 'https://example.com/a', '[x](https://example.com)', '![x](https://example.com/i.png)'].flatMap(
      address => (['strong', 'em', 'code', undefined] as const).map(style => [address, style] as const)
    )
  )('leaves %s in a name as typed (%s)', (address, style) => {
    const { container } = render(
      <Harness
        slashSegments={[{ text: 'Title: ' }, { style, text: `Tea ${address}` }]}
        text={`slash:/title\nTitle: Tea ${address}`}
      />
    )

    expect(container.querySelector('a, img')).toBeNull()
    expect(container.textContent).toContain(`Title: Tea ${address}`)
  })

  it("keeps Hermes' own billing address clickable, and only a web address", () => {
    const { container } = render(
      <Harness
        slashSegments={[
          { text: 'Top up: ' },
          { style: 'link', text: 'https://portal.example.com/billing?topup=open' },
          { style: 'link', text: 'file:///etc/hosts' }
        ]}
        text={'slash:/usage\nTop up: https://portal.example.com/billing?topup=open'}
      />
    )

    expect([...container.querySelectorAll('a')].map(a => a.getAttribute('href'))).toEqual([
      'https://portal.example.com/billing?topup=open'
    ])
  })

  it('leaves an answer without styled runs as it came', () => {
    const { container } = render(<Harness text={'slash:/debug\n**raw** agent_log\nsee https://example.com/log'} />)

    expect(container.querySelector('strong, em, code')).toBeNull()
    expect(container.textContent).toContain('**raw** agent_log')
    expect(container.querySelector('a')?.getAttribute('href')).toBe('https://example.com/log')
  })
})

describe('slash output face', () => {
  const body = (container: HTMLElement) => container.querySelector('[data-role="system"] .whitespace-pre-wrap')

  it('keeps column-padded output without a plan gauge in the default face', () => {
    const { container } = render(
      <Harness text={'slash:/usage\nSession Token Usage\nInput tokens:                 13,527'} />
    )

    expect(body(container)?.className).not.toContain('font-mono')
  })

  it('renders a usage-window /usage block (plan gauges) monospace', () => {
    const output =
      'Session Token Usage\nInput tokens:                 13,527\n\nNous Plan\nToday  [||        ]  20% used'
    const { container } = render(<Harness text={`slash:/usage\n${output}`} />)

    expect(body(container)?.className).toContain('font-mono')
  })
})

describe('slash-status expiry', () => {
  const SLASH_TEXT = 'slash:/model\nmodel changed to the new default'

  it('keeps the freshest slash result visible while nothing newer has been asked', () => {
    const { container } = render(<SlashHarness text={SLASH_TEXT} />)

    expect(container.textContent).toContain('model changed to the new default')
  })

  it('stops rendering a superseded slash result once a newer user message exists', () => {
    const { container } = render(
      <SlashHarness extraMessages={laterTurnMessages()} text={SLASH_TEXT} />
    )

    expect(container.textContent).not.toContain('model changed to the new default')
    expect(container.textContent).toContain('a newer prompt')
  })

  it('keeps a slash result when only assistant output follows it', () => {
    const assistantOnly: ThreadMessage[] = [laterTurnMessages()[1]]
    const { container } = render(<SlashHarness extraMessages={assistantOnly} text={SLASH_TEXT} />)

    expect(container.textContent).toContain('model changed to the new default')
  })

  it('leaves non-slash system rows visible after a newer user message', () => {
    const { container } = render(
      <SlashHarness extraMessages={laterTurnMessages()} text="Review saved." />
    )

    expect(container.textContent).toContain('Review saved.')
  })
})

describe('failed-turn retry notice', () => {
  it('makes only the resend phrase a button and retries once', () => {
    const onRetryFailedTurn = vi.fn(async () => {})
    const { getByRole, container } = render(<RetryHarness onRetryFailedTurn={onRetryFailedTurn} />)

    const button = getByRole('button', { name: 'Send it again' })

    expect(button.getAttribute('type')).toBe('button')
    expect(container.querySelector('[data-role="system"]')?.textContent).toContain(
      'Your request was not processed. Send it again if you still want me to carry it out.'
    )

    fireEvent.click(button)
    fireEvent.click(button)

    expect(onRetryFailedTurn).toHaveBeenCalledTimes(1)
  })

  it('leaves an older failed notice as plain informational text', () => {
    const onRetryFailedTurn = vi.fn(async () => {})
    const { queryByRole } = render(
      <RetryHarness extraMessages={laterTurnMessages()} onRetryFailedTurn={onRetryFailedTurn} />
    )

    expect(queryByRole('button', { name: 'Send it again' })).toBeNull()
  })

  it('leaves a read-only chat notice as plain text', () => {
    const onRetryFailedTurn = vi.fn(async () => {})
    const { queryByRole } = render(<RetryHarness isDisabled onRetryFailedTurn={onRetryFailedTurn} />)

    expect(queryByRole('button', { name: 'Send it again' })).toBeNull()
  })

  it('keeps a running thread notice as plain text instead of a disabled button', () => {
    const onRetryFailedTurn = vi.fn(async () => {})
    const { queryByRole } = render(<RetryHarness isRunning onRetryFailedTurn={onRetryFailedTurn} />)

    expect(queryByRole('button', { name: 'Send it again' })).toBeNull()
  })

  it('leaves a notice without prompt payload as plain text', () => {
    const onRetryFailedTurn = vi.fn(async () => {})
    const empty = { ...noticeMessage(), metadata: { custom: {} } } as unknown as ThreadMessage
    const { queryByRole } = render(
      <RetryHarness notice={empty} onRetryFailedTurn={onRetryFailedTurn} />
    )

    expect(queryByRole('button', { name: 'Send it again' })).toBeNull()
  })

  it('drops the offer when a cron run is resolved read-only after mount', () => {
    $selectedStoredSessionId.set('cron-run-1')
    const onRetryFailedTurn = vi.fn(async () => {})
    const { queryByRole } = render(<RetryHarness onRetryFailedTurn={onRetryFailedTurn} />)

    expect(queryByRole('button', { name: 'Send it again' })).not.toBeNull()

    act(() => recordCronRunVerdict('cron-run-1', true))

    expect(queryByRole('button', { name: 'Send it again' })).toBeNull()
  })

  it('leaves a read-only runtime notice as plain text', () => {
    $activeSessionId.set(readOnlyRuntimeIdFor('legacy-2'))
    const onRetryFailedTurn = vi.fn(async () => {})
    const { queryByRole } = render(<RetryHarness onRetryFailedTurn={onRetryFailedTurn} />)

    expect(queryByRole('button', { name: 'Send it again' })).toBeNull()
  })
})
