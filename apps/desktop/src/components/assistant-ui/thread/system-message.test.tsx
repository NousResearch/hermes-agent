import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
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

function Harness({ text, asyncResult }: { text: string; asyncResult?: string }) {
  const message = {
    id: 'system-1',
    role: 'system',
    content: [{ type: 'text', text }],
    createdAt: timestamp,
    metadata: { custom: { timelineTimestamp: timestamp.getTime() / 1000, asyncResult } }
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

const FAILED_TURN_NOTICE = 'Your request was not processed. Send it again if you still want me to carry it out.'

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

/** Exact class tokens of an element — membership, never substring (#127150 review). */
const classTokensOf = (element: Element) => element.className.split(/\s+/)

/** The one block per report line the multiline branches render. The block +
 *  pre-wrap pair is unique to them: the timestamp's own `block` must not match. */
const reportLineSpans = (container: HTMLElement) => [
  ...container.querySelectorAll<HTMLElement>('[data-role="system"] span.block.whitespace-pre-wrap')
]

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $cronRunReadOnlyVerdicts.set(new Map())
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

  it('gives multiline reports the full reading-column layout as exact class tokens', () => {
    const { container } = render(
      <Harness
        text={'slash:/memory pending\n  abc123 [auto]  staged memory entry\n      replaces entry: ' + 'x'.repeat(120)}
      />
    )
    const row = container.querySelector('[data-role="system"]')!

    expect(row.getAttribute('data-multiline')).toBe('true')
    expect(classTokensOf(row)).toEqual(
      expect.arrayContaining([
        'px-2',
        'py-0.5',
        'w-full',
        'max-w-full',
        'self-start',
        'pl-(--message-text-indent)',
        'text-sm',
        'leading-6',
        'text-muted-foreground'
      ])
    )
    expect(classTokensOf(row)).not.toContain('w-[60%]')
  })

  it('keeps a single-line status in the compact centered column without the multiline marker', () => {
    const { container } = render(<Harness text={'slash:/model\nmodel changed'} />)
    const row = container.querySelector('[data-role="system"]')!
    const tokens = classTokensOf(row)

    expect(row.hasAttribute('data-multiline')).toBe(false)
    expect(tokens).toEqual(
      expect.arrayContaining([
        'w-[60%]',
        'max-w-[44rem]',
        'self-center',
        'text-[0.6875rem]',
        'leading-5',
        'text-muted-foreground/60',
        'text-center'
      ])
    )
    expect(tokens).not.toContain('text-sm')
    expect(tokens).not.toContain('w-full')
  })

  it('renders plain multiline system text as per-line blocks with the entry indents as hanging indents', () => {
    const { container } = render(
      <Harness
        text={
          'Memory update queued:\n  abc123 [auto]  staged memory entry\n      replaces entry: abc122\n\nsecond paragraph'
        }
      />
    )
    const row = container.querySelector('[data-role="system"]')!

    expect(row.getAttribute('data-multiline')).toBe('true')
    const lines = reportLineSpans(container)

    expect(lines).toHaveLength(4)
    // write_approval_commands.py emits two-space entries and six-space
    // sub-entries; each line's leading-space count becomes its hanging indent
    // (padding-left: Nch; text-indent: -Nch) so a wrapped continuation aligns
    // with the entry's text start.
    expect(lines.map(line => line.style.paddingLeft)).toEqual(['', '2ch', '6ch', ''])
    expect(lines.map(line => line.style.textIndent)).toEqual(['', '-2ch', '-6ch', ''])
    // Leading spaces stay in the text: copy keeps the emitted shape verbatim.
    expect(lines[1].textContent).toBe('  abc123 [auto]  staged memory entry')
    // A blank line's block would collapse to zero height; it renders a <br>.
    expect(row.querySelectorAll('br')).toHaveLength(1)
  })

  it('renders slash report lines as per-line hanging-indent blocks too', () => {
    const { container } = render(
      <Harness
        text={
          'slash:/memory status\nPending writes:\n  abc123 [auto]  staged memory entry\n      replaces entry: abc122 old text'
        }
      />
    )
    const row = container.querySelector('[data-role="system"]')!

    expect(row.getAttribute('data-multiline')).toBe('true')
    expect(row.hasAttribute('data-tabular')).toBe(false)
    expect(reportLineSpans(container).map(line => line.style.paddingLeft)).toEqual(['', '2ch', '6ch'])
  })

  it('marks a usage-window gauge report as tabular and keeps its meta-step face', () => {
    const output =
      'Session Token Usage\nInput tokens:                 13,527\n\nNous Plan\nToday  [||        ]  20% used'
    const { container } = render(<Harness text={`slash:/usage\n${output}`} />)
    const row = container.querySelector('[data-role="system"]')!

    expect(row.getAttribute('data-multiline')).toBe('true')
    expect(row.getAttribute('data-tabular')).toBe('true')
    const tokens = classTokensOf(reportLineSpans(container)[0])

    expect(tokens).toEqual(expect.arrayContaining(['font-mono', 'block', 'whitespace-pre-wrap']))
  })
})

describe('slash output face', () => {
  const body = (container: HTMLElement) => container.querySelector('[data-role="system"] .whitespace-pre-wrap')

  it('keeps column-padded output without a plan gauge in the default face', () => {
    const { container } = render(
      <Harness text={'slash:/usage\nSession Token Usage\nInput tokens:                 13,527'} />
    )

    expect(classTokensOf(body(container)!)).not.toContain('font-mono')
  })

  it('renders a usage-window /usage block (plan gauges) monospace', () => {
    const output =
      'Session Token Usage\nInput tokens:                 13,527\n\nNous Plan\nToday  [||        ]  20% used'
    const { container } = render(<Harness text={`slash:/usage\n${output}`} />)

    expect(classTokensOf(body(container)!)).toContain('font-mono')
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
    const { queryByRole } = render(<RetryHarness notice={empty} onRetryFailedTurn={onRetryFailedTurn} />)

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

describe('the multiline report rules in redesign.css', () => {
  const redesignCss = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), 'redesign.css'), 'utf8')

  it('scopes a portal body-size rule to the multiline marker', () => {
    const rule =
      redesignCss.match(
        /:root\[data-shell='portal'\] \[data-slot='aui_system-message-root'\]\[data-multiline='true'\] \{[^}]*\}/
      )?.[0] ?? ''

    expect(rule).not.toBe('')
    expect(rule).toContain('font-size: var(--portal-conversation-body-size)')
    expect(rule).toContain('color: var(--ui-text-secondary)')
  })

  it('keeps the tabular gauge block at the meta floor it was drawn at', () => {
    const rule = redesignCss.match(/\[data-multiline='true'\]\[data-tabular='true'\] \{[^}]*\}/)?.[0] ?? ''

    expect(rule).not.toBe('')
    expect(rule).toContain('font-size: var(--portal-conversation-meta-size)')
    expect(rule).toContain('color: var(--ui-text-tertiary)')
  })

  it('leaves the compact one-line-notice floor for unmarked system rows untouched', () => {
    const rule =
      redesignCss.match(/:root\[data-shell='portal'\] \[data-slot='aui_system-message-root'\] \{[^}]*\}/)?.[0] ?? ''

    expect(rule).not.toBe('')
    expect(rule).toContain('font-size: var(--portal-conversation-meta-size)')
    expect(rule).toContain('color: var(--ui-text-tertiary)')
  })
})

describe('multiline reports under the portal shell', () => {
  // jsdom keeps var() declarations verbatim in computed color, so injecting the
  // real stylesheet proves the cascade: the scoped multiline rule must beat the
  // one-line-notice floor by specificity, exactly as it must in the portal.
  // The rendered px size (calc resolution) is browser work — the
  // transcript-text-scale e2e covers the portal shell in CI.
  const redesignCss = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), 'redesign.css'), 'utf8')

  afterEach(() => {
    delete window.document.documentElement.dataset.shell
  })

  it('colors a multiline report at the readable secondary ink, not the notice floor', () => {
    window.document.documentElement.dataset.shell = 'portal'
    const { container } = render(
      <>
        <style>{redesignCss}</style>
        <Harness text={'slash:/memory status\nPending writes:\n  abc123 [auto]  staged memory entry'} />
      </>
    )
    const row = container.querySelector('[data-role="system"][data-multiline="true"]')!

    expect(row).toBeTruthy()
    expect(getComputedStyle(row).color).toBe('var(--ui-text-secondary)')
  })

  it('keeps a single-line status at the tertiary notice floor', () => {
    window.document.documentElement.dataset.shell = 'portal'
    const { container } = render(
      <>
        <style>{redesignCss}</style>
        <Harness text={'slash:/model\nmodel changed'} />
      </>
    )
    const row = container.querySelector('[data-role="system"]')!

    expect(row.hasAttribute('data-multiline')).toBe(false)
    expect(getComputedStyle(row).color).toBe('var(--ui-text-tertiary)')
  })

  it('keeps the tabular gauge block at the tertiary notice floor', () => {
    window.document.documentElement.dataset.shell = 'portal'
    const output =
      'Session Token Usage\nInput tokens:                 13,527\n\nNous Plan\nToday  [||        ]  20% used'
    const { container } = render(
      <>
        <style>{redesignCss}</style>
        <Harness text={`slash:/usage\n${output}`} />
      </>
    )
    const row = container.querySelector('[data-role="system"][data-tabular="true"]')!

    expect(row).toBeTruthy()
    expect(getComputedStyle(row).color).toBe('var(--ui-text-tertiary)')
  })
})
