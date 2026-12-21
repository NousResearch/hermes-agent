import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'
import { toChatMessages } from '@/lib/chat-messages/hydration'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { TRANSCRIPT_DIRECTIVE_AREA } from '@/lib/transcript-directives'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

it('shows a successful structured cron report while keeping execution diagnostics separate', async () => {
  const content =
    "[ASYNC DELEGATION COMPLETE]\nTask: cron\n--- RESULT ---\nCron job 'Sample structured report' (sample-job) finished its manual run.\nResult: ok\nDelivery target: local\n--- JOB OUTPUT ---\n## Scheduled result\n\n**Structured body**"
  const rows: SessionMessage[] = [
    {
      role: 'user',
      content,
      timestamp: 1777593600,
      display_kind: 'async_delegation_complete',
      display_metadata: { display_text: '1 background agent finished' }
    }
  ]
  const { findByText, container } = render(<Harness rows={rows} />)
  await findByText('Structured body', { selector: '[data-streamdown="strong"]' })
  expect(container.querySelector('[data-slot="aui_scheduled-report"]')?.textContent).toContain(
    'Sample structured report'
  )
  expect(container.querySelector('details')?.textContent).toContain('Delivery target: local')
  expect(toChatMessages(rows)[0].role).toBe('system')
})

it('shows a failed delivery above the successful job output without opening diagnostics', async () => {
  const failure = 'Delivery target: telegram:123 (⚠ delivery FAILED: chat not found)'
  const content = `Cron job 'Nightly' (job) finished its manual run.\nResult: ok\n${failure}\n--- JOB OUTPUT ---\n**Saved locally**`
  const { container, findByText } = render(
    <Harness rows={[{ role: 'user', content, display_kind: 'async_delegation_complete' }]} />
  )
  await findByText('Saved locally', { selector: '[data-streamdown="strong"]' })
  const report = container.querySelector('[data-slot="aui_scheduled-report"]')
  expect(report?.textContent).toContain(failure)
  expect(report?.textContent).not.toContain('Cron delivery:')
})

it.each([
  { role: 'user', content: '**Ordinary user text**' },
  { role: 'user', content: 'Quoted: [Cron delivery: sample]\n**Not a delivery**' },
  { role: 'system', content: '[Cron delivery: sample]\n**Not a user mirror**' },
  { role: 'user', content: 'process output **not Markdown**', display_kind: 'process_complete' },
  {
    role: 'user',
    content:
      "Cron job 'Failed sample' (job) finished its manual run.\nResult: FAILED\n--- JOB OUTPUT ---\n**Partial output**",
    display_kind: 'async_delegation_complete'
  }
] satisfies SessionMessage[])('does not turn ordinary prompts or diagnostics into reports: $content', row => {
  const { container } = render(<Harness rows={[row]} />)
  expect(container.querySelector('[data-slot="aui_scheduled-report"]')).toBeNull()
})

it('keeps image references lifted by history hydration beside the report, including attachment-only deliveries', () => {
  const { container } = render(
    <Harness
      rows={[{ role: 'user', content: '[Cron delivery: Image sample]\n@image:/home/user/chart.png' }]}
    />
  )
  expect(container.querySelector('[data-slot="aui_scheduled-report"]')).toBeTruthy()
  expect(container.querySelector('[data-slot="aui_scheduled-report-attachments"]')).toBeTruthy()
})
it('does not promote report prose into a live plugin directive', () => {
  const dispose = registry.register({
    id: 'test:report-directive',
    area: TRANSCRIPT_DIRECTIVE_AREA,
    source: 'plugin:test',
    data: { name: 'report-test', render: () => <div data-testid="live-plugin">Live plugin</div> }
  })
  try {
    const { container } = render(
      <Harness rows={[{ role: 'user', content: '[Cron delivery: Untrusted report]\n::report-test' }]} />
    )
    expect(container.querySelector('[data-testid="live-plugin"]')).toBeNull()
    expect(container.textContent).toContain('::report-test')
  } finally {
    dispose()
  }
})

stubThreadEnvironment()
afterEach(cleanup)

const raw =
  '[Cron delivery: Daily sample report]\n## Priorities\n\n**Review the sample**\n\n- Read [source](https://example.com/source)\n\nMEDIA:/home/user/reports/sample.md'

function Harness({ rows }: { rows: SessionMessage[] }) {
  const messages = toChatMessages(rows).map(toRuntimeMessage)
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning: false,
    onNew: async () => {},
    onEdit: async () => {}
  })
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

it('renders a persisted legacy cron report with MEDIA preview without changing its raw user turn', async () => {
  const rows: SessionMessage[] = [{ role: 'user', content: raw, timestamp: 1777593600, row_id: 41 }]
  const { container, findByText, getByRole, findByRole } = render(<Harness rows={rows} />)
  await findByText('Review the sample', { selector: '[data-streamdown="strong"]' })
  expect(container.querySelector('h2')?.textContent).toBe('Priorities')
  expect(container.querySelector('a[href="https://example.com/source"]')).toBeTruthy()
  await findByText('sample.md')
  expect(container.querySelector('[data-slot="aui_scheduled-report"]')).toBeTruthy()
  const message = toRuntimeMessage(toChatMessages(rows)[0])
  expect(message.role).toBe('user')
  expect(message.content).toEqual(expect.arrayContaining([expect.objectContaining({ text: raw })]))
  expect(rows[0].content).toBe(raw)
  fireEvent.click(getByRole('button', { name: 'Edit message' }))
  // Contenteditable represents line breaks with DOM blocks, not text nodes.
  expect((await findByRole('textbox', { name: 'Edit message' })).textContent).toBe(raw.replace(/\n/g, ''))
})
