import { expect, it } from 'vitest'

import { chatMessagesEquivalent } from '@/app/session/hooks/use-session-actions/message-equivalence'
import { responseMessageRole } from '@/components/assistant-ui/thread/response-group'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'

import { toChatMessages } from './hydration'
import { scheduledReportField } from './scheduled-report'

const summary =
  "Cron job 'Sample' (job) finished its manual run.\nResult: ok\nDelivery target: local\n--- JOB OUTPUT ---\n**Report**\n--- RESULT ---\nTail"

it('keeps result-like text inside the report and leaves batches and failed runs alone', () => {
  const row = {
    role: 'user' as const,
    display_kind: 'async_delegation_complete',
    content: `[ASYNC DELEGATION COMPLETE — sample]\n--- RESULT ---\n${summary}`
  }
  expect(scheduledReportField(row).scheduledReport?.body).toContain('--- RESULT ---\nTail')
  expect(scheduledReportField({ ...row, content: summary.replace('Result: ok', 'Result: FAILED') })).toEqual({})
  expect(
    scheduledReportField({ ...row, content: `[ASYNC DELEGATION BATCH COMPLETE]\n--- RESULT ---\n${summary}` })
  ).toEqual({})
})

it('captures full diagnostics when job title contains delimiter text and strips CRLF transcript footers', () => {
  const row = {
    role: 'user' as const,
    display_kind: 'async_delegation_complete',
    content:
      "Cron job 'Check --- JOB OUTPUT ---' (job) finished its manual run.\r\nResult: ok\r\nDelivery target: telegram:1 (⚠ delivery FAILED: timeout)\r\n--- JOB OUTPUT ---\r\n**Done**\r\nFull live transcript (complete tool/assistant trace): /tmp/trace.log\r\n\r\n"
  }
  const parsed = scheduledReportField(row).scheduledReport
  expect(parsed?.diagnostics).toContain('delivery FAILED: timeout')
  expect(parsed?.body).toBe('**Done**')
  expect(
    scheduledReportField({
      ...row,
      content:
        "Cron job 'Empty' (job) finished its manual run.\nResult: ok\n--- JOB OUTPUT ---\n   \nFull live transcript (complete tool/assistant trace): /tmp/trace.log\n"
    })
  ).toEqual({})
})

it('reconciles report changes structurally without repainting identical reopened reports', () => {
  const [message] = toChatMessages([{ role: 'user', display_kind: 'async_delegation_complete', content: summary }])
  const report = message.scheduledReport!
  expect(chatMessagesEquivalent(message, { ...message, scheduledReport: { ...report } })).toBe(true)
  expect(chatMessagesEquivalent(message, { ...message, scheduledReport: { ...report, body: 'changed' } })).toBe(false)
  expect(chatMessagesEquivalent(message, { ...message, scheduledReport: undefined })).toBe(false)
})

it('projects assistant-role cron mirror rows from display_metadata without parsing text prefixes', () => {
  const objRow = {
    role: 'assistant' as const,
    content: '## Morning Brief\n\nAll green.',
    display_metadata: { mirror: true, mirror_source: 'cron', cron_job_name: 'Morning Brief' }
  }
  expect(scheduledReportField(objRow)).toEqual({
    scheduledReport: { title: 'Morning Brief', body: '## Morning Brief\n\nAll green.' }
  })

  const jsonRow = {
    role: 'assistant' as const,
    content: 'Plain update',
    display_metadata: JSON.stringify({ mirror: true, mirror_source: 'cron' })
  }
  expect(scheduledReportField(jsonRow)).toEqual({
    scheduledReport: { title: 'Scheduled report', body: 'Plain update' }
  })

  expect(
    scheduledReportField({
      role: 'assistant',
      content: 'Regular reply',
      display_metadata: { mirror_source: 'cli' }
    })
  ).toEqual({})
})

it('keeps an assistant-role cron mirror separate from a preceding tool-using assistant turn', () => {
  const messages = toChatMessages([
    { role: 'user', content: 'Check status' },
    {
      role: 'assistant',
      content: 'Checked.',
      tool_calls: [{ id: 'tc-1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { role: 'tool', tool_call_id: 'tc-1', tool_name: 'terminal', content: 'ok' },
    {
      role: 'assistant',
      content: 'Scheduled summary',
      display_metadata: { mirror: true, mirror_source: 'cron', cron_job_name: 'Daily Digest' }
    }
  ])

  expect(messages).toHaveLength(3)
  expect(messages[2].role).toBe('assistant')
  expect(messages[2].scheduledReport).toEqual({ title: 'Daily Digest', body: 'Scheduled summary' })
})

it('forwards assistant scheduledReport through toRuntimeMessage, keeps its own section, and blocks tool coalescing', () => {
  const hydrated = toChatMessages([
    { role: 'user', content: 'Run check' },
    { role: 'assistant', content: 'Stopped halfway', display_metadata: { interrupted: true } as never },
    {
      role: 'assistant',
      content: 'Morning digest body',
      display_metadata: { mirror: true, mirror_source: 'cron', cron_job_name: 'Morning Digest' }
    }
  ])

  // Prior stopped turn keeps its interrupted badge when followed by a cron report.
  expect(hydrated[1].interrupted).toBe(true)

  const reportMessage = hydrated[2]
  const runtime = toRuntimeMessage(reportMessage)
  const custom = runtime.metadata?.custom as Record<string, unknown> | undefined
  expect(custom?.scheduledReport).toEqual({ title: 'Morning Digest', body: 'Morning digest body' })
  expect(responseMessageRole(runtime)).toBe('scheduled-report')

  // A subsequent tool-only assistant row must not coalesce onto a ScheduledReport.
  const toolOnly = {
    id: 'tool-only-1',
    role: 'assistant' as const,
    parts: [{ type: 'tool-call' as const, toolCallId: 'tc-9', toolName: 'terminal', args: {} }]
  }
  const coalesced = coalesceToolOnlyAssistants([reportMessage, toolOnly], createToolMergeCache())
  expect(coalesced).toHaveLength(2)
})
