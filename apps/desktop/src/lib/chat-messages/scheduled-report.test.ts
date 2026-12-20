import { expect, it } from 'vitest'

import { chatMessagesEquivalent } from '@/app/session/hooks/use-session-actions/message-equivalence'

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
