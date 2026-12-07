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

it('reconciles report changes structurally without repainting identical reopened reports', () => {
  const [message] = toChatMessages([{ role: 'user', display_kind: 'async_delegation_complete', content: summary }])
  const report = message.scheduledReport!
  expect(chatMessagesEquivalent(message, { ...message, scheduledReport: { ...report } })).toBe(true)
  expect(chatMessagesEquivalent(message, { ...message, scheduledReport: { ...report, body: 'changed' } })).toBe(false)
  expect(chatMessagesEquivalent(message, { ...message, scheduledReport: undefined })).toBe(false)
})
