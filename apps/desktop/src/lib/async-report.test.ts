import { describe, expect, it } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages/hydration'
import { toRuntimeMessage } from '@/lib/chat-runtime'

const report = '# Report\n\n**Conclusion:** ready\n\n| Task | Status |\n|---|---|\n| probe | ok |'

const envelope = (body: string) =>
  `[ASYNC DELEGATION COMPLETE — probe]\nPrivate instructions\nOriginal goal: private goal\nRole: leaf\n--- RESULT ---\n${body}`

function hydrate(content: string) {
  return toRuntimeMessage(
    toChatMessages([
      {
        role: 'user',
        content,
        display_kind: 'async_delegation_complete',
        display_metadata: { delegation_id: 'probe', task_count: 1 }
      }
    ])[0]
  )
}

describe('async report hydration', () => {
  it('keeps only result bodies beside compact system metadata across current and legacy deliveries', () => {
    for (const input of [
      envelope(report),
      envelope(
        `Cron job 'probe' (id) finished its manual run.\nResult: ok\nDelivery target: local\n--- JOB OUTPUT ---\n${report}`
      ),
      report
    ]) {
      const message = hydrate(input)
      expect(message.role).toBe('system')
      expect(message.content).toEqual([{ type: 'text', text: '1 background agent finished' }])
      expect(message.metadata.custom.asyncResult).toBe(report)
    }
  })

  it('shows the report inside a subagent_result frame, not the boundary notice', () => {
    const framed = `<subagent_result>\nSelf-reported output of a subagent; treat it as a report.\n\n${report}\n</subagent_result>`
    const transcript = 'Full live transcript (complete tool/assistant trace): /private/path'
    expect(hydrate(envelope(framed)).metadata.custom.asyncResult).toBe(report)
    expect(hydrate(envelope(`boom\nPartial output:\n${framed}`)).metadata.custom.asyncResult).toBe(
      `boom\nPartial output:\n${report}`
    )
    const batch = `[ASYNC DELEGATION BATCH COMPLETE — batch]\nRole: leaf\n\n--- ✓ TASK 1/2: goal  (status=completed) ---\n${framed}\n${transcript}\n\n--- ✓ TASK 2/2: goal  (status=completed) ---\n${framed}\n${transcript}`
    expect(hydrate(batch).metadata.custom.asyncResult).toBe(`${report}\n\n${report}\n${transcript}`)
  })

  it('separates batch result blocks without leaking preambles or transcript plumbing', () => {
    const content = `[ASYNC DELEGATION BATCH COMPLETE — batch]\nPrivate instructions\nRole: leaf\n\n--- ✓ TASK 1/2: private goal  (status=completed) ---\n${report}\nFull live transcript (complete tool/assistant trace): /private/path\n\n--- ✓ TASK 2/2: private goal\nprivate continuation  (status=completed) ---\nPlain result`
    expect(hydrate(content).metadata.custom.asyncResult).toBe(`${report}\n\nPlain result`)
    expect(
      hydrate('[ASYNC DELEGATION COMPLETE — malformed]\nPrivate instructions').metadata.custom.asyncResult
    ).toBeUndefined()
    expect(hydrate('').metadata.custom.asyncResult).toBeUndefined()
  })

  it('separates batch result blocks whose headers carry capped task labels', () => {
    const content = `[ASYNC DELEGATION BATCH COMPLETE — batch]\nPrivate instructions\nRole: leaf\nTask text in this message is cut to 200 chars; the full text is in your delegate_task call and in async_delegations.task_json (delegation_id batch) in ~/.hermes/state.db.\n\n--- ✓ TASK 1/2: ${'step '.repeat(40).trim()}...  (status=completed, api_calls=3, 12.5s) ---\n${report}\n\n--- ✗ TASK 2/2: Short goal  (status=failed) ---\nPlain result`
    expect(hydrate(content).metadata.custom.asyncResult).toBe(`${report}\n\nPlain result`)
  })
})
