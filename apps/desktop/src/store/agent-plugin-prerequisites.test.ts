import type { PluginPrerequisitePlan } from '@hermes/shared'
import { afterEach, describe, expect, it } from 'vitest'

import { withPrerequisiteAnswers } from '@/store/agent-plugin-prerequisites'
import { $confirmRequest, settleConfirm } from '@/store/confirm'

const plan = (approval: string): PluginPrerequisitePlan => ({
  approval,
  optional: [],
  problems: [],
  profile_home: '~/.hermes',
  root: 'alpha',
  steps: [
    { action: 'enable', adds: '', id: 'beta', key: 'beta', pin: '', required_by: 'alpha', source: 'custom' }
  ]
})

/** Answer the next shared confirm dialog as soon as it opens. */
function answerNext(yes: boolean) {
  const stop = $confirmRequest.listen(pending => {
    if (pending) {
      stop()
      queueMicrotask(() => settleConfirm(yes, pending))
    }
  })
}

afterEach(() => settleConfirm(false))

describe('withPrerequisiteAnswers', () => {
  it('sends the approval of the plan the user saw, and nothing after a no', async () => {
    const sent: Record<string, unknown>[] = []

    const send = async (answers: Record<string, unknown>) => {
      sent.push(answers)

      return answers.approve_prerequisites
        ? { ok: true, prerequisites_enabled: ['beta'] }
        : { ok: false, prerequisites: plan('enable:beta'), prerequisites_required: true }
    }

    answerNext(true)
    await expect(withPrerequisiteAnswers('alpha', 'enable', send)).resolves.toMatchObject({ ok: true })
    expect(sent).toEqual([{}, { approve_prerequisites: 'enable:beta' }])

    sent.length = 0
    answerNext(false)
    await expect(withPrerequisiteAnswers('alpha', 'enable', send)).resolves.toBeUndefined()
    expect(sent).toEqual([{}])
  })

  it('confirms dependents before a removal and never loops on a repeated answer', async () => {
    const sent: Record<string, unknown>[] = []

    const send = async (answers: Record<string, unknown>) => {
      sent.push(answers)

      return { dependents: ['alpha'], ok: false }
    }

    answerNext(true)
    await expect(withPrerequisiteAnswers('beta', 'remove', send)).resolves.toBeUndefined()
    expect(sent).toEqual([{}, { confirm_dependents: true }])
  })
})
