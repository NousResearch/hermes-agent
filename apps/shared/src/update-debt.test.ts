import { describe, expect, it } from 'vitest'

import { updateDebt } from './update-debt'

const WARNING = 'Two profiles share TELEGRAM_BOT_TOKEN. After fixing the above, run:  hermes gateway migrate --multiplex'

describe('updateDebt', () => {
  it('gives a blocked gateway migration its own fix command, never the rerun remedy', () => {
    const debt = updateDebt(
      {
        outcome: 'success',
        action_id: 'a1',
        followups: [
          { step: 'dependencies', reason: 'sync failed' },
          { step: 'gateway_migration', reason: WARNING }
        ]
      },
      'a1'
    )

    // Only the step a rerun finishes is listed under the rerun remedy.
    expect(debt?.followups).toBe('dependencies (sync failed)')
    expect(debt?.userAction).toBe(`gateway_migration: ${WARNING}`)
  })
})
