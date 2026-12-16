import { afterEach, describe, expect, it } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'

import { confirmInScope, settleConfirm } from './confirm'

afterEach(() => {
  setApiRequestConnection(null)
  setApiRequestProfile(null)
})

// A dialog names the machine and profile the action lands on; a switch finishing behind it would
// otherwise turn the "yes" into an action on another target (the clear, unlink and reset waits).
describe('confirmInScope', () => {
  it('passes a yes through while the scope holds', async () => {
    setApiRequestProfile('worker')
    const answer = confirmInScope({ title: 'Clear TEAMS_TOKEN?' })
    settleConfirm(true)
    await expect(answer).resolves.toBe(true)
  })

  it.each([
    ['connection', () => setApiRequestConnection('homelab')],
    ['profile', () => setApiRequestProfile('other')]
  ])('turns a yes into a no when the %s moved while it was open', async (_half, move) => {
    setApiRequestProfile('worker')
    const answer = confirmInScope({ title: 'Clear TEAMS_TOKEN?' })
    move()
    settleConfirm(true)
    await expect(answer).resolves.toBe(false)
  })
})
