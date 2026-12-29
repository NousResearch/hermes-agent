import { describe, expect, it } from 'vitest'

import { DEVICE_NOT_THIS, DEVICE_REFUSED, userDeviceAgentKey } from '../../../shared/src/user-device'

import { UserDeviceAuthority, type UserDeviceAuthorityDeps } from './authority'
import { runDeviceExec } from './executor'

const DEVICE = 'device-aaaa-1111'
const MINE = { connectionId: 'spark', profile: 'coder' }
const REVIEWS = { connectionId: 'cloud-reviews', profile: 'default' }

function authority(overrides: Partial<UserDeviceAuthorityDeps> = {}) {
  let clock = 1_000_000
  const subject = new UserDeviceAuthority({
    deviceId: DEVICE,
    execHost: () => ({ env: { PATH: process.env.PATH }, isWindows: false, spawnCwd: process.cwd() }),
    defaultMode: 'unset',
    now: () => clock,
    run: runDeviceExec,
    shell: () => '/bin/bash',
    // The agent these cases run as has said yes (an agent nobody answered for is asked first).
    agents: { [userDeviceAgentKey(MINE)]: 'on' },
    ...overrides
  })

  return { advance: (ms: number) => (clock += ms), subject }
}

const ex = (grant: string, sessionId = 's1', extra: Record<string, unknown> = {}) => ({
  command: 'echo ran',
  device_id: DEVICE,
  exec_id: `x-${Math.random()}`,
  grant,
  session_id: sessionId,
  ...extra
})

const authorizeParams = (sessionId = 's1') => ({ device_id: DEVICE, session_id: sessionId, summary: 'ls', tool: 'terminal' })

const mintedGrant = (subject: UserDeviceAuthority, sessionId = 's1') => {
  const answer = subject.authorize(authorizeParams(sessionId), MINE)

  if (!answer.ok || !answer.result.grant) {
    throw new Error('no grant minted')
  }

  return answer.result.grant
}

describe('UserDeviceAuthority refuses exec without a live grant for the chat', () => {
  it('runs with a grant it minted for that chat', async () => {
    const { subject } = authority()
    const answer = await subject.exec(ex(mintedGrant(subject)), MINE)

    expect(answer).toEqual({ ok: true, result: { exit_code: 0, output: 'ran\n', truncated: false } })
  })

  it("refuses when the agent's setting is Off, even with a grant minted before", async () => {
    const { subject } = authority()
    const grant = mintedGrant(subject)

    subject.setMode(MINE, 'off')

    expect(await subject.exec(ex(grant), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(subject.authorize({ device_id: DEVICE, session_id: 's1', summary: 'x', tool: 'terminal' }, MINE)).toEqual({
      ok: true,
      result: { denied: true, reason: 'off' }
    })
  })

  it('an agent nobody answered for gets a grant only on the user\'s Allow; On grants at once', async () => {
    const { subject } = authority({ agents: { [userDeviceAgentKey(MINE)]: 'on', [userDeviceAgentKey(REVIEWS)]: 'off' } })
    const fresh = { ...MINE, profile: 'fresh' }

    expect(subject.modeFor(fresh)).toBe('unset')
    expect(subject.authorize(authorizeParams(), fresh)).toEqual({
      ok: true,
      result: { denied: true, reason: 'not allowed yet' }
    })
    expect(subject.authorize(authorizeParams(), fresh, true)).toMatchObject({ ok: true, result: { scope: 'session' } })
    expect(subject.authorize(authorizeParams(), MINE)).toMatchObject({ ok: true, result: { scope: 'session' } })
    // Off stays Off whatever the renderer claims.
    expect(subject.authorize(authorizeParams(), REVIEWS, true)).toEqual({
      ok: true,
      result: { denied: true, reason: 'off' }
    })

    // A grant minted for one agent's chat never runs another agent's command under the same chat id.
    const grant = mintedGrant(subject)

    expect(await subject.exec(ex(grant), { ...MINE, profile: 'other' })).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(await subject.exec(ex(grant), MINE)).toMatchObject({ ok: true })
  })

  it("a deleted agent's grants do not carry to a newcomer under its name", async () => {
    const { subject } = authority()
    const grant = mintedGrant(subject)

    subject.replaceAgents({}, [userDeviceAgentKey(MINE)])

    expect(subject.modeFor(MINE)).toBe('unset')
    expect((await subject.exec(ex(grant), MINE)).ok).toBe(false)
  })

  it('refuses an expired grant', async () => {
    const { advance, subject } = authority()
    const grant = mintedGrant(subject)

    advance(13 * 60 * 60 * 1000)

    expect(await subject.exec(ex(grant), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
  })

  it("refuses another chat's grant, an unknown grant, and a released one", async () => {
    const { subject } = authority()
    const grant = mintedGrant(subject, 's1')

    expect(await subject.exec(ex(grant, 's2'), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(await subject.exec(ex('forged'), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })

    subject.release({ device_id: DEVICE, grant, session_id: 's1' }, MINE)

    expect(await subject.exec(ex(grant), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
  })

  it('declines a request for another device id', async () => {
    const { subject } = authority()
    const grant = mintedGrant(subject)

    expect(await subject.exec({ ...ex(grant), device_id: 'someone-else' }, MINE)).toMatchObject({
      code: DEVICE_NOT_THIS,
      ok: false
    })
  })

  it('cancel stops a running exec by its id', async () => {
    const { subject } = authority()
    const params = ex(mintedGrant(subject), 's1', { command: 'sleep 30; echo never', exec_id: 'long' })
    const pending = subject.exec(params, MINE)

    await new Promise(resolve => setTimeout(resolve, 200))

    expect(subject.cancel({ device_id: DEVICE, exec_id: 'long', session_id: 's1' }, MINE)).toEqual({
      ok: true,
      result: { cancelled: true }
    })

    const answer = await pending

    expect(answer.ok && answer.result.exit_code).toBe(130)
    expect(answer.ok && answer.result.output).not.toContain('never')
  })

  it("refuses a second exec under a live exec id, and another chat's cancel", async () => {
    const { subject } = authority()
    const grant = mintedGrant(subject)
    const pending = subject.exec(ex(grant, 's1', { command: 'sleep 30', exec_id: 'dup' }), MINE)

    await new Promise(resolve => setTimeout(resolve, 100))

    expect(await subject.exec(ex(grant, 's1', { exec_id: 'dup' }), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(subject.cancel({ device_id: DEVICE, exec_id: 'dup', session_id: 's2' }, MINE)).toEqual({
      ok: true,
      result: { cancelled: false }
    })

    // Another agent going Off leaves it running; this agent going Off still reaches the first command.
    subject.setMode(REVIEWS, 'off')
    subject.setMode(MINE, 'off')

    const answer = await pending

    expect(answer.ok && answer.result.exit_code).toBe(130)
  })
})

describe('UserDeviceAuthority once remote agents may not ask', () => {
  const fresh = { ...MINE, profile: 'fresh' }
  const unnamed = { ...MINE, profile: null }

  it('refuses every agent the user did not turn On, whatever the renderer claims', async () => {
    const { subject } = authority({ mayAsk: false })

    for (const agent of [fresh, unnamed]) {
      expect(subject.modeFor(agent)).toBe('off')
      expect(subject.authorize(authorizeParams(), agent, true)).toEqual({ ok: true, result: { denied: true, reason: 'off' } })
    }

    expect(await subject.exec(ex(mintedGrant(subject)), MINE)).toMatchObject({ ok: true })
  })

  it('switching it off ends the grants and running commands of agents that were only asked', async () => {
    const { subject } = authority()
    const grantOf = (agent: { connectionId: string; profile: null | string }) => {
      const answer = subject.authorize(authorizeParams(), agent, true)

      return answer.ok ? (answer.result.grant ?? '') : ''
    }
    const kept = mintedGrant(subject)
    const grants = [grantOf(fresh), grantOf(unnamed)]
    const running = subject.exec(ex(grants[0], 's1', { command: 'sleep 30; echo never', exec_id: 'long' }), fresh)
    const mine = subject.exec(ex(kept, 's1', { command: 'sleep 0.3; echo kept', exec_id: 'mine' }), MINE)

    subject.setMayAsk(false)

    expect(await running).toMatchObject({ ok: true, result: { output: expect.not.stringContaining('never') } })
    expect(await subject.exec(ex(grants[0]), fresh)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(await subject.exec(ex(grants[1]), unnamed)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(await mine).toMatchObject({ ok: true, result: { output: 'kept\n' } })

    // Asking again restores the question, never an ended grant.
    subject.setMayAsk(true)
    expect(subject.modeFor(fresh)).toBe('unset')
    expect(await subject.exec(ex(grants[0]), fresh)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
  })
})
