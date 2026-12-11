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
    agents: {},
    now: () => clock,
    run: runDeviceExec,
    shell: () => '/bin/bash',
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

const mintedGrant = (subject: UserDeviceAuthority, sessionId = 's1', scope: 'once' | 'session' = 'once') => {
  const answer = subject.grant(MINE, sessionId, scope)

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
    expect(subject.grant(MINE, 's1', 'once')).toMatchObject({ code: DEVICE_REFUSED, ok: false })
    expect(subject.authorize({ device_id: DEVICE, session_id: 's1', summary: 'x', tool: 'terminal' }, MINE)).toEqual({
      ok: true,
      result: { denied: true, reason: 'off' }
    })
  })

  it('is on (Ask) for an agent nobody set, and Off for one agent leaves the others on', async () => {
    const params = { device_id: DEVICE, session_id: 's1', summary: 'ls', tool: 'terminal' }
    const { subject } = authority({ agents: { [userDeviceAgentKey(REVIEWS)]: 'off' } })

    expect(subject.authorize(params, MINE)).toEqual({ ok: true, result: { ask: true } })
    expect(subject.authorize(params, REVIEWS)).toEqual({ ok: true, result: { denied: true, reason: 'off' } })
    expect(subject.grant(REVIEWS, 's1', 'session')).toMatchObject({ code: DEVICE_REFUSED, ok: false })

    // A grant minted for one agent's chat never runs another agent's command under the same chat id.
    const grant = mintedGrant(subject)

    expect(await subject.exec(ex(grant), { ...MINE, profile: 'other' })).toMatchObject({
      code: DEVICE_REFUSED,
      ok: false
    })
    expect(await subject.exec(ex(grant), MINE)).toMatchObject({ ok: true })
  })

  it('a deleted Always-allowed agent leaves nothing for a newcomer under its name', async () => {
    const always = { [userDeviceAgentKey(MINE)]: 'always' as const }
    const { subject } = authority({ agents: always })
    const answer = subject.authorize({ device_id: DEVICE, session_id: 's1', summary: 'ls', tool: 'terminal' }, MINE)
    const grant = answer.ok && 'grant' in answer.result ? (answer.result.grant ?? '') : ''

    subject.replaceAgents({}, [userDeviceAgentKey(MINE)])

    expect(subject.modeFor(MINE)).toBe('ask')
    expect((await subject.exec(ex(grant), MINE)).ok).toBe(false)
  })

  it('refuses an expired grant', async () => {
    const { advance, subject } = authority()
    const grant = mintedGrant(subject)

    advance(16 * 60 * 1000)

    expect(await subject.exec(ex(grant), MINE)).toMatchObject({ code: DEVICE_REFUSED, ok: false })
  })

  it("refuses another chat's grant, an unknown grant, and a released one", async () => {
    const { subject } = authority()
    const grant = mintedGrant(subject, 's1', 'session')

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

  it('Always allow answers authorize with a session grant; Ask defers to the consent card', () => {
    const { subject } = authority({ agents: { [userDeviceAgentKey(MINE)]: 'always' } })
    const params = { device_id: DEVICE, session_id: 's1', summary: 'ls', tool: 'terminal' }

    expect(subject.authorize(params, MINE)).toMatchObject({ ok: true, result: { scope: 'session' } })

    subject.setMode(MINE, 'ask')

    expect(subject.authorize(params, MINE)).toEqual({ ok: true, result: { ask: true } })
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

    expect(await subject.exec(ex(grant, 's1', { exec_id: 'dup' }), MINE)).toMatchObject({
      code: DEVICE_REFUSED,
      ok: false
    })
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
