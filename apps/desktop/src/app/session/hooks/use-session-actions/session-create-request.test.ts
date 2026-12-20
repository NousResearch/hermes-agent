import { JsonRpcGatewayError } from '@hermes/shared'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const requestGatewayForAgent = vi.fn()

vi.mock('@/store/gateway', () => ({
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

import { createGatewaySession } from './session-create-request'

// Verbatim admission rejections from older backends (tui_gateway/contracts/registry.py).
const rejection = (field: string, suffix = '') =>
  new JsonRpcGatewayError(`invalid params for session.create: ${field}: Extra inputs are not permitted${suffix}`, {
    code: 4000
  })

const OUT_OF_SYNC =
  ' — the client and the Hermes backend are out of sync (different versions); run `hermes update` and restart both'

const PRE_122899_REJECTION = rejection('cwd_explicit', OUT_OF_SYNC) // v0.21.4 – v0.21.5 wording
const V0213_REJECTION = rejection('cwd_explicit') // v0.21.3 wording, no out-of-sync suffix

const params = { cols: 96, cwd: '/work/repo', cwd_explicit: true, profile: 'default', source: 'desktop' }
const route = { connectionId: 'cloud', profile: 'default' }

describe('createGatewaySession', () => {
  beforeEach(() => requestGatewayForAgent.mockReset())

  it('resends once without cwd_explicit (cwd kept) when a pre-#122899 backend rejects the flag', async () => {
    const { cwd_explicit: _flag, ...withoutFlag } = params

    requestGatewayForAgent.mockRejectedValueOnce(PRE_122899_REJECTION).mockResolvedValueOnce({ session_id: 's1' })
    await expect(createGatewaySession(route, params, vi.fn())).resolves.toEqual({ session_id: 's1' })
    expect(requestGatewayForAgent).toHaveBeenNthCalledWith(
      2,
      'cloud',
      'default',
      'session.create',
      withoutFlag,
      undefined,
      undefined,
      { spawnPriority: 'foreground' }
    )
    expect(requestGatewayForAgent.mock.calls[0][3]).toEqual(params)

    const requestGateway = vi.fn().mockRejectedValueOnce(V0213_REJECTION).mockResolvedValueOnce({ session_id: 's2' })
    await expect(createGatewaySession(null, params, requestGateway)).resolves.toEqual({ session_id: 's2' })
    expect(requestGateway.mock.calls.map(call => call[1])).toEqual([params, withoutFlag])
  })

  it('drops service_tier (fast kept) for a pre-Ultrafast backend, one rejected field at a time', async () => {
    const tiered = { ...params, fast: true, service_tier: 'ultrafast' }
    const { cwd_explicit: _flag, service_tier: _tier, ...legacy } = tiered

    const requestGateway = vi
      .fn()
      .mockRejectedValueOnce(rejection('service_tier', OUT_OF_SYNC))
      .mockRejectedValueOnce(V0213_REJECTION)
      .mockResolvedValueOnce({ session_id: 's3' })

    await expect(createGatewaySession(null, tiered, requestGateway)).resolves.toEqual({ session_id: 's3' })
    expect(requestGateway.mock.calls.map(call => call[1])).toEqual([tiered, { ...legacy, cwd_explicit: true }, legacy])
  })

  it('never resends on any other failure, even one that mentions the field', async () => {
    const cases: Array<[Error, Record<string, unknown>]> = [
      [new Error('request timed out'), params],
      [new Error('handler error: could not resolve cwd_explicit workspace'), params],
      [rejection('some_newer_field', OUT_OF_SYNC), params],
      // The flag was never sent, so a resend would be identical.
      [PRE_122899_REJECTION, { cwd: '/work/repo' }]
    ]

    for (const [failure, sentParams] of cases) {
      const requestGateway = vi.fn().mockRejectedValue(failure)

      await expect(createGatewaySession(null, sentParams, requestGateway)).rejects.toBe(failure)
      expect(requestGateway).toHaveBeenCalledTimes(1)
    }
  })

  it('keeps the new chat’s route but not a Persistent override refused by that route', async () => {
    const pick = { ...params, model: 'claude-fable-5-2', provider: 'anthropic', request_id: 'new-tab' }
    const sticky = { ...pick, reasoning_effort: 'persistent' }
    const refusal = (field: string) =>
      new JsonRpcGatewayError('invalid_params', { code: 4001, data: { reason: 'invalid_params', field } })
    const request = vi.fn().mockRejectedValueOnce(refusal('reasoning')).mockResolvedValueOnce({ session_id: 's4' })

    await expect(createGatewaySession(null, sticky, request)).resolves.toEqual({ session_id: 's4' })
    expect(request.mock.calls.map(call => call[1])).toEqual([sticky, { ...pick, reasoning_effort: 'medium' }])

    const configured = new JsonRpcGatewayError('invalid_params', {
      code: 4001, data: { reason: 'invalid_params', field: 'reasoning', model_reasoning_effort: 'low' }
    })
    requestGatewayForAgent.mockRejectedValueOnce(configured).mockResolvedValueOnce({ session_id: 's5' })
    await createGatewaySession(route, sticky, vi.fn())
    expect(requestGatewayForAgent.mock.calls[1][3]).toEqual({ ...pick, reasoning_effort: 'low' })

    for (const [sent, error] of [
      [sticky, refusal('model')],
      [{ ...pick, reasoning_effort: 'ultra' }, refusal('reasoning')],
      [sticky, new Error('invalid_params')]
    ] as const) {
      const refused = vi.fn().mockRejectedValue(error)
      await expect(createGatewaySession(null, sent, refused)).rejects.toBe(error)
      expect(refused).toHaveBeenCalledTimes(1)
    }
  })

  it('drops project_id only on positive unknown-field rejection and never on invalid_project', async () => {
    const withProject = { ...params, project_id: 'p_bundles' }
    const dropped: string[] = []

    // Legacy 4000 rejection naming project_id drops project_id and retries once.
    const gwLegacy = vi
      .fn()
      .mockRejectedValueOnce(rejection('project_id', OUT_OF_SYNC))
      .mockResolvedValueOnce({ session_id: 's4' })
    await expect(
      createGatewaySession(null, withProject, gwLegacy, { onFieldDropped: f => dropped.push(f) })
    ).resolves.toEqual({ session_id: 's4' })
    expect(dropped).toEqual(['project_id'])
    expect(gwLegacy.mock.calls.map(c => c[1])).toEqual([withProject, params])

    // Canonical 4001 invalid_params naming project_id as unknown create field also drops cleanly.
    dropped.length = 0
    const canonicalUnknown = Object.assign(new Error('invalid_params'), {
      code: 4001,
      data: { fields: { project_id: 'unknown create field' }, reason: 'invalid_params' }
    })
    const gwCanonical = vi
      .fn()
      .mockRejectedValueOnce(canonicalUnknown)
      .mockResolvedValueOnce({ session_id: 's5' })
    await expect(
      createGatewaySession(null, withProject, gwCanonical, { onFieldDropped: f => dropped.push(f) })
    ).resolves.toEqual({ session_id: 's5' })
    expect(dropped).toEqual(['project_id'])

    // Capable backend refusing an archived/deleted project with invalid_project NEVER drops project_id.
    dropped.length = 0
    const invalidProjectErr = Object.assign(new Error('invalid_project: unknown or archived project: p_bundles'), {
      code: 4001,
      data: { field: 'project_id', reason: 'invalid_project' }
    })
    const gwCapable = vi.fn().mockRejectedValueOnce(invalidProjectErr)
    await expect(
      createGatewaySession(null, withProject, gwCapable, { onFieldDropped: f => dropped.push(f) })
    ).rejects.toBe(invalidProjectErr)
    expect(gwCapable).toHaveBeenCalledTimes(1)
    expect(dropped).toEqual([])
  })
})
