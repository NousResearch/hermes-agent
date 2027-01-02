// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $draftTabFolders, draftTabFolder, resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import type * as GatewayStore from '@/store/gateway'
import { requestGatewayForAgent } from '@/store/gateway'
import type * as ProfileStore from '@/store/profile'
import {
  $connection,
  $currentCwdExplicit,
  applyConfiguredDefaultProjectDir,
  ensureDefaultWorkspaceCwd,
  setCurrentCwd,
  setCurrentCwdTransient
} from '@/store/session'

import { buildSendSessionCreate, createNewSessionTile } from './pending-project-create'
import { createGatewaySession, desktopSessionCreateParams } from './session-create-request'

vi.mock('@/store/gateway', async original => ({
  ...(await original<typeof GatewayStore>()),
  requestGatewayForAgent: vi.fn()
}))
vi.mock('@/store/profile', async original => ({
  ...(await original<typeof ProfileStore>()),
  ensureGatewayProfile: vi.fn()
}))

// Before #166419, session.create checked the inherited folder before choosing a profile workspace.
const refusal = new JsonRpcGatewayError('invalid_params', {
  code: 4001,
  data: { reason: 'invalid_params', field: 'cwd', detail: 'must be an absolute path to an existing directory' }
})
const remote = { baseUrl: 'http://gateway', mode: 'remote' } as const
const created = { session_id: 'runtime', stored_session_id: 'stored' }

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetAllMocks()
  localStorage.clear()
  $connection.set(null)
  $connectionsRegistry.set(null)
  $draftTabFolders.set({})
  setCurrentCwdTransient('')
  $currentCwdExplicit.set(false)
  applyConfiguredDefaultProjectDir(null)
})

it.each([
  ['configured', 'C:\\Users\\me\\project'],
  ['remembered', '/home/client/old-project']
])('recovers a refused %s folder without losing the create intent', async (source, cwd) => {
  $connection.set(remote as never)
  if (source === 'remembered') {
    setCurrentCwd(cwd)
    setCurrentCwdTransient('')
  }
  vi.stubGlobal('hermesDesktop', {
    sanitizeWorkspaceCwd: vi.fn(),
    settings: { getDefaultProjectDir: async () => ({ dir: source === 'configured' ? cwd : null }) }
  })
  await ensureDefaultWorkspaceCwd()
  const params: Record<string, unknown> = {
    ...(await desktopSessionCreateParams(resolveFreshDraftCwd(), null)),
    request_id: 'intent'
  }
  expect(params).toMatchObject({ cwd, cwd_explicit: false })
  const send = vi.fn().mockRejectedValueOnce(refusal).mockResolvedValueOnce(created)
  await expect(createGatewaySession(null, params, send)).resolves.toEqual(created)
  const { cwd: _cwd, cwd_explicit: _flag, ...rest } = params
  expect(send.mock.calls).toEqual([['session.create', params], ['session.create', rest]])
})

it('preserves the model fallback and request ID when the inherited folder is also refused', async () => {
  $connection.set(remote as never)
  const effort = new JsonRpcGatewayError('invalid_params', {
    code: 4001,
    data: { reason: 'invalid_params', field: 'reasoning', model_reasoning_effort: 'low' }
  })
  const intent = { request_id: 'intent', model: 'selected' }
  const params = { ...intent, cwd: '/missing', cwd_explicit: false, reasoning_effort: 'persistent' }

  for (const [first, second] of [[refusal, effort], [effort, refusal]]) {
    const send = vi.fn().mockRejectedValueOnce(first).mockRejectedValueOnce(second).mockResolvedValueOnce(created)
    await expect(createGatewaySession(null, params, send)).resolves.toEqual(created)
    expect(send.mock.calls.map(call => call[1])).toEqual([
      params,
      first === refusal ? { ...intent, reasoning_effort: 'persistent' } : { ...params, reasoning_effort: 'low' },
      { ...intent, reasoning_effort: 'low' }
    ])
  }
})

it('still recovers an inherited folder after the gateway drops cwd_explicit as unknown', async () => {
  $connection.set(remote as never)
  const unknown = new Error('invalid params for session.create: cwd_explicit: unknown field')
  const send = vi.fn().mockRejectedValueOnce(unknown).mockRejectedValueOnce(refusal).mockResolvedValueOnce(created)
  const params = { cwd: '/missing', cwd_explicit: false, request_id: 'intent' }

  await expect(createGatewaySession(null, params, send)).resolves.toEqual(created)
  expect(send.mock.calls.map(call => call[1])).toEqual([
    params,
    { cwd: '/missing', request_id: 'intent' },
    { request_id: 'intent' }
  ])
})

it('records Home for a tab that fell back and preserves a valid default on the next tab', async () => {
  $connection.set(remote as never)
  const send = vi
    .fn()
    .mockRejectedValueOnce(refusal)
    .mockResolvedValueOnce(created)
    .mockResolvedValueOnce({ ...created, session_id: 'next' })
  const params = { cwd: '/work', cwd_explicit: false }

  await createNewSessionTile(null, params, send, null)
  await createNewSessionTile(null, params, send, null)
  expect(draftTabFolder('runtime')).toBe('')
  expect(draftTabFolder('next')).toBe('/work')
  expect(send).toHaveBeenCalledTimes(3)
})

it('uses the targeted machine and retries a refused inherited folder only once', async () => {
  const route = { connectionId: 'ssh', profile: 'work' }
  $connectionsRegistry.set({ connections: [{ id: 'ssh', kind: 'ssh' }] } as never)
  const send = vi.mocked(requestGatewayForAgent).mockRejectedValue(refusal)
  const params = { cwd: '/missing', cwd_explicit: false, profile: 'work', project_id: 'p', request_id: 'id' }
  await expect(createGatewaySession(route, params, vi.fn())).rejects.toBe(refusal)
  expect(send.mock.calls.map(call => call.slice(0, 4))).toEqual([
    ['ssh', 'work', 'session.create', params],
    ['ssh', 'work', 'session.create', { profile: 'work', project_id: 'p', request_id: 'id' }]
  ])
})

it('keeps a deliberate pick strict even if the draft changes during gateway activation', async () => {
  $connection.set(remote as never)
  $currentCwdExplicit.set(true)
  const building = buildSendSessionCreate('/chosen', null, 'default', false, 'intent')
  $currentCwdExplicit.set(false)
  const send = vi.fn().mockRejectedValue(refusal)

  const { params } = await building
  expect(params).toMatchObject({ cwd: '/chosen', cwd_explicit: true })
  await expect(createGatewaySession(null, params, send)).rejects.toBe(refusal)
  expect(send).toHaveBeenCalledTimes(1)
})

it('keeps local creates, unmarked paths and unrelated refusals strict', async () => {
  $connection.set(remote as never)
  const inherited = { cwd: '/missing', cwd_explicit: false }
  const local = { connectionId: 'local', mode: 'local', profile: 'default' } as const
  const localSend = vi.mocked(requestGatewayForAgent).mockRejectedValue(refusal)
  await expect(createGatewaySession(local, inherited, vi.fn())).rejects.toBe(refusal)
  expect(localSend).toHaveBeenCalledTimes(1)
  for (const params of [{ cwd: '/missing' }, { ...inherited, cwd: 'relative' }]) {
    const send = vi.fn().mockRejectedValue(refusal)
    await expect(createGatewaySession(null, params, send)).rejects.toBe(refusal)
    expect(send).toHaveBeenCalledTimes(1)
  }

  for (const field of ['model', 'cwd']) {
    const other = new JsonRpcGatewayError('invalid_params', {
      code: 4001,
      data: { reason: 'invalid_params', field, detail: 'unknown create field' }
    })
    const send = vi.fn().mockRejectedValue(other)
    await expect(createGatewaySession(null, inherited, send)).rejects.toBe(other)
    expect(send).toHaveBeenCalledTimes(1)
  }
})
