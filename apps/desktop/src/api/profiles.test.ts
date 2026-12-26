// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as AgentTransferProfiles from '@/lib/agent-transfer-profiles'
import { transferAgents as transferAgent, undoAgentsTransfer as undoTransfer } from '@/lib/agent-transfer-profiles'
import { $agentTransfers, startTransfer, transferKey, undoAgentTransfer } from '@/store/agent-transfer'

import { setApiRequestConnection, setApiRequestLocalMode } from './client'
import {
  createProfile,
  deleteProfile,
  exportProfileArchive,
  PROFILE_CREATE_TIMEOUT_MS,
  renameProfile
} from './profiles'

vi.mock('@/store/user-device', () => ({ forgetUserDeviceAgent: vi.fn() }))
vi.mock('@/lib/hermes-cloud-agents', () => ({ connectCloudAgent: async () => 'saved', transferRequest: vi.fn() }))
vi.mock('@/lib/agent-transfer-profiles', async importOriginal => ({
  ...(await importOriginal<typeof AgentTransferProfiles>()),
  transferAgents: vi.fn(),
  undoAgentsTransfer: vi.fn()
}))

/** Transfer copies agents: one local agent under its own name; its run id is the undo point. */
const CHOICES = [{ agent: { displayName: '', name: 'work' }, name: 'work' }]

describe('profile transfer ownership', () => {
  const original = window.hermesDesktop
  const source = { connectionId: 'one', profile: 'work' }
  const connections = { list: async () => ({ connections: [{ id: 'one', kind: 'remote', url: 'https://source.example' }] }) }
  beforeEach(() => {
    window.hermesDesktop = { connections } as unknown as Window['hermesDesktop']
  })
  const agent = {
    dashboardGatewayState: 'active',
    id: 'one',
    name: 'One',
    dashboardUrl: 'https://one.example',
    status: 'running'
  }
  const result = { actionId: '/one.zip', created: ['work'], failed: [], messagingOff: {}, routinesPaused: {}, signIns: {} }
  afterEach(() => {
    window.hermesDesktop = original
    setApiRequestConnection(null)
    setApiRequestLocalMode(false)
    $agentTransfers.set({})
  })

  it.each(['rename', 'delete', 'unqualified remote'])('matches explicit local ownership on %s', async action => {
    window.hermesDesktop = { connections, api: async () => ({ ok: true, name: 'renamed' }) } as unknown as Window['hermesDesktop']
    const local = { connectionId: 'local', profile: 'work' }
    const ambient = { connectionId: null, profile: 'work' }
    setApiRequestLocalMode(action !== 'unqualified remote')
    vi.mocked(transferAgent).mockResolvedValueOnce(result)
    startTransfer(ambient, agent, CHOICES)
    const [oldKey] = Object.keys($agentTransfers.get())
    await vi.waitFor(() => expect($agentTransfers.get()[oldKey]?.status.kind).toBe('done'))
    if (action === 'rename') {
      await renameProfile('work', 'renamed', local)
      const moved = $agentTransfers.get()[transferKey({ ...local, profile: 'renamed' })]
      expect(moved?.points.get(agent.id)?.archive).toBe('/one.zip')
      expect(moved.source).toEqual({ ...ambient, profile: 'renamed' })
    } else {
      await deleteProfile('work', local)
      await createProfile({ name: 'work' }, local)
    }
    if (action === 'unqualified remote') {
      expect($agentTransfers.get()[oldKey]?.points.get(agent.id)?.archive).toBe('/one.zip')
    } else {
      expect($agentTransfers.get()[oldKey]).toBeUndefined()
    }
  })

  it.each(['rename', 'delete'])('keeps the target reserved during Undo across %s', async action => {
    window.hermesDesktop = { connections, api: async () => ({ ok: true, name: 'renamed' }) } as unknown as Window['hermesDesktop']
    vi.mocked(transferAgent).mockResolvedValueOnce(result)
    startTransfer(source, agent, CHOICES)
    await vi.waitFor(() => expect($agentTransfers.get()[transferKey(source)].status.kind).toBe('done'))
    const pending = Promise.withResolvers<void>()
    vi.mocked(undoTransfer).mockReturnValueOnce(pending.promise)
    const finished = undoAgentTransfer($agentTransfers.get()[transferKey(source)])
    if (action === 'rename') {
      await renameProfile('work', 'renamed', source)
    } else {
      await deleteProfile('work', source)
    }
    startTransfer(source, agent, CHOICES)
    expect($agentTransfers.get()[transferKey(source)]).toBeUndefined()
    pending.resolve()
    await finished
    expect($agentTransfers.get()).toEqual({})
  })

  it.each(['rename', 'delete', 'other connection', 'pending rename'])('tracks Undo after %s', async action => {
    const pending = Promise.withResolvers<typeof result>()
    vi.mocked(transferAgent).mockReturnValueOnce(pending.promise)
    startTransfer(source, agent, CHOICES)
    if (action !== 'pending rename') {
      pending.resolve(result)
    }
    await vi.waitFor(() =>
      expect($agentTransfers.get()[transferKey(source)].status.kind).toBe(
        action === 'pending rename' ? 'working' : 'done'
      )
    )
    window.hermesDesktop = { connections, api: async () => ({ ok: true, name: 'renamed' }) } as unknown as Window['hermesDesktop']
    setApiRequestConnection(action === 'other connection' ? 'two' : 'one')
    const change = action === 'delete' ? deleteProfile('work') : renameProfile('work', 'renamed')
    setApiRequestConnection('two')
    await change
    pending.resolve(result)
    const old = $agentTransfers.get()[transferKey(source)]
    if (action === 'other connection') {
      expect(old.points.get(agent.id)?.archive).toBe('/one.zip')
      return
    }
    if (action === 'delete') {
      await createProfile({ name: 'work' }, source)
    }
    expect($agentTransfers.get()[transferKey(source)]).toBeUndefined()
    if (action !== 'delete') {
      const owner = { ...source, profile: 'renamed' }
      await vi.waitFor(() => expect($agentTransfers.get()[transferKey(owner)]?.status.kind).toBe('done'))
      const moved = $agentTransfers.get()[transferKey(owner)]
      expect(moved.source).toEqual(owner)
      expect(moved.points.get(agent.id)?.archive).toBe('/one.zip')
    }
  })
})

describe('createProfile request timeout', () => {
  const originalDesktop = window.hermesDesktop

  afterEach(() => {
    window.hermesDesktop = originalDesktop
  })

  it('passes a timeout exceeding default-plugins preflight (120s) + skill seeding (60s)', async () => {
    const api = vi.fn(async () => ({ name: 'work', ok: true, path: '/tmp/work' }))
    window.hermesDesktop = { api } as unknown as Window['hermesDesktop']

    await createProfile({ name: 'work' })

    expect(PROFILE_CREATE_TIMEOUT_MS).toBeGreaterThanOrEqual(180_000)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/profiles',
        method: 'POST',
        body: { name: 'work' },
        timeoutMs: PROFILE_CREATE_TIMEOUT_MS
      })
    )
  })
})

it('keeps a native save path on this device even if the active gateway changed while picking it', async () => {
  const previous = window.hermesDesktop
  const api = vi.fn(async () => ({ archive: '/tmp/agent.tar.gz', ok: true }))
  window.hermesDesktop = { api } as unknown as Window['hermesDesktop']
  setApiRequestConnection('ssh-1')

  try {
    await exportProfileArchive('glam', { output: '/tmp/agent.tar.gz' })
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'local', profile: 'glam', path: '/api/profiles/glam/export' })
    )
    await exportProfileArchive('glam')
    expect(api).toHaveBeenLastCalledWith(expect.objectContaining({ connectionId: 'ssh-1' }))
  } finally {
    setApiRequestConnection(null)
    window.hermesDesktop = previous
  }
})
