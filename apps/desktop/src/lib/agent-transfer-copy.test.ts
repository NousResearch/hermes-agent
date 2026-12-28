import { expect, it, vi } from 'vitest'

import { ambientOwnerConnectionId } from '@/api/client'
import type { DesktopCloudAgent, HermesApiRequest } from '@/global'
import { transferRequest } from '@/lib/hermes-cloud-agents'
import {
  $agentTransfers,
  retryTransfer,
  startTransfer,
  transferKey,
  transferOwner,
  undoAgentTransfer
} from '@/store/agent-transfer'

import { unwrapCloudSignInIpc } from '../../../shared/src/cloud-signin-ipc'
import { withCloudSignInSentinel } from '../../electron/cloud-auth-errors'
import {
  checkRouteTransferSource,
  checkTransferDestination,
  checkTransferSource,
  routeTransferSource
} from '../../electron/transfer-destination'

import { cloudEndpoint, type TransferEndpoint, TransferTargetChanged } from './agent-transfer'
import { planAgentNames, runIdFor } from './agent-transfer-profiles'
import { fakeBackends, SOURCE } from './agent-transfer.test-util'

/** The store copies agents: one local agent, its own name on the cloud machine. */
const CHOICES = [{ agent: { displayName: '', name: 'coder' }, name: 'coder' }]
/** The write that adds the agents on the cloud machine. */
const ADDS = (req: HermesApiRequest) => req.path === '/api/ops/transfer/profiles' && req.method === 'POST'

vi.mock('@/lib/hermes-cloud-agents', () => ({ connectCloudAgent: async () => 'saved', transferRequest: vi.fn() }))
vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ambientOwnerConnectionId: vi.fn(() => undefined)
}))

const agent: DesktopCloudAgent = {
  dashboardGatewayState: 'active',
  dashboardUrl: 'https://old.cloud.example',
  id: 'old',
  name: 'Original',
  status: 'running'
}

function savedGateway() {
  const row = { id: 'saved', kind: 'cloud', label: 'Original', url: agent.dashboardUrl }
  vi.stubGlobal('window', { hermesDesktop: { connections: { list: async () => ({ connections: [row] }) } } })
  return row
}

it.each(['/api/ops/transfer/chunk', '/api/ops/transfer/profiles', '/api/ops/transfer/profiles/undo'])(
  'pins %s when the saved address changes after the registry snapshot',
  async path => {
    const row = savedGateway()
    const backend = fakeBackends(new Uint8Array(2))
    const current = () => $agentTransfers.get()[transferKey(SOURCE)]
    const wrongWrites: string[] = []
    const dispatch = withCloudSignInSentinel(async (owner: TransferEndpoint, req: HermesApiRequest) => {
      const hit = req.path === path && (path !== '/api/ops/transfer/profiles' || req.method === 'POST')
      if (hit) {
        row.url = 'https://two.cloud.example'
      }
      checkTransferDestination(req.expectedTransferUrl, row.url ?? undefined)
      if (hit) {
        wrongWrites.push(path)
      }
      return backend.request(owner, req)
    })
    vi.mocked(transferRequest).mockImplementation((owner, req) => dispatch(owner, req).then(unwrapCloudSignInIpc))
    vi.useFakeTimers()
    try {
      startTransfer(SOURCE, agent, CHOICES)
      await vi.runAllTimersAsync()
      if (path === '/api/ops/transfer/profiles/undo') {
        expect(current().status.kind).toBe('done')
        void undoAgentTransfer(current())
        await vi.runAllTimersAsync()
        expect(current()?.points.get(agent.id)?.archive).toBe('/cloud/pre-transfer.zip') // the run id
      }
      expect(wrongWrites).toEqual([])
      expect(current().status).toMatchObject({ kind: 'failed', error: expect.any(TransferTargetChanged) })
    } finally {
      vi.unstubAllGlobals()
      vi.useRealTimers()
      $agentTransfers.set({})
      vi.mocked(transferRequest).mockReset()
    }
  }
)

it.each([
  ['remote', 'oauth', agent.dashboardUrl, true],
  ['remote', 'token', agent.dashboardUrl, false],
  ['ssh', 'oauth', agent.dashboardUrl, false],
  ['missing', 'oauth', agent.dashboardUrl, false],
  ['remote', 'oauth', 'https://other.example', false]
] as const)('checks %s %s at %s on Copy and Retry', async (kind, authMode, url, supported) => {
  const row = savedGateway()
  Object.assign(row, { authMode, id: kind === 'missing' ? 'removed' : 'saved', kind, url })
  vi.useFakeTimers()
  try {
    const first = fakeBackends(new Uint8Array(2), { importFails: true })
    vi.mocked(transferRequest).mockImplementation(first.request)
    startTransfer(SOURCE, agent, CHOICES)
    await vi.runAllTimersAsync()
    const retry = fakeBackends(new Uint8Array(2))
    vi.mocked(transferRequest).mockImplementation(retry.request)
    retryTransfer($agentTransfers.get()[transferKey(SOURCE)])
    await vi.runAllTimersAsync()
    for (const { calls } of [first, retry]) {
      expect(calls.some(({ req }) => ADDS(req))).toBe(supported)
      expect(calls.length === 0).toBe(!supported)
    }
    expect($agentTransfers.get()[transferKey(SOURCE)].status.kind).toBe(supported ? 'done' : 'failed')
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

it('undoes every copy run to the machine, the first and its retry, not only the first', async () => {
  const row = savedGateway()
  Object.assign(row, { authMode: 'oauth', kind: 'remote' })
  const current = () => $agentTransfers.get()[transferKey(SOURCE)]
  vi.useFakeTimers()
  try {
    vi.mocked(transferRequest).mockImplementation(
      fakeBackends(new Uint8Array(2), { importFails: true, undoArchive: 'run-A' }).request
    )
    startTransfer(SOURCE, agent, CHOICES)
    await vi.runAllTimersAsync()
    vi.mocked(transferRequest).mockImplementation(fakeBackends(new Uint8Array(2), { undoArchive: 'run-B' }).request)
    retryTransfer(current())
    await vi.runAllTimersAsync()
    expect(current().status.kind).toBe('done')
    const undo = fakeBackends(new Uint8Array(2))
    vi.mocked(transferRequest).mockImplementation(undo.request)
    void undoAgentTransfer(current())
    await vi.runAllTimersAsync()
    const undone = undo.calls
      .filter(({ req }) => req.path === '/api/ops/transfer/profiles/undo')
      .map(({ req }) => (req.body as { action_id: string }).action_id)
    expect(undone).toEqual(['run-A', 'run-B'])
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

it('keeps the request key of a start whose replies were all lost: Undo knows the run, Retry resends the key', async () => {
  const row = savedGateway()
  Object.assign(row, { authMode: 'oauth', kind: 'remote' })
  const current = () => $agentTransfers.get()[transferKey(SOURCE)]
  const backend = fakeBackends(new Uint8Array(2))
  const keys: string[] = []
  let lost = true
  vi.mocked(transferRequest).mockImplementation(async (owner, req) => {
    if (ADDS(req)) {
      keys.push((req.body as { request_key: string }).request_key)
      if (lost) {
        throw new Error('502: the reply was lost')
      }
    }
    if (req.path === '/api/ops/transfer/pack') {
      await backend.request(owner, req)
      return { archive: '/home/u/.hermes/backups/b.zip', profiles: [{ name: 'coder', sign_ins: ['openai-codex'] }] }
    }
    return backend.request(owner, req)
  })
  vi.useFakeTimers()
  try {
    startTransfer(SOURCE, agent, CHOICES)
    await vi.runAllTimersAsync()
    expect(current().status.kind).toBe('failed')
    expect(current().points.get(agent.id)?.pendingKey).toBe(keys[0]) // Undo resolves it: runIdFor
    const sentBefore = backend.calls.length
    // The cloud machine's own id for key 'k': sha256("default\0k")[:32] (import_ops._action_id).
    expect(await runIdFor('k')).toBe('f1482505dc5d8e7e4141f1de1170bce2')
    lost = false
    retryTransfer(current())
    // The run id is a real SHA-256 (off the timer queue): let it land, then the polls run.
    await vi.waitFor(async () => {
      await vi.runAllTimersAsync()
      expect(current().status.kind).toBe('done')
    })
    expect(new Set(keys)).toEqual(new Set([keys[0]]))
    // The machine has that run: Retry follows it to its end, never packing or uploading again.
    const retried = backend.calls.slice(sentBefore).map(({ req }) => req.path.split('?')[0])
    expect(retried).not.toContain('/api/ops/transfer/pack')
    expect(retried).not.toContain('/api/ops/transfer/chunk')
    expect(current().status.kind).toBe('done')
    // The resumed run still lists the sign-ins to redo, from the first attempt's pack.
    expect((current().status as { result: { signIns: Record<string, string[]> } }).result.signIns).toEqual({
      coder: ['openai-codex']
    })
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

it('keeps resuming an accepted run after lost polls, and takes a first answer that is already the end', async () => {
  const row = savedGateway()
  Object.assign(row, { authMode: 'oauth', kind: 'remote' })
  const current = () => $agentTransfers.get()[transferKey(SOURCE)]
  const backend = fakeBackends(new Uint8Array(2))
  const packs: number[] = []
  let mode: 'lost-start' | 'running-then-lost' | 'finished' = 'lost-start'
  let statusCalls = 0
  vi.mocked(transferRequest).mockImplementation(async (owner, req) => {
    const path = req.path.split('?')[0]
    if (path === '/api/ops/transfer/pack') {
      packs.push(1)
    }
    if (ADDS(req) && mode === 'lost-start') {
      throw new Error('502: the reply was lost')
    }
    if (path === '/api/ops/transfer/profiles/status') {
      statusCalls += 1
      if (mode === 'running-then-lost') {
        if (statusCalls > 1) {
          throw new Error('502: gateway restarting')
        }
        return { exit_code: null, lines: ['working'], running: true }
      }
      if (mode === 'finished') {
        if (statusCalls > 1) {
          throw new Error('502: gateway restarting')
        }
        return { exit_code: 0, lines: ['done'], result: { created: [{ name: 'coder' }], failed: [] }, running: false }
      }
    }
    return backend.request(owner, req)
  })
  vi.useFakeTimers()
  try {
    startTransfer(SOURCE, agent, CHOICES)
    await vi.runAllTimersAsync()
    expect(current().status.kind).toBe('failed')
    expect(packs).toHaveLength(1)

    // Retry 1: the machine has the run (still running), then every poll is lost.
    mode = 'running-then-lost'
    statusCalls = 0
    retryTransfer(current())
    await vi.waitFor(async () => {
      await vi.runAllTimersAsync()
      expect(current().status.kind).toBe('failed')
    })

    // Retry 2: still that run (the key was kept), and its first answer is already the end.
    mode = 'finished'
    statusCalls = 0
    retryTransfer(current())
    await vi.waitFor(async () => {
      await vi.runAllTimersAsync()
      expect(current().status.kind).toBe('done')
    })
    expect(packs).toHaveLength(1) // neither Retry packed (or uploaded) again
    expect(statusCalls).toBe(1) // the terminal first answer was used, never polled past
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

it.each(['edited', 'label', 'chunk dispatch', 'backup dispatch', 'recovery'])(
  'pins the confirmed source through Retry: %s',
  async mode => {
    const source = { connectionId: 'remote', profile: 'work' }
    const row = { id: 'remote', kind: 'remote', label: 'Original', url: 'https://SOURCE.example:443/' }
    const destination = savedGateway()
    vi.stubGlobal('window', {
      hermesDesktop: { connections: { list: async () => ({ connections: [row, destination] }) } }
    })
    const current = () => $agentTransfers.get()[transferKey(source)]
    const backend = fakeBackends(new Uint8Array(2), { importFails: mode === 'recovery' })
    const sent: string[] = []
    let offline = mode !== 'recovery'
    const dispatch = withCloudSignInSentinel(async (owner: TransferEndpoint, req: HermesApiRequest) => {
      if (offline) {
        throw new Error('offline')
      }
      if (owner.connectionId === row.id) {
        if (
          (mode === 'chunk dispatch' && req.path.includes('/backup/chunk')) ||
          (mode === 'backup dispatch' && req.path === '/api/ops/transfer/pack')
        ) {
          row.url = 'https://second.example'
        }
        checkTransferDestination(req.expectedTransferUrl, row.url)
        sent.push(row.url)
        return backend.request(SOURCE, req)
      }
      return backend.request(owner, req)
    })
    vi.mocked(transferRequest).mockImplementation((owner, req) => dispatch(owner, req).then(unwrapCloudSignInIpc))
    vi.useFakeTimers()
    try {
      startTransfer(source, agent, CHOICES)
      await vi.runAllTimersAsync()
      expect(current().status.kind).toBe('failed')
      offline = false
      row.label = 'Edited'
      row.url = mode === 'edited' || mode === 'recovery' ? 'https://second.example' : 'https://source.example'
      backend.calls.length = 0
      retryTransfer(current())
      await vi.runAllTimersAsync()
      expect(sent).not.toContain('https://second.example')
      expect(current().status.kind).toBe(mode === 'label' ? 'done' : 'failed')
      expect(backend.calls.some(({ req }) => ADDS(req))).toBe(mode === 'label')
      if (mode === 'recovery') {
        void undoAgentTransfer(current())
        await vi.runAllTimersAsync()
        expect(backend.calls.some(({ req }) => req.path === '/api/ops/transfer/profiles/undo')).toBe(true)
      }
    } finally {
      vi.unstubAllGlobals()
      vi.useRealTimers()
      $agentTransfers.set({})
      vi.mocked(transferRequest).mockReset()
    }
  }
)

it.each(['unchanged', 'host edited at chunk dispatch'])('pins a confirmed SSH source at dispatch: %s', async mode => {
  const source = { connectionId: 'box', profile: 'work' }
  const row = { host: 'one.example', id: 'box', kind: 'ssh', label: 'Box', user: 'me' }
  const destination = savedGateway()
  vi.stubGlobal('window', {
    hermesDesktop: { connections: { list: async () => ({ connections: [{ ...row }, destination] }) } }
  })
  const current = () => $agentTransfers.get()[transferKey(source)]
  const backend = fakeBackends(new Uint8Array(2))
  const read: string[] = []
  const dispatch = withCloudSignInSentinel(async (owner: TransferEndpoint, req: HermesApiRequest) => {
    if (owner.connectionId !== row.id) {
      return backend.request(owner, req)
    }
    // The renderer already checked the registry; the row changes before Electron sends.
    if (mode !== 'unchanged' && req.path.includes('/backup/chunk')) {
      row.host = 'two.example'
    }
    checkTransferSource(req.expectedTransferSource, row)
    read.push(row.host)
    return backend.request(SOURCE, req)
  })
  vi.mocked(transferRequest).mockImplementation((owner, req) => dispatch(owner, req).then(unwrapCloudSignInIpc))
  vi.useFakeTimers()
  try {
    startTransfer(source, agent, CHOICES)
    await vi.runAllTimersAsync()
    expect(read).not.toContain('two.example')
    expect(current().status.kind).toBe(mode === 'unchanged' ? 'done' : 'failed')
    expect(backend.calls.some(({ req }) => ADDS(req))).toBe(mode === 'unchanged')
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

// A profile-specific remote with no saved connection: main resolves its route, so the pin is that route. An
// ambient `local` owner (a timed-out reconnect) is not a request bound to this computer: it is pinned too.
it.each([
  ['unchanged', undefined],
  ['remote edited at chunk dispatch', undefined],
  ['remote edited at chunk dispatch', 'local']
] as const)('pins a source without a saved connection at dispatch: %s (ambient owner %s)', async (mode, ambient) => {
  vi.mocked(ambientOwnerConnectionId).mockReturnValue(ambient)
  const route = { kind: 'remote', url: 'https://one.example' }
  const destination = savedGateway()
  vi.stubGlobal('window', {
    hermesDesktop: {
      connections: { list: async () => ({ connections: [destination] }) },
      transferSource: async () => routeTransferSource(route)
    }
  })
  const current = () => $agentTransfers.get()[transferKey(transferOwner(SOURCE))]
  const backend = fakeBackends(new Uint8Array(2))
  const read: string[] = []
  const dispatch = withCloudSignInSentinel(async (owner: TransferEndpoint, req: HermesApiRequest) => {
    if (owner !== SOURCE && owner.connectionId !== null) {
      return backend.request(owner, req)
    }
    if (mode !== 'unchanged' && req.path.includes('/backup/chunk')) {
      route.url = 'https://two.example'
    }
    checkRouteTransferSource(req.expectedTransferSource, route)
    read.push(route.url)
    return backend.request(SOURCE, req)
  })
  vi.mocked(transferRequest).mockImplementation((owner, req) => dispatch(owner, req).then(unwrapCloudSignInIpc))
  vi.useFakeTimers()
  try {
    startTransfer(SOURCE, agent, CHOICES)
    await vi.runAllTimersAsync()
    expect(read).not.toContain('https://two.example')
    expect(current().status.kind).toBe(mode === 'unchanged' ? 'done' : 'failed')
    expect(backend.calls.some(({ req }) => ADDS(req))).toBe(mode === 'unchanged')
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
    vi.mocked(ambientOwnerConnectionId).mockReturnValue(undefined)
  }
})

it.each(['Retry', 'Undo', 'mid-upload', 'label'])('checks the saved destination on %s', async action => {
  const row = savedGateway()
  const backend = fakeBackends(new Uint8Array(2), { importFails: action === 'Retry' })
  const current = () => $agentTransfers.get()[transferKey(SOURCE)]
  vi.mocked(transferRequest).mockImplementation(async (owner, req) => {
    const result = await backend.request(owner, req)
    if (action === 'mid-upload' && req.path === '/api/ops/transfer/chunk') {
      row.url = 'https://two.cloud.example'
    }
    return result
  })
  vi.useFakeTimers()
  try {
    startTransfer(SOURCE, agent, CHOICES)
    await vi.runAllTimersAsync()
    if (action !== 'mid-upload') {
      expect(current().status.kind).toBe(action === 'Retry' ? 'failed' : 'done')
      backend.calls.length = 0
      row.label = 'Renamed'
      if (action !== 'label') {
        row.url = 'https://two.cloud.example'
      }
      if (action === 'Retry') {
        retryTransfer(current())
      } else {
        void undoAgentTransfer(current())
      }
      await vi.runAllTimersAsync()
    }
    const writes = backend.calls.filter(({ req }) => ADDS(req) || req.path === '/api/ops/transfer/profiles/undo')
    expect(writes).toHaveLength(action === 'label' ? 1 : 0)
    if (action !== 'label') {
      expect(current().status.kind).toBe('failed')
    }
    if (action === 'Retry' || action === 'Undo') {
      expect(current().points.get(agent.id)?.archive).toBe('/cloud/pre-transfer.zip')
    }
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

it('prevents overlapping restores when different dashboards resolve to the same saved connection', async () => {
  savedGateway()
  const backend = fakeBackends(new Uint8Array(2))
  const polls: TransferEndpoint[] = []
  vi.mocked(transferRequest).mockImplementation(async (owner, req) => {
    if (req.path.startsWith('/api/ops/transfer/profiles/status')) {
      polls.push(owner)
      return new Promise<never>(() => undefined)
    }
    return backend.request(owner, req)
  })
  vi.useFakeTimers()
  try {
    startTransfer(SOURCE, agent, CHOICES)
    startTransfer(
      { ...SOURCE, profile: 'work' },
      { ...agent, id: 'new', dashboardUrl: 'https://new.cloud.example' },
      CHOICES
    )
    await vi.runAllTimersAsync()
    expect(backend.calls.filter(({ req }) => ADDS(req))).toHaveLength(1)
    expect(polls).toEqual([cloudEndpoint('saved')])
  } finally {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    $agentTransfers.set({})
    vi.mocked(transferRequest).mockReset()
  }
})

it('never offers two agents of one copy the same name', () => {
  const agents = [
    { displayName: 'Work', name: 'default' },
    { displayName: '', name: 'work' }
  ]
  const names = planAgentNames(agents, ['default'], 'box')
  expect(names[1]).toBe('work')
  expect(new Set(names).size).toBe(2)
})
