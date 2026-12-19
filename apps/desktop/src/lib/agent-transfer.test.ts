import { describe, expect, it, vi } from 'vitest'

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

import {
  base64Bytes,
  CHUNK_BYTES,
  cloudEndpoint,
  createUndoLedger,
  failureText,
  ImportReplyLost,
  RestoreUnknown,
  runBackup,
  transferAgent,
  type TransferEndpoint,
  type TransferProgress,
  type TransferRequestFn,
  TransferRestoreError,
  TransferTargetChanged,
  undoTransfer
} from './agent-transfer'
import { runIdFor } from './agent-transfer-profiles'

const SOURCE: TransferEndpoint = { connectionId: null, profile: 'coder' }
const TARGET = cloudEndpoint('cloud-1')
const instant = { sleep: async () => undefined }

const b64 = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes))
const unb64 = (data: string) => Uint8Array.from(atob(data), c => c.charCodeAt(0))

interface Call {
  owner: TransferEndpoint
  req: HermesApiRequest
}

interface FakeOptions {
  /** Chunk size the fake source answers with (the real one honours `length`). */
  chunk?: number
  /** Target status polls that fail first. */
  flaky?: number
  /** Answer the import status as failed after reporting the undo point. */
  importFails?: boolean
  keepHost?: boolean
  /** The source chunk reads that fail first. */
  sourceFlaky?: number
  /** The target loses everything past this offset once, answering 409 offset_gap. */
  gapAt?: number
  undoArchive?: null | string
  /** What the cloud agent's finished restore reports it switched off. */
  messagingOff?: string[]
  /** How many scheduled jobs the cloud agent's finished restore reports it paused. */
  routinesPaused?: number
  /** How many jobs the source's `hermes backup --routines-paused` reports it paused. */
  backupPaused?: number
}

/** Both backends with the contract's routes. */
function fakeBackends(archive: Uint8Array, options: FakeOptions = {}) {
  const { chunk = CHUNK_BYTES, keepHost = true, importFails = false } = options
  const undoArchive = options.undoArchive === undefined ? '/cloud/pre-transfer.zip' : options.undoArchive
  const calls: Call[] = []
  let failures = options.flaky ?? 0
  let sourceFailures = options.sourceFlaky ?? 0
  let gapAt = options.gapAt
  const polls: Record<string, number> = {}
  const uploads = new Map<string, Uint8Array>()
  let uploadSeq = 0

  type Handler = (req: HermesApiRequest, params: URLSearchParams, side: string, path: string) => unknown

  const sourceChunk: Handler = (_req, params) => {
    if (sourceFailures > 0) {
      sourceFailures -= 1

      throw new Error('temporary disconnect')
    }

    const offset = Number(params.get('offset'))
    const slice = archive.subarray(offset, offset + Math.min(chunk, Number(params.get('length'))))

    return { data: b64(slice), done: offset + slice.length >= archive.length, offset, size: archive.length }
  }

  const targetChunk: Handler = req => {
    const body = req.body as { data: string; offset: number; upload_id: null | string }
    const id = body.upload_id || `up-${(uploadSeq += 1)}`
    const have = uploads.get(id) ?? new Uint8Array()

    if (gapAt !== undefined && body.offset > gapAt) {
      uploads.set(id, have.subarray(0, gapAt))
      gapAt = undefined

      throw new Error(`409: {"detail": "offset_gap", "received": ${uploads.get(id)!.length}}`)
    }

    if (body.offset > have.length) {
      throw new Error(`409: {"detail": "offset_gap", "received": ${have.length}}`)
    }

    const next = new Uint8Array([...have.subarray(0, body.offset), ...unb64(body.data)])
    uploads.set(id, next)

    return { received: next.length, upload_id: id }
  }

  const restore: Handler = req => {
    const body = req.body as { size: number; upload_id: string }

    if (uploads.get(body.upload_id)?.length !== body.size) {
      throw new Error('409: {"detail": "size mismatch"}')
    }

    return { archive: '/tmp/in.zip', keep_host: true, name: 'import', ok: true, pid: 1 }
  }

  const actionStatus: Handler = (_req, _params, side, path) => {
    if (side !== 'local' && failures > 0) {
      failures -= 1

      throw new Error('502: gateway restarting')
    }

    polls[`${side}${path}`] = (polls[`${side}${path}`] ?? 0) + 1
    const running = polls[`${side}${path}`] < 2
    const undo = side !== 'local' ? { undo_archive: undoArchive } : {}

    if (!running && importFails && side !== 'local') {
      return { exit_code: 1, lines: ['a', 'b', 'c', 'Error: disk full'], running: false, ...undo }
    }

    const off = !running && side !== 'local' && options.messagingOff ? { messaging_off: options.messagingOff } : {}
    const paused =
      !running && side !== 'local' && options.routinesPaused ? { routines_paused: options.routinesPaused } : {}
    const lines =
      !running && side === 'local' && options.backupPaused
        ? ['working', `Routines paused: ${options.backupPaused}`]
        : ['working']

    return { exit_code: running ? null : 0, lines, running, ...undo, ...off, ...paused }
  }

  // A copy of agents (lib/agent-transfer-profiles): the source packs, the cloud machine adds them.
  const runStatus: Handler = (_req, _params, side, path) => {
    if (failures > 0) {
      failures -= 1

      throw new Error('502: gateway restarting')
    }
    polls[`${side}${path}`] = (polls[`${side}${path}`] ?? 0) + 1
    const running = polls[`${side}${path}`] < 2
    if (!running && importFails) {
      return { exit_code: 1, lines: ['Error: disk full'], running: false }
    }
    return {
      exit_code: running ? null : 0,
      lines: ['working'],
      result: { created: [{ name: 'coder' }], failed: [] },
      running
    }
  }

  const routes: Record<string, Handler> = {
    '/api/ops/transfer/pack': () => ({
      archive: '/home/u/.hermes/backups/b.zip',
      profiles: [{ name: 'coder', sign_ins: [] }]
    }),
    '/api/ops/transfer/pack/discard': () => ({ ok: true }),
    '/api/ops/transfer/profiles': req =>
      req.method === 'POST'
        ? restore(req, new URLSearchParams(), '', '') && {
            action_id: undoArchive ?? 'run-1',
            name: 'profiles',
            ok: true
          }
        : { host: 'box', names: ['default'] },
    '/api/ops/transfer/profiles/status': runStatus,
    '/api/ops/transfer/profiles/undo': () => ({ failed: [], ok: true, removed: ['coder'] }),
    '/api/ops/backup': () => ({ archive: '/home/u/.hermes/backups/b.zip', name: 'backup' }),
    '/api/ops/backup/chunk': sourceChunk,
    '/api/ops/import': () => ({ name: 'import', ok: true }),
    '/api/ops/transfer/chunk': targetChunk,
    '/api/ops/transfer/restore': restore,
    '/api/status': () => (keepHost ? { import_keep_host: 1, profile_import: 1, version: 'x' } : { version: 'old' })
  }

  const request: TransferRequestFn = async <T>(owner: TransferEndpoint, req: HermesApiRequest) => {
    calls.push({ owner, req })
    const [path, query = ''] = req.path.split('?')
    const handler = routes[path] ?? (path.endsWith('/status') ? actionStatus : undefined)

    if (!handler) {
      throw new Error(`unexpected ${req.method ?? 'GET'} ${req.path}`)
    }

    return handler(req, new URLSearchParams(query), owner.connectionId ?? 'local', path) as T
  }

  return { calls, request, uploads }
}

const targetCalls = (calls: Call[]) => calls.filter(c => c.owner === TARGET)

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

it('keeps one recovery model: the copy store has no unknown-restore state or its hooks', async () => {
  const store = await import('@/store/agent-transfer')
  // A copy recovers through its run ledger (request keys, run ids); the replace-era unknown restore
  // (checkRestore / pauseRestore / pollUndo) has no producer left, so none of it stays wired in.
  expect(Object.keys(store)).not.toEqual(expect.arrayContaining(['checkRestore']))
  expect(Object.keys(store)).not.toEqual(expect.arrayContaining(['pauseRestore']))
  expect(Object.keys(store.$busyTransferTargets.get())).toEqual(['activity'])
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

describe('transferAgent', () => {
  it('sends the jobs paused, so a cloud agent that does not pause them on restore still never runs them', async () => {
    // An agent older than the restore's --routines-paused reports no count of its own.
    const { calls, request } = fakeBackends(new Uint8Array(10), { backupPaused: 3 })

    const result = await transferAgent(request, SOURCE, TARGET, () => undefined, { timing: instant })

    expect(calls.find(c => c.req.path === '/api/ops/backup')?.req.body).toEqual({ routines_paused: true })
    expect(result.routinesPaused).toBe(3)
  })

  it('streams the archive chunk by chunk from the source to the cloud agent, then restores it', async () => {
    const archive = Uint8Array.from({ length: 300 }, (_, i) => i % 251)

    const { calls, request, uploads } = fakeBackends(archive, {
      chunk: 90,
      flaky: 3,
      messagingOff: ['Telegram', 'Discord'],
      routinesPaused: 2
    })

    const progress: TransferProgress[] = []

    const result = await transferAgent(request, SOURCE, TARGET, p => progress.push(p), { timing: instant })

    expect(result).toEqual({
      gatewayDown: false,
      messagingOff: ['Telegram', 'Discord'],
      routinesPaused: 2,
      undoArchive: '/cloud/pre-transfer.zip'
    })
    expect(progress[0].phase).toBe('backup')
    expect(progress.at(-1)?.phase).toBe('restore')
    expect(progress.filter(p => p.phase === 'upload').map(p => p.fraction)).toEqual([0, 0.3, 0.6, 0.9, 1])

    const reads = calls.filter(c => c.req.path.startsWith('/api/ops/backup/chunk'))
    expect(reads.every(c => c.owner === SOURCE)).toBe(true)
    expect(reads[0].req.path).toContain(`archive=${encodeURIComponent('/home/u/.hermes/backups/b.zip')}`)
    expect(reads[0].req.path).toContain(`length=${CHUNK_BYTES}`)

    // Each source chunk goes to the target as the same base64 string, interleaved read → write.
    const writes = calls.filter(c => c.req.path === '/api/ops/transfer/chunk')
    expect(writes).toHaveLength(4)
    expect(writes.every(c => c.owner === TARGET && c.req.method === 'POST' && !c.req.upload)).toBe(true)
    const order = calls.map(c => c.req.path.split('?')[0]).filter(p => p.includes('chunk'))
    expect(order).toEqual(Array(4).fill(['/api/ops/backup/chunk', '/api/ops/transfer/chunk']).flat())
    expect(writes.map(c => (c.req.body as { offset: number }).offset)).toEqual([0, 90, 180, 270])
    expect(uploads.get('up-1')).toEqual(archive)

    const restore = calls.find(c => c.req.path === '/api/ops/transfer/restore')!
    expect(restore).toMatchObject({ owner: TARGET, req: { body: { size: 300, upload_id: 'up-1' }, method: 'POST' } })
    expect(calls.some(c => c.owner === TARGET && c.req.path === '/api/actions/import/status?lines=40')).toBe(true)
  })

  it('asks for an update when the cloud agent predates --keep-host, before touching anything', async () => {
    const { calls, request } = fakeBackends(new Uint8Array([1, 2, 3]), { keepHost: false })

    await expect(transferAgent(request, SOURCE, TARGET, () => undefined, { timing: instant })).rejects.toThrow(
      'This cloud agent needs a Hermes update before it can receive a transfer.'
    )
    expect(calls.map(c => c.req.path)).toEqual(['/api/status'])
  })

  it('retries a transient read and re-syncs after the target reports an offset gap', async () => {
    const archive = Uint8Array.from({ length: 250 }, (_, i) => i % 7)
    const { request, uploads } = fakeBackends(archive, { chunk: 100, gapAt: 50, sourceFlaky: 1 })

    await transferAgent(request, SOURCE, TARGET, () => undefined, { timing: instant })

    expect(uploads.get('up-1')).toEqual(archive)
  })

  it('refuses a truncated archive instead of restoring it', async () => {
    const { calls, request } = fakeBackends(new Uint8Array([1, 2, 3]))

    const truncated: TransferRequestFn = async <T>(owner: TransferEndpoint, req: HermesApiRequest) =>
      req.path.startsWith('/api/ops/backup/chunk')
        ? ({ data: b64(new Uint8Array([1])), done: true, offset: 0, size: 2 } as T)
        : request<T>(owner, req)

    await expect(transferAgent(truncated, SOURCE, TARGET, () => undefined, { timing: instant })).rejects.toThrow(
      'The backup changed while it was being read. Try again.'
    )
    expect(calls.some(c => c.req.path === '/api/ops/transfer/restore')).toBe(false)
  })

  it('stops copying when canceled and never asks the cloud agent to restore', async () => {
    const controller = new AbortController()

    const backend = fakeBackends(
      Uint8Array.from({ length: 300 }, (_, i) => i),
      { chunk: 100 }
    )

    const request: TransferRequestFn = async <T>(owner: TransferEndpoint, req: HermesApiRequest) => {
      const response = await backend.request<T>(owner, req)

      if (req.path === '/api/ops/transfer/chunk') {
        controller.abort(new Error('user canceled'))
      }

      return response
    }

    await expect(
      transferAgent(request, SOURCE, TARGET, () => undefined, { signal: controller.signal, timing: instant })
    ).rejects.toThrow('user canceled')
    expect(backend.calls.filter(c => c.req.path === '/api/ops/transfer/chunk')).toHaveLength(1)
    expect(backend.calls.some(c => c.req.path === '/api/ops/transfer/restore')).toBe(false)
  })

  it('reports the undo point as soon as it appears and keeps it on a failed restore', async () => {
    const { request } = fakeBackends(new Uint8Array([1]), { importFails: true })
    const seen: string[] = []

    const error = await transferAgent(request, SOURCE, TARGET, () => undefined, {
      onUndoArchive: archive => seen.push(archive),
      timing: instant
    }).catch(caught => caught)

    expect(error).toBeInstanceOf(TransferRestoreError)
    expect(error).toMatchObject({ message: 'b\nc\nError: disk full', undoArchive: '/cloud/pre-transfer.zip' })
    expect(seen).toEqual(['/cloud/pre-transfer.zip'])
  })

  it('treats a finished restore that never reported its undo point as an error', async () => {
    const { request } = fakeBackends(new Uint8Array([1]), { undoArchive: null })

    await expect(transferAgent(request, SOURCE, TARGET, () => undefined, { timing: instant })).rejects.toThrow(
      'The cloud agent did not report its undo point.'
    )
  })

  it('rides out ten failed restore polls and stops at the eleventh', async () => {
    await expect(
      transferAgent(fakeBackends(new Uint8Array([1]), { flaky: 10 }).request, SOURCE, TARGET, () => undefined, {
        timing: instant
      })
    ).resolves.toEqual({
      gatewayDown: false,
      messagingOff: [],
      routinesPaused: 0,
      undoArchive: '/cloud/pre-transfer.zip'
    })

    const { calls, request } = fakeBackends(new Uint8Array([1]), { flaky: 11 })

    await expect(transferAgent(request, SOURCE, TARGET, () => undefined, { timing: instant })).rejects.toThrow(
      '502: gateway restarting'
    )
    expect(targetCalls(calls).filter(c => c.req.path.includes('/status?'))).toHaveLength(11)
  })

  // The status route answers `running: false, exit_code: null` when it has no record of the import.
  it('treats a status read without a result as unknown, not as a failed import', async () => {
    const backend = fakeBackends(new Uint8Array([1]))
    const request: TransferRequestFn = async <T>(owner: TransferEndpoint, req: HermesApiRequest) =>
      owner === TARGET && req.path.includes('/status?')
        ? ({ exit_code: null, lines: [], running: false } as T)
        : backend.request<T>(owner, req)
    const polling = new AbortController().signal
    await expect(
      transferAgent(request, SOURCE, TARGET, () => undefined, { polling, timing: instant })
    ).rejects.toBeInstanceOf(RestoreUnknown)
  })

  it.each(['restore', 'undo'])('follows an accepted %s whose reply body was lost', async action => {
    const backend = fakeBackends(new Uint8Array([1]))
    const accepted = action === 'restore' ? '/api/ops/transfer/restore' : '/api/ops/import'
    const request: TransferRequestFn = async <T>(owner: TransferEndpoint, req: HermesApiRequest) => {
      const reply = await backend.request<T>(owner, req)
      if (req.path === accepted) {
        throw new ImportReplyLost('Import accepted but reply lost')
      }
      return reply
    }
    const polling = new AbortController().signal
    const run =
      action === 'restore'
        ? transferAgent(request, SOURCE, TARGET, () => undefined, { polling, timing: instant })
        : undoTransfer(request, TARGET, '/cloud/pre-transfer.zip', undefined, instant, polling)
    await run
    expect(backend.calls.filter(({ req }) => req.path === accepted)).toHaveLength(1)
    expect(targetCalls(backend.calls).some(({ req }) => req.path.includes('/status?'))).toBe(true)
  })
})

describe('runBackup', () => {
  it('rejects a backup response without a path before polling', async () => {
    const calls: string[] = []

    const request: TransferRequestFn = async <T>(_owner: TransferEndpoint, req: HermesApiRequest) => {
      calls.push(req.path)

      return { name: 'backup' } as T
    }

    await expect(runBackup(request, SOURCE, undefined, { timing: instant })).rejects.toThrow(
      'The backup did not say where it was written.'
    )
    expect(calls).toEqual(['/api/ops/backup'])
  })
})

describe('base64Bytes', () => {
  it('counts decoded bytes from padding alone', () => {
    for (const length of [0, 1, 2, 3, 4, 5]) {
      expect(base64Bytes(b64(new Uint8Array(length)))).toBe(length)
    }
  })
})

describe('failureText', () => {
  it("names the files the import could not restore, not the log's last lines", () => {
    const lines = [
      'Import incomplete: 355 files restored in 3.2s',
      '  Target: ~/.',
      '',
      '  Warnings (1 files skipped):',
      '  memories/MEMORY.md: [Errno 13] Permission denied',
      'Running in Docker: start the gateway with hermes gateway run',
      'Import incomplete: 1 file(s) were not restored (see Warnings above). Fix the cause and re-run the import.'
    ]

    expect(failureText(lines)).toBe('Warnings (1 files skipped):\nmemories/MEMORY.md: [Errno 13] Permission denied')
    expect(failureText(['a', 'b', 'c', 'Error: bad archive'])).toBe('b\nc\nError: bad archive')
  })

  it('stops at the end of the warning list and says a retry may finish an import that installed memory providers', () => {
    const lines = [
      '  Warnings (1 files skipped):',
      '  _external/.honcho/config.json: left out because no memory provider installed when this import started declares this path',
      '',
      'Note: The hermes-agent codebase was not included in the backup.',
      '  If this is a fresh install, run: hermes update',
      "Import incomplete: 1 file(s) were not restored (see Warnings above). This import installed memory provider plugin 'honcho'; running the same import again may restore 1 of them.",
      '  hermes -p default import --force --keep-host -- /cloud/backups/transfer-upload.zip',
      'Run the same import again; it may restore them.'
    ]

    expect(failureText(lines).split('\n')).toEqual([
      'Warnings (1 files skipped):',
      '_external/.honcho/config.json: left out because no memory provider installed when this import started declares this path',
      'Try again: this run installed memory provider plugins, and the next run may restore these files.'
    ])
  })

  it('takes the retry line only as the last non-empty line of the log', () => {
    const lines = [
      '  Warnings (1 files skipped):',
      '  memories/MEMORY.md: [Errno 13] Permission denied',
      '',
      'Run the same import again; it may restore them.',
      'Import incomplete: 1 file(s) were not restored (see Warnings above). Fix the cause and re-run the import.'
    ]

    expect(failureText(lines)).toBe('Warnings (1 files skipped):\nmemories/MEMORY.md: [Errno 13] Permission denied')
    expect(
      failureText([
        '  hermes -p default import --force -- /b.zip',
        'Run the same import again; it may restore them.',
        ''
      ])
        .split('\n')
        .at(-1)
    ).toBe('Try again: this run installed memory provider plugins, and the next run may restore these files.')
  })

  it('promises nothing when other files failed too', () => {
    const lines = [
      '  Warnings (2 files skipped):',
      '  memories/MEMORY.md: [Errno 13] Permission denied',
      '  _external/.honcho/config.json: left out because no memory provider installed when this import started declares this path',
      '',
      "Import incomplete: 2 file(s) were not restored (see Warnings above). This import installed memory provider plugin 'honcho'; running the same import again may restore 1 of them.",
      '  hermes -p default import --force --keep-host -- /cloud/backups/transfer-upload.zip',
      'Fix the cause for the other 1, then run the same import again; it may restore the 1 left out for now.'
    ]

    expect(failureText(lines).split('\n')).toEqual([
      'Warnings (2 files skipped):',
      'memories/MEMORY.md: [Errno 13] Permission denied',
      '_external/.honcho/config.json: left out because no memory provider installed when this import started declares this path'
    ])
  })
})

describe('createUndoLedger', () => {
  it('keeps the first undo point for an agent: a retry never replaces it', () => {
    const ledger = createUndoLedger()
    ledger.record('agent-1', { archive: '/cloud/first.zip', target: TARGET })
    ledger.record('agent-1', { archive: '/cloud/half-restored.zip', target: TARGET })

    expect(ledger.get('agent-1')?.archive).toBe('/cloud/first.zip')
    ledger.clear('agent-1')
    expect(ledger.get('agent-1')).toBeUndefined()
  })
})

describe('undoTransfer', () => {
  it('restores the cloud agent from its own pre-transfer backup, keeping its host', async () => {
    const { calls, request } = fakeBackends(new Uint8Array())

    await undoTransfer(request, TARGET, '/cloud/pre-transfer.zip', () => undefined, instant)

    expect(calls[0]).toEqual({
      owner: TARGET,
      req: {
        body: { archive: '/cloud/pre-transfer.zip', force: true, keep_host: true },
        method: 'POST',
        path: '/api/ops/import'
      }
    })
    expect(calls.at(-1)?.req.path).toBe('/api/actions/import/status?lines=40')
  })

  it('asks for the undo again, never the transfer it reverses, when a second run may finish it', async () => {
    const lines = [
      '  Warnings (1 files skipped):',
      "  _external/host-state/marker.txt: left out because no memory provider installed when this import started declares this path; this import installed memory provider plugin 'hostprov', so running the same import again may restore this file",
      '',
      "Import incomplete: 1 file(s) were not restored (see Warnings above). This import installed memory provider plugin 'hostprov'; running the same import again may restore 1 of them.",
      '  hermes -p default import --force --keep-host -- /cloud/backups/undo.zip',
      'Run the same import again; it may restore them.'
    ]

    const request: TransferRequestFn = async <T>(_owner: TransferEndpoint, req: HermesApiRequest) =>
      (req.path === '/api/ops/import' ? { name: 'import', ok: true } : { exit_code: 1, lines, running: false }) as T

    const failure = await undoTransfer(request, TARGET, '/cloud/backups/undo.zip', undefined, instant).catch(
      (error: Error) => error
    )

    expect(failure).toBeInstanceOf(Error)
    expect((failure as Error).message).not.toMatch(/transfer/i)
    expect((failure as Error).message.split('\n').at(-1)).toBe(
      'Try again: this run installed memory provider plugins, and the next run may restore these files.'
    )
  })

  it('refuses without an undo archive before sending an import', async () => {
    const { calls, request } = fakeBackends(new Uint8Array())

    await expect(undoTransfer(request, TARGET, '', undefined, instant)).rejects.toThrow(
      'The cloud agent did not keep a backup to undo with.'
    )
    expect(calls).toHaveLength(0)
  })
})
