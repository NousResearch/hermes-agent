/** The two fake backends (a source computer and a cloud machine) the agent-transfer tests drive:
 *  every ``/api/ops/*`` route of the transfer contract, in memory. */
import type { HermesApiRequest } from '@/global'

import { CHUNK_BYTES, cloudEndpoint, type TransferEndpoint, type TransferRequestFn } from './agent-transfer'

export const SOURCE: TransferEndpoint = { connectionId: null, profile: 'coder' }
export const TARGET = cloudEndpoint('cloud-1')
export const instant = { sleep: async () => undefined }

export const b64 = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes))
export const unb64 = (data: string) => Uint8Array.from(atob(data), c => c.charCodeAt(0))

export interface Call {
  owner: TransferEndpoint
  req: HermesApiRequest
}

export interface FakeOptions {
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
export function fakeBackends(archive: Uint8Array, options: FakeOptions = {}) {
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

    return { archive: '/home/u/.hermes/backups/in.zip', keep_host: true, name: 'import', ok: true, pid: 1 }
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

export const targetCalls = (calls: Call[]) => calls.filter(c => c.owner === TARGET)
