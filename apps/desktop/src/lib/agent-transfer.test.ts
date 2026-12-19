import { describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'

import {
  base64Bytes,
  CHUNK_BYTES,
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
  undoTransfer
} from './agent-transfer'
import { b64, fakeBackends, instant, SOURCE, TARGET, targetCalls } from './agent-transfer.test-util'

vi.mock('@/lib/hermes-cloud-agents', () => ({ connectCloudAgent: async () => 'saved', transferRequest: vi.fn() }))
vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ambientOwnerConnectionId: vi.fn(() => undefined)
}))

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
