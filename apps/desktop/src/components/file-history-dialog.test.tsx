// The dialog over a real WebSocket: the real gateway client, a real `ws` server speaking the
// `rollback.file_*` contract, and real files on disk behind it.
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/api/client'
import { $fileHistoryTarget, $restoredFile, openFileHistory } from '@/store/file-history'
import { $gateway } from '@/store/gateway'
import { $previewTabs } from '@/store/preview'
import { $dirtyPreviewUrls } from '@/store/preview-edit'
import { $routeRequest } from '@/store/recovery-requests'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import {
  type FixtureFrame,
  type FixtureServer,
  type FixtureSocket,
  listen,
  publicUrl,
  readyFrame,
  reply,
  shut
} from '../test/ws-gateway-fixture'

import { FileHistoryDialog } from './file-history-dialog'

const digest = (text: string) => createHash('sha256').update(text).digest('hex')
const OLD = { hash: 'a'.repeat(40), reason: 'before write_file', timestamp: 1_790_000_000 }
const NEW = { hash: 'b'.repeat(40), reason: 'before patch', timestamp: 1_790_000_600 }
const CONTENT: Record<string, string> = { [NEW.hash]: 'now\n', [OLD.hash]: 'then\n' }
// Each write renames the versions, as a pruned checkpoint store does.
const named = (hash: string) => `${generation}${hash.slice(1)}`

let client: HermesGateway
let server: FixtureServer
let directory: string
let file: string
let calls: FixtureFrame[]
let generation: number
let mode: 'missing' | 'off' | 'on'

async function answer(socket: FixtureSocket, frame: FixtureFrame) {
  const ours = frame.method.startsWith('rollback.file_')

  if (ours) {
    calls.push(frame)
  }

  if (!ours || mode === 'missing') {
    socket.send(JSON.stringify({ error: { code: -32601, message: 'Method not found' }, id: frame.id, jsonrpc: '2.0' }))

    return
  }

  const { current_hash, hash: asked, path: requested } = frame.params
  const hash = asked && Object.keys(CONTENT).find(key => named(key) === asked)
  const disk = await readFile(requested, 'utf8')

  if (asked && !hash) {
    const data = { detail: 'This version is no longer kept.', reason: 'invalid_checkpoint' }
    socket.send(JSON.stringify({ error: { code: 4001, data, message: data.reason }, id: frame.id, jsonrpc: '2.0' }))

    return
  }

  if (frame.method === 'rollback.file_restore') {
    if (digest(disk) !== current_hash) {
      reply(socket, frame, { error: 'file_changed', ok: false })

      return
    }

    await writeFile(requested, CONTENT[hash]!)
    generation += 1
    reply(socket, frame, { ok: true })

    return
  }

  reply(socket, frame, {
    current_hash: digest(disk),
    enabled: mode === 'on',
    matches: Object.keys(CONTENT)
      .filter(key => CONTENT[key] === disk)
      .map(named)[0],
    preview: hash && {
      diff: CONTENT[hash] === disk ? '' : `--- a/f\n+++ b/f\n@@ -1 +1 @@\n-${disk}+${CONTENT[hash]}`,
      text: CONTENT[hash]
    },
    versions: mode === 'on' ? [OLD, NEW].map(version => ({ ...version, hash: named(version.hash) })) : []
  })
}

const row = (hash: string) =>
  screen.getAllByTestId('file-history-version').find(element => element.dataset.hash === named(hash))!

const state = () =>
  screen.getByTestId('file-history-dialog').querySelector<HTMLElement>('[data-file-history-state]')?.dataset
    .fileHistoryState

async function restoreSelected() {
  await waitFor(() => expect(screen.getByTestId<HTMLButtonElement>('file-history-restore').disabled).toBe(false))
  fireEvent.click(screen.getByTestId('file-history-restore'))
  const confirm = (await screen.findByText('Restore note.txt?')).closest<HTMLElement>('[role="dialog"]')!
  fireEvent.click(within(confirm).getByRole('button', { name: 'Restore this version' }))
}

beforeEach(async () => {
  calls = []
  generation = 0
  mode = 'on'
  directory = await mkdtemp(path.join(tmpdir(), 'hermes-file-history-'))
  file = path.join(directory, 'note.txt')
  await writeFile(file, 'now\n')
  server = await listen()
  server.on('connection', (socket: FixtureSocket) => {
    socket.on('message', bytes => void answer(socket, JSON.parse(String(bytes)) as FixtureFrame))
    socket.send(readyFrame({}))
  })
  // jsdom's own socket class cannot open on Node 26 (it rejects Node's Event); `ws` is a real one.
  const wsPackage = 'ws'
  vi.stubGlobal('WebSocket', (await import(wsPackage)).WebSocket)
  client = new HermesGateway()
  await client.connect(publicUrl(server))
  $gateway.set(client)
  $selectedStoredSessionId.set('stored-1')
  $activeSessionId.set('runtime-1')
})

afterEach(async () => {
  cleanup()
  $fileHistoryTarget.set(null)
  $restoredFile.set(null)
  $previewTabs.set([])
  $dirtyPreviewUrls.set({})
  $sessions.set([])
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $gateway.set(null)
  await shut(client, server)
  await rm(directory, { force: true, recursive: true })
  vi.unstubAllGlobals()
})

function open() {
  openFileHistory({ path: file, storedId: 'stored-1' })
  render(<FileHistoryDialog />)
}

const restores = () => calls.filter(call => call.method === 'rollback.file_restore')

it('opens on the newest version that differs, and restores it only after the confirmation', async () => {
  open()
  await waitFor(() => expect(row(OLD.hash).getAttribute('aria-pressed')).toBe('true'))
  expect(screen.getAllByTestId('file-history-version').map(element => element.dataset.hash)).toEqual([
    named(NEW.hash),
    named(OLD.hash)
  ])
  expect(row(NEW.hash).dataset.current).toBe('true')
  expect((await screen.findByTestId('file-history-preview')).dataset.previewMode).toBe('diff')
  expect(restores()).toEqual([])

  await restoreSelected()

  await waitFor(() => expect(screen.getByTestId('file-history-notice').dataset.kind).toBe('restored'))
  expect(await readFile(file, 'utf8')).toBe('then\n')
  expect(restores()[0]!.params).toMatchObject({ hash: `0${OLD.hash.slice(1)}`, path: file, session_id: 'runtime-1' })
  expect($restoredFile.get()?.path).toBe(file)
  await waitFor(() => expect(row(OLD.hash).dataset.current).toBe('true'))
  await screen.findByText('Same as the file now.')
  expect(screen.getByTestId<HTMLButtonElement>('file-history-restore').disabled).toBe(true)
})

it('refuses to overwrite a file that changed after the comparison, then compares with the new text', async () => {
  open()
  await screen.findByTestId('file-history-preview')
  await writeFile(file, 'typed elsewhere\n')
  await restoreSelected()

  await waitFor(() => expect(screen.getByTestId('file-history-notice').dataset.kind).toBe('conflict'))
  expect(await readFile(file, 'utf8')).toBe('typed elsewhere\n')

  await restoreSelected()
  await waitFor(async () => expect(await readFile(file, 'utf8')).toBe('then\n'))
})

it('blocks a restore while the preview of the file holds unsaved edits', async () => {
  $previewTabs.set([
    { id: 'file:t', target: { kind: 'file', label: 'note.txt', path: file, source: file, url: 'file://note' } }
  ])
  $dirtyPreviewUrls.set({ 'file://note': true })
  open()

  expect(await screen.findByTestId('file-history-unsaved')).toBeTruthy()
  await screen.findByTestId('file-history-preview')
  expect(screen.getByTestId<HTMLButtonElement>('file-history-restore').disabled).toBe(true)
})

it('says which state it is in: checkpoints off, an older gateway, a chat that is not open', async () => {
  mode = 'off'
  open()
  fireEvent.click(await screen.findByTestId('file-history-open-settings'))
  expect($routeRequest.get()?.path).toContain('checkpoints.enabled')
  expect($fileHistoryTarget.get()).toBeNull()
  cleanup()

  mode = 'missing'
  open()
  await waitFor(() => expect(state()).toBe('unsupported'))
  cleanup()

  const before = calls.length
  openFileHistory({ path: file, storedId: 'stored-closed' })
  render(<FileHistoryDialog />)
  await waitFor(() => expect(state()).toBe('no-session'))
  expect(calls).toHaveLength(before)
})

it("never asks the window's gateway about a chat that runs on another machine", async () => {
  $sessions.set([{ connection_id: 'gateway-b', id: 'stored-1', profile: 'default' } as SessionInfo])
  open()

  await waitFor(() => expect(state()).toMatch(/error|no-session/))
  expect(calls).toEqual([])
})
