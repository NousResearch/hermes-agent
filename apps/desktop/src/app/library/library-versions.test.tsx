// The Library's file actions over a real WebSocket: the real gateway client and router, a real `ws` server
// speaking the `rollback.file_*` contract, and real files on disk.
import { createHash } from 'node:crypto'
import { mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/api/client'
import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { FileHistoryDialog } from '@/components/file-history-dialog'
import { $fileHistoryTarget } from '@/store/file-history'
import { $gateway, setPrimaryGateway } from '@/store/gateway'
import { $activeSessionId, $connection, $selectedStoredSessionId } from '@/store/session'

import {
  type FixtureFrame,
  type FixtureServer,
  type FixtureSocket,
  listen,
  publicUrl,
  readyFrame,
  reply,
  shut
} from '../../test/ws-gateway-fixture'

import { ItemFileActions, useItemRestores } from './library-versions'

const OLD = { hash: 'a'.repeat(40), reason: 'before write_file', timestamp: 1_790_000_000 }
const THEN = '\uFEFFthen\r\nlast'
const digest = (text: string) => createHash('sha256').update(text).digest('hex')

let client: HermesGateway
let server: FixtureServer
let directory: string
let file: string
let calls: FixtureFrame[]

async function answer(socket: FixtureSocket, frame: FixtureFrame) {
  if (!frame.method.startsWith('rollback.file_')) {
    reply(socket, frame)

    return
  }

  calls.push(frame)

  if (frame.method === 'rollback.file_restore') {
    await writeFile(file, THEN)
    reply(socket, frame, { ok: true })

    return
  }

  reply(socket, frame, {
    current_hash: digest(await readFile(file, 'utf8')),
    enabled: true,
    preview: frame.params.hash && { diff: '', text: THEN },
    versions: [OLD]
  })
}

const chat = (over: Partial<IndexedChat> = {}) =>
  ({ connectionId: 'local', profile: 'default', sessionId: 'closed-chat', title: 'Notes', ...over }) as IndexedChat

const item = (over: Partial<ArtifactRecord> = {}) =>
  ({
    href: '',
    id: 'i',
    kind: 'file',
    label: 'note.md',
    profile: 'default',
    sessionId: 'closed-chat',
    value: file,
    ...over
  }) as ArtifactRecord

function Row({ owner, record }: { owner: IndexedChat; record: ArtifactRecord }) {
  return (
    <>
      <output>{useItemRestores(record, owner)}</output>
      <ItemFileActions chat={owner} item={record} />
      <FileHistoryDialog />
    </>
  )
}

beforeEach(async () => {
  calls = []
  directory = await mkdtemp(path.join(tmpdir(), 'hermes-library-versions-'))
  file = path.join(directory, 'note.md')
  await writeFile(file, 'now')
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
  setPrimaryGateway(client)
  $gateway.set(client)
  // Another chat is on screen throughout.
  $selectedStoredSessionId.set('on-screen')
  $activeSessionId.set('runtime-on-screen')
})

afterEach(async () => {
  cleanup()
  $fileHistoryTarget.set(null)
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $connection.set(null)
  $gateway.set(null)
  setPrimaryGateway(null)
  await shut(client, server)
  await rm(directory, { force: true, recursive: true })
  vi.unstubAllGlobals()
})

it("shows a closed chat's versions, saves one beside the untouched file, and restores only after the confirmation", async () => {
  // The save dialog's pick and main's write, as `electron/save-text-file.ts` does them.
  vi.stubGlobal('hermesDesktop', {
    saveTextFileAs: async ({ content, defaultPath }: { content: string; defaultPath: string }) => {
      await writeFile(path.join(directory, defaultPath), content, 'utf8')

      return { saved: true }
    }
  })
  render(<Row owner={chat()} record={item()} />)
  fireEvent.click(screen.getByRole('button', { name: 'Version history' }))
  // The Library names its chat by the stored id, not by a live id this machine happens to hold.
  expect($fileHistoryTarget.get()).toMatchObject({ kind: 'stored', storedId: 'closed-chat' })
  const dialog = await screen.findByTestId('file-history-dialog')
  fireEvent.click(await within(dialog).findByTestId('file-history-save-copy'))

  await waitFor(() => expect(screen.getByTestId('file-history-notice').dataset.kind).toBe('saved'))
  const copy = (await readdir(directory)).find(name => name !== 'note.md')!
  expect(copy).toMatch(/^note 2026-\d\d-\d\d \d\d-\d\d\.md$/)
  expect(await readFile(path.join(directory, copy), 'utf8')).toBe(THEN)
  expect(await readFile(file, 'utf8')).toBe('now')
  expect(calls.every(call => call.method === 'rollback.file_history' && call.params.session_id === 'closed-chat')).toBe(
    true
  )

  fireEvent.click(screen.getByTestId('file-history-restore'))
  const confirm = (await screen.findByText('Restore note.md?')).closest<HTMLElement>('[role="dialog"]')!
  expect(await readFile(file, 'utf8')).toBe('now')
  fireEvent.click(within(confirm).getByRole('button', { name: 'Restore this version' }))
  await waitFor(() => expect(window.document.querySelector('output')!.textContent).toBe('1'))
  expect(await readFile(file, 'utf8')).toBe(THEN)
})

it("never asks the window's gateway about a file on another machine, and offers a link nothing", async () => {
  render(<Row owner={chat({ connectionId: 'studio' })} record={item()} />)
  fireEvent.click(screen.getByRole('button', { name: 'Version history' }))
  expect($fileHistoryTarget.get()?.owner).toEqual({ connectionId: 'studio', profile: 'default' })
  await waitFor(() =>
    expect(window.document.querySelector<HTMLElement>('[data-file-history-state]')?.dataset.fileHistoryState).toMatch(
      /error|no-session/
    )
  )
  expect(calls).toEqual([])
  cleanup()
  $fileHistoryTarget.set(null)

  render(<Row owner={chat()} record={item({ kind: 'link', value: 'https://example.com/note.md' })} />)
  expect(screen.queryByRole('button')).toBeNull()
})

it('saves a file of a chat on this computer from here while the window is on another machine', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ canceled: true, saved: false })
  vi.stubGlobal('hermesDesktop', { saveGatewayFile })
  $connection.set({ connectionId: 'studio', mode: 'remote', profile: 'default' } as NonNullable<
    ReturnType<typeof $connection.get>
  >)
  render(<Row owner={chat()} record={item()} />)
  fireEvent.click(screen.getByRole('button', { name: 'Save a copy' }))
  await waitFor(() => expect(saveGatewayFile).toHaveBeenCalledTimes(1))
  expect(saveGatewayFile.mock.calls[0]![0]).toMatchObject({ connectionId: 'local', path: file, profile: 'default' })
  fireEvent.click(screen.getByRole('button', { name: 'Version history' }))
  expect($fileHistoryTarget.get()?.owner).toEqual({ connectionId: 'local', profile: 'default' })
})
