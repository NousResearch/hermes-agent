// Loads the session-owner resolver the file routes consult.
import '@/store/session-states'

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { resetRemoteFsRenameSupport } from '@/lib/remote-fs-rename'
import { cancelInlineRename } from '@/store/file-actions'
import { $projectTree } from '@/store/project-tree'
import {
  $connection,
  $selectedStoredSessionId,
  $workspaceCwdOwner,
  _resetSessionOwnerHintsForTests,
  setCurrentCwd,
  setSessionOwnerHint
} from '@/store/session'

import { resetProjectTreeState } from './files/use-project-tree'

import { RightSidebarPane } from './index'

// The window runs on this computer; the chats it shows may belong to agents on
// other machines (gateways registered under Machines). Each gateway serves its
// own files, and a path that exists there does not exist here.

interface Gateway {
  files: string[]
  /** Holds a listing open until the test releases it. */
  hold?: Promise<void>
}

const PROJECT = '/srv/project'

let gateways: Record<string, Gateway> = {}
/** What each gateway was asked for, as `<connection>/<profile> <endpoint>`. */
let served: string[] = []

const localDisk = {
  readDir: vi.fn(
    async (
      path: string
    ): Promise<{ entries: { isDirectory: boolean; name: string; path: string }[]; error?: string }> => ({
      entries: [],
      error: `ENOENT: ${path} is not on this computer`
    })
  ),
  renamePath: vi.fn(),
  revealPath: vi.fn(),
  trashPath: vi.fn()
}

const GATEWAY_ROUTES: Record<string, (gateway: Gateway, url: URL, request: HermesApiRequest) => unknown> = {
  '/api/fs/git-root': () => ({ root: null }),
  '/api/fs/list': (gateway, url) => {
    const dir = url.searchParams.get('path')

    return { entries: gateway.files.map(name => ({ isDirectory: false, name, path: `${dir}/${name}` })) }
  },
  '/api/fs/read-text': () => ({ byteSize: 5, text: 'hello' }),
  '/api/fs/rename': (_gateway, _url, request) => ({
    ok: true,
    path: `${PROJECT}/${(request.body as { name: string }).name}`
  }),
  '/api/status': () => ({ fs_rename: true })
}

async function gatewayApi(request: HermesApiRequest) {
  const url = new URL(request.path, 'http://gateway')
  const gateway = request.connectionId ? gateways[request.connectionId] : undefined
  const route = GATEWAY_ROUTES[url.pathname]

  if (!gateway || !route) {
    throw new Error(`404: ${request.connectionId ?? 'no gateway'} ${url.pathname}`)
  }

  served.push(`${request.connectionId}/${request.profile} ${url.pathname}`)

  if (url.pathname === '/api/fs/list') {
    await gateway.hold
  }

  return route(gateway, url, request)
}

function focusChat(sessionId: string) {
  $selectedStoredSessionId.set(sessionId)
  $workspaceCwdOwner.set(sessionId)
}

function renderPane() {
  return render(<RightSidebarPane onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)
}

const settle = () => act(async () => new Promise(resolve => setTimeout(resolve, 20)))

beforeEach(() => {
  gateways = {}
  served = []
  Object.values(localDisk).forEach(mock => mock.mockClear())
  window.hermesDesktop = {
    ...localDisk,
    api: vi.fn(gatewayApi),
    git: { repoStatus: vi.fn(async () => null) }
  } as never
  // jsdom has no layout: give the tree a viewport so its rows mount.
  vi.stubGlobal('ResizeObserver', undefined)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
    bottom: 600,
    height: 600,
    left: 0,
    right: 240,
    toJSON: () => ({}),
    top: 0,
    width: 240,
    x: 0,
    y: 0
  })
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  setCurrentCwd(PROJECT)
  resetProjectTreeState()
  resetRemoteFsRenameSupport()
  _resetSessionOwnerHintsForTests()
})

afterEach(() => {
  cleanup()
  cancelInlineRename()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  $selectedStoredSessionId.set(null)
  $workspaceCwdOwner.set(null)
  $projectTree.set([])
  setCurrentCwd('')
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

describe('Files pane for a chat owned by another machine', () => {
  it("lists the owner's folder on the owner's gateway and profile, never this computer's disk", async () => {
    gateways['gw-studio'] = { files: ['from-studio.md'] }
    setSessionOwnerHint('chat-studio', { connectionId: 'gw-studio', profile: 'designer' })
    focusChat('chat-studio')

    renderPane()

    expect(await screen.findByText('from-studio.md')).toBeTruthy()
    expect(served).toContain('gw-studio/designer /api/fs/list')
    expect(localDisk.readDir).not.toHaveBeenCalled()
    expect(screen.queryByText(/unable to read|unreadable/i)).toBeNull()
  })

  it('waits for an unresolved owner, then loads it when its hint lands without a retry', async () => {
    gateways['gw-studio'] = { files: ['from-studio.md'] }
    focusChat('chat-studio')

    renderPane()
    await settle()

    expect(localDisk.readDir).not.toHaveBeenCalled()
    expect(served).toEqual([])

    act(() => setSessionOwnerHint('chat-studio', { connectionId: 'gw-studio', profile: 'default' }))

    expect(await screen.findByText('from-studio.md')).toBeTruthy()
    expect(localDisk.readDir).not.toHaveBeenCalled()
  })

  it("never shows the previous owner's listing after focus moves to another owner mid-load", async () => {
    let releaseLaptop!: () => void
    gateways['gw-laptop'] = { files: ['from-laptop.md'], hold: new Promise(resolve => (releaseLaptop = resolve)) }
    gateways['gw-studio'] = { files: ['from-studio.md'] }
    setSessionOwnerHint('chat-laptop', { connectionId: 'gw-laptop', profile: 'default' })
    setSessionOwnerHint('chat-studio', { connectionId: 'gw-studio', profile: 'default' })
    focusChat('chat-laptop')

    renderPane()
    await waitFor(() => expect(served).toContain('gw-laptop/default /api/fs/list'))

    act(() => focusChat('chat-studio'))
    expect(await screen.findByText('from-studio.md')).toBeTruthy()

    await act(async () => releaseLaptop())
    await settle()

    expect(screen.queryByText('from-laptop.md')).toBeNull()
    expect(screen.getByText('from-studio.md')).toBeTruthy()
  })

  it("previews a file by reading it from the owner's gateway", async () => {
    gateways['gw-studio'] = { files: ['notes.md'] }
    setSessionOwnerHint('chat-studio', { connectionId: 'gw-studio', profile: 'default' })
    focusChat('chat-studio')

    renderPane()
    fireEvent.doubleClick(await screen.findByText('notes.md'))

    await waitFor(() => expect(served).toContain('gw-studio/default /api/fs/read-text'))
  })

  it("offers no Delete or Reveal for the owner's files, and renames them on the owner's gateway", async () => {
    gateways['gw-studio'] = { files: ['notes.md'] }
    setSessionOwnerHint('chat-studio', { connectionId: 'gw-studio', profile: 'default' })
    focusChat('chat-studio')

    renderPane()
    const row = await screen.findByText('notes.md')
    await waitFor(() => expect(served).toContain('gw-studio/default /api/status'))

    fireEvent.contextMenu(row)
    const rename = await screen.findByText('Rename…')
    expect(screen.getByText('Copy path')).toBeTruthy()
    expect(screen.queryByText('Delete')).toBeNull()
    expect(screen.queryByText(/Reveal in|Open containing folder/)).toBeNull()
    fireEvent.click(rename)

    const input = await screen.findByRole('textbox', { name: 'New name' })
    fireEvent.change(input, { target: { value: 'renamed.md' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    await waitFor(() => expect(served).toContain('gw-studio/default /api/fs/rename'))
    expect(localDisk.renamePath).not.toHaveBeenCalled()
    expect(localDisk.trashPath).not.toHaveBeenCalled()
  })

  it("lists this computer's folder for a chat only the project tree knows from this window's backend", async () => {
    localDisk.readDir.mockImplementation(async (path: string) => ({
      entries: [{ isDirectory: false, name: 'local.md', path: `${path}/local.md` }]
    }))
    $projectTree.set([{ previewSessions: [{ cwd: PROJECT, id: 'chat-here' }], repos: [] }] as never)
    focusChat('chat-here')

    renderPane()

    expect(await screen.findByText('local.md')).toBeTruthy()
    expect(served).toEqual([])
  })
})
