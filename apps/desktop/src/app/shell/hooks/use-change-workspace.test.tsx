// Registers the resolver that maps a chat to the machine its files are on.
import '@/store/session-states'

import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RemoteFolderPicker } from '@/app/right-sidebar/files/remote-picker'
import {
  $connection,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint
} from '@/store/session'

import { useChangeWorkspaceItem } from './use-change-workspace'

// Contract: in a window on this computer, re-homing a chat that runs on another
// machine browses THAT machine's folders and moves the chat to the one picked
// there. This computer's own folder dialog never opens.

const LAB_FOLDERS: Record<string, string[]> = {
  '/home/agent/app': ['docs', 'releases'],
  '/home/agent/app/releases': []
}

/** Every listing the window asked for: which gateway answered, and for which folder. */
let listings: string[] = []
const nativeDialog = vi.fn(async () => ['/Users/me/Desktop'])
const moveChat = vi.fn(async (_cwd: string, _sessionId?: string) => {})

function lab(request: { connectionId?: string; path: string }) {
  const [endpoint, query = ''] = request.path.split('?')
  const folder = new URLSearchParams(query).get('path') ?? ''
  listings.push(`${request.connectionId ?? '(window)'}:${folder}`)

  if (request.connectionId !== 'gw-lab' || !endpoint.endsWith('/fs/list') || !(folder in LAB_FOLDERS)) {
    return Promise.reject(new Error(`no such folder: ${folder}`))
  }

  return Promise.resolve({
    entries: LAB_FOLDERS[folder].map(name => ({ isDirectory: true, name, path: `${folder}/${name}` }))
  })
}

function ChangeFolderMenuItem() {
  const item = useChangeWorkspaceItem(moveChat, '/home/agent/app', false, {
    focusedOnOtherGateway: false,
    focusedRuntimeId: null,
    groupChatInFront: false,
    primaryFocused: true
  })

  return <button onClick={item.onSelect}>{item.label}</button>
}

describe('Change working directory for a chat on another machine', () => {
  beforeEach(() => {
    listings = []
    window.hermesDesktop = { api: vi.fn(lab), selectPaths: nativeDialog } as never
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
    setSessionOwnerHint('lab-run', { connectionId: 'gw-lab', profile: 'research' })
    $selectedStoredSessionId.set('lab-run')
  })

  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    $selectedStoredSessionId.set(null)
    _resetSessionOwnerHintsForTests()
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('walks the owner’s folders and moves the chat to the one picked there', async () => {
    render(
      <>
        <RemoteFolderPicker />
        <ChangeFolderMenuItem />
      </>
    )

    fireEvent.click(screen.getByRole('button', { name: /working directory/i }))
    fireEvent.click(await screen.findByText('releases'))
    await vi.waitFor(() => expect(listings).toContain('gw-lab:/home/agent/app/releases'))
    fireEvent.click(screen.getByRole('button', { name: /^select/i }))

    await vi.waitFor(() => expect(moveChat).toHaveBeenCalled())
    expect(moveChat.mock.calls[0][0]).toBe('/home/agent/app/releases')
    expect(listings.every(entry => entry.startsWith('gw-lab:'))).toBe(true)
    expect(nativeDialog).not.toHaveBeenCalled()
  })
})
