import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { $connection } from '@/store/session'

const workspaceCwd = vi.hoisted(() => vi.fn(() => ''))

vi.mock('@/store/session-cwd', () => ({ sessionWorkspaceCwd: workspaceCwd }))

const { libraryItemBytes } = await import('./library-bytes')

const chat = (connectionId: string, profile = 'default', sessionId = 'chat-1') =>
  ({ connectionId, profile, sessionId }) as IndexedChat

const item = (value: string, sessionId = 'chat-1'): ArtifactRecord =>
  ({
    href: value,
    id: 'a1',
    kind: 'file',
    label: 'report.md',
    profile: 'default',
    sessionId,
    sessionTitle: 'Chat',
    timestamp: 0,
    value
  }) as ArtifactRecord

describe('Library item bytes', () => {
  beforeEach(() => {
    workspaceCwd.mockReset().mockReturnValue('')
  })

  afterEach(() => {
    $connection.set(null)
    vi.unstubAllGlobals()
  })

  it("reads a local chat's file on this disk even when the window is connected to a remote gateway", async () => {
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,QQ==')

    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })
    $connection.set({ baseUrl: 'https://gateway.example', profile: 'remote-work', mode: 'remote' } as never)

    await expect(libraryItemBytes({ chat: chat('local'), item: item('/Users/me/chart.png') })).resolves.toEqual({
      bytes: Uint8Array.of(65),
      mime: 'image/png'
    })
    expect(readFileDataUrl).toHaveBeenCalledWith('/Users/me/chart.png', undefined)
  })

  it.each([
    ['./out/report.md', '/Users/me/project', '/Users/me/project/out/report.md'],
    ['../out/report.md', '/Users/me/project/sub', '/Users/me/project/out/report.md']
  ])('resolves %s against the chat folder before reading it', async (value, cwd, expected) => {
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,QQ==')

    workspaceCwd.mockReturnValue(cwd)
    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })
    $connection.set({ mode: 'local' } as never)

    await libraryItemBytes({ chat: chat('local'), item: item(value) })
    expect(workspaceCwd).toHaveBeenCalledWith('chat-1')
    expect(readFileDataUrl).toHaveBeenCalledWith(expected, undefined)
  })
})
