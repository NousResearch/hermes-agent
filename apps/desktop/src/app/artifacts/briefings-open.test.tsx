import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'

import type { ArtifactRecord } from './artifact-utils'
import { briefingLastOpened } from './briefings'
import { BriefingsStrip, openBriefingEdition } from './briefings-strip'

const desktopFsGatewayApi = vi.hoisted(() => vi.fn())

vi.mock('@/lib/desktop-fs', async () => ({
  ...(await vi.importActual('@/lib/desktop-fs')),
  desktopFsGatewayApi
}))

type Owned = ArtifactRecord & { connectionId?: string }

const edition = (n: number, connectionId: string, supersedes?: string): Owned => ({
  id: `brief-${n}`,
  kind: 'file',
  value: `/r/brief-${n}.md`,
  href: `file:///r/brief-${n}.md`,
  label: `brief-${n}.md`,
  sessionId: `run-${n}`,
  profile: 'work',
  sessionTitle: `Run ${n}`,
  timestamp: 1_781_000_000_000 + n * 86_400_000,
  connectionId,
  report: { series: 'Morning brief', ...(supersedes ? { supersedes } : {}) }
})

const remoteSeries = [edition(1, 'gpu-box'), edition(2, 'gpu-box', '/r/brief-1.md')]

function setWindow(mode: 'local' | 'remote') {
  $connection.set({
    baseUrl: 'http://localhost',
    connectionId: mode === 'remote' ? 'front-box' : 'local',
    isFullscreen: false,
    logs: [],
    mode,
    nativeOverlayWidth: 0,
    profile: 'front',
    token: '',
    windowButtonPosition: null,
    wsUrl: ''
  } as never)
}

afterEach(() => {
  cleanup()
  $connection.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
})

describe('briefing editions open through the machine that owns them', () => {
  it('asks the owning gateway whether an edition exists and falls back to an earlier one it confirms', async () => {
    setWindow('local')
    const readFileText = vi.fn().mockResolvedValue({ content: 'local copy' })
    vi.stubGlobal('hermesDesktop', { readFileText })
    // The owner cannot confirm the current edition; the earlier one is still there.
    desktopFsGatewayApi.mockImplementation(async (_endpoint: string, path: string) => {
      if (path === '/r/brief-2.md') {
        throw new Error('not found')
      }

      return { path, size: 1 }
    })
    const onOpen = vi.fn().mockResolvedValue(true)

    render(<BriefingsStrip artifacts={remoteSeries} onOpen={onOpen} />)
    fireEvent.click(screen.getByRole('button', { name: /brief-2\.md/ }))

    await screen.findByText('This edition is no longer available.')
    expect(desktopFsGatewayApi).toHaveBeenCalledWith('stat', '/r/brief-2.md', {
      owner: { connectionId: 'gpu-box', profile: 'work' },
      sessionId: 'run-2'
    })
    // This computer's disk is never asked about a file that lives on another machine.
    expect(readFileText).not.toHaveBeenCalled()
    expect(onOpen).not.toHaveBeenCalled()

    fireEvent.click(screen.getByText('Open previous edition'))
    await waitFor(() => expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ value: '/r/brief-1.md' })))
  })

  it('marks an edition opened only after the open succeeded', async () => {
    setWindow('local')
    desktopFsGatewayApi.mockResolvedValue({ size: 1 })
    const onOpen = vi.fn().mockResolvedValueOnce(false).mockResolvedValueOnce(true)

    render(<BriefingsStrip artifacts={remoteSeries} onOpen={onOpen} />)
    const current = screen.getByRole('button', { name: /brief-2\.md/ })

    fireEvent.click(current)
    await waitFor(() => expect(onOpen).toHaveBeenCalledTimes(1))
    await Promise.resolve()
    expect(briefingLastOpened('work', 'Morning brief', 'gpu-box')).toBeNull()

    fireEvent.click(current)
    await waitFor(() => expect(briefingLastOpened('work', 'Morning brief', 'gpu-box')?.id).toBe('brief-2'))
  })

  it('opens a remote-owned file through its owner and a local-owned one on this computer, whatever is in front', async () => {
    const saveGatewayFile = vi.fn().mockResolvedValue({ canceled: true, saved: false })
    const openExternal = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('hermesDesktop', { openExternal, readFileText: vi.fn(), saveGatewayFile })

    setWindow('local')
    // A cancelled save is not an open.
    await expect(openBriefingEdition(remoteSeries[1]!, 'failed')).resolves.toBe(false)
    expect(saveGatewayFile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'gpu-box', path: '/r/brief-2.md', profile: 'work', sessionId: 'run-2' })
    )
    expect(openExternal).not.toHaveBeenCalled()

    setWindow('remote')
    saveGatewayFile.mockClear()
    await expect(openBriefingEdition(edition(3, 'local'), 'failed')).resolves.toBe(true)
    expect(openExternal).toHaveBeenCalledWith('file:///r/brief-3.md')
    expect(saveGatewayFile).not.toHaveBeenCalled()
  })
})
