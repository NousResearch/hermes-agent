import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $parkedTreePanes } from '@/components/pane-shell/tree/parked-panes'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { $currentCwd, $selectedStoredSessionId, $workspaceCwdOwner } from '@/store/session'
import { $sessionStates, $sessionTiles, type SessionTile } from '@/store/session-states'

import type { PreviewDriveGuest } from './preview-drive-channels'
import { createEvidenceRecorder, type EvidenceGuest } from './preview-evidence'
import { createPreviewEvidenceGuest, PreviewEvidencePanel } from './preview-evidence-panel'

const never = () => new Promise<never>(() => {})

function hungWebview(): PreviewDriveGuest {
  const element = window.document.createElement('div') as unknown as PreviewDriveGuest & { getURL: () => string }
  element.executeJavaScript = vi.fn(never)
  element.getWebContentsId = () => 7
  element.getURL = () => 'http://localhost/app'

  return element
}

function installDesktop(git?: unknown) {
  Object.assign(window, {
    hermesDesktop: {
      beginPreviewGuestActivity: vi.fn(async () => 1),
      capturePreview: vi.fn(never),
      endPreviewGuestActivity: vi.fn(async () => {}),
      executePreviewGuestScript: vi.fn(never),
      git
    }
  })
}

const cleanGuest = (): EvidenceGuest => ({
  capture: vi.fn(async () => 'data:image/png;base64,x'),
  inspect: vi.fn(async () => ({
    opaqueFrames: 0,
    sensitive: false,
    url: 'http://localhost/app'
  })),
  url: () => 'http://localhost/app'
})

function gitReader() {
  const pending: Array<() => void> = []

  const revParse = vi.fn(
    (_cwd: string, _ref: string) =>
      new Promise<string>(resolve => {
        pending.push(() => resolve('abc1234'))
      })
  )

  return {
    git: { review: { list: vi.fn(async () => ({ files: [] })), revParse } },
    release: () => pending.splice(0).forEach(resolve => resolve()),
    revParse
  }
}

beforeEach(() => {
  $parkedTreePanes.set(new Set())
  $sessionTiles.set([])
  $sessionStates.set({})
  $currentCwd.set('/repo/primary')
  $selectedStoredSessionId.set('primary')
  $workspaceCwdOwner.set('primary')
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('evidence guest page reads', () => {
  it('bounds a hung probe and capture, so the recorder still reaches its duration limit', async () => {
    vi.useFakeTimers()
    installDesktop()
    const lifetime = new AbortController()
    const guest = createPreviewEvidenceGuest(hungWebview(), lifetime.signal)!
    let clock = 0
    const recorder = createEvidenceRecorder({
      guest,
      limits: { maxDurationMs: 30_000 },
      now: () => clock
    })

    const capture = guest.capture().then(
      () => 'resolved',
      () => 'rejected'
    )

    recorder.start(null)
    const firstTick = recorder.tick()
    await vi.advanceTimersByTimeAsync(8_000)
    await firstTick
    await expect(capture).resolves.toBe('rejected')
    expect(recorder.snapshot().status).toBe('paused')

    clock = 30_000
    await recorder.tick()
    expect(recorder.snapshot()).toMatchObject({
      endReason: 'limit-duration',
      status: 'stopped'
    })

    // Ending the recording ends any read still waiting on the page.
    const late = guest.inspect('1').then(
      () => 'resolved',
      () => 'rejected'
    )

    lifetime.abort()
    await expect(late).resolves.toBe('rejected')
  })
})

describe('PreviewEvidencePanel start', () => {
  it('never starts recording after the tab is hidden during the workspace read', async () => {
    const reader = gitReader()
    installDesktop(reader.git)
    const guest = cleanGuest()
    const rendered = render(<PreviewEvidencePanel guest={() => guest} sessionId="primary" tabId="t1" />)

    fireEvent.click(rendered.container.querySelector('[data-evidence-action="start"]')!)
    await vi.waitFor(() => expect(reader.revParse).toHaveBeenCalled())

    act(() => $parkedTreePanes.set(new Set([`${PREVIEW_TILE_PREFIX}:t1`])))
    await act(async () => reader.release())
    act(() => $parkedTreePanes.set(new Set()))

    expect(rendered.container.querySelector('[data-evidence-status]')).toBeNull()
    expect(rendered.container.querySelector('[data-evidence-action="start"]')).not.toBeNull()
    expect(guest.capture).not.toHaveBeenCalled()
  })

  it("records the tab owner's workspace, never another chat's", async () => {
    const reader = gitReader()
    installDesktop(reader.git)
    $sessionTiles.set([{ runtimeId: 'rt-split', storedSessionId: 'split' } as SessionTile])
    $sessionStates.set({ 'rt-split': { cwd: '/repo/split' } } as never)
    const rendered = render(<PreviewEvidencePanel guest={cleanGuest} sessionId="split" tabId="t2" />)

    fireEvent.click(rendered.container.querySelector('[data-evidence-action="start"]')!)
    await vi.waitFor(() => expect(reader.revParse).toHaveBeenCalled())
    expect(reader.revParse).toHaveBeenCalledWith('/repo/split', 'HEAD')

    // An owner whose folder is unknown gets no revision, not the primary chat's.
    rendered.unmount()
    reader.revParse.mockClear()
    const unknown = render(<PreviewEvidencePanel guest={cleanGuest} sessionId="gone" tabId="t3" />)
    fireEvent.click(unknown.container.querySelector('[data-evidence-action="start"]')!)
    await vi.waitFor(() => expect(unknown.container.querySelector('[data-evidence-status="recording"]')).not.toBeNull())
    expect(reader.revParse).not.toHaveBeenCalled()
  })
})
