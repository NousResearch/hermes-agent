import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import type { PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'

import { MediaFilePreview } from './preview-file'
import { PreviewPane } from './preview-pane'

/**
 * Regression for #audio-preview: a `.wav` selected in the file browser showed
 * the "This looks like a binary file" refusal screen instead of playing.
 *
 * The rail already owns everything playback needs (`lib/media.ts` classifies
 * the path, `resolveMediaPlaybackSrc` yields a Range-capable
 * `hermes-media://stream/…` source), so these tests assert the two things the
 * bug broke: the refusal gate must not swallow audio, and the pane must mount a
 * real player for it.
 */

function mediaTarget(path: string, previewKind: 'audio' | 'video' = 'audio'): PreviewTarget {
  return {
    binary: true,
    byteSize: 1_048_576,
    kind: 'file',
    label: path.split('/').pop() || path,
    path,
    previewKind,
    source: path,
    url: `file://${path}`
  }
}

describe('MediaFilePreview playback', () => {
  afterEach(() => {
    cleanup()
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it.each([
    ['audio', '/home/me/take.wav'],
    ['video', '/home/me/clip.mp4']
  ] as const)('plays an %s file without reading it as text', async (kind, path) => {
    const readFileText = vi.fn(async () => ({ binary: true, byteSize: 1_048_576, text: '' }))
    window.hermesDesktop = { readFileText } as never

    const { container } = render(<MediaFilePreview kind={kind} reloadKey={0} target={mediaTarget(path, kind)} />)

    const player = await waitFor(() => {
      const element = container.querySelector(kind)

      expect(element).not.toBeNull()

      return element!
    })

    // A Range-capable stream, never a capped data URL; and no text sniff (that produced the refusal).
    expect(player.getAttribute('src')).toContain(`hermes-media://stream/${encodeURIComponent(path)}?`)
    expect(screen.queryByText(/binary file/i)).toBeNull()
    expect(readFileText).not.toHaveBeenCalled()
  })

  it("streams through the tab's own session, as the transcript player does", async () => {
    // A Docker agent's /workspace clip lives in its session's sandbox: without the session the
    // stream request names no session and the gateway looks for the file on the host.
    setSessionOwnerResolver(id => (id === 'sess-docker' ? { profile: 'coder' } : null))
    const getGatewayFileStreamUrl = vi.fn(async () => 'hermes-media://ticket/abc')
    window.hermesDesktop = { getGatewayFileStreamUrl } as never

    const { container } = render(
      <MediaFilePreview kind="audio" reloadKey={0} sessionId="sess-docker" target={mediaTarget('/workspace/out/take.wav')} />
    )

    await waitFor(() => expect(container.querySelector('audio')?.getAttribute('src')).toContain('hermes-media://ticket/abc?'))
    expect(getGatewayFileStreamUrl).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/workspace/out/take.wav', profile: 'coder', sessionId: 'sess-docker' })
    )
    setSessionOwnerResolver(null)
  })

  it("ignores where the focused chat put a file of the same path", async () => {
    // The focused chat wrote this path on the user's computer; the tab's own chat did not.
    const path = '/home/me/take.wav'
    const call = { args: { device: 'user', path }, result: {}, toolName: 'write_file', type: 'tool-call' }
    const view = { ...PRIMARY_SESSION_VIEW, $messages: atom([{ parts: [call] }]), $storedId: atom('focused') } as never
    const normalizePreviewTarget = vi.fn(async () => ({ kind: 'file', path, previewKind: 'audio' }))
    window.hermesDesktop = { normalizePreviewTarget } as never
    $connection.set({ connectionId: 'box', mode: 'remote', profile: 'default' } as never)

    const player = (sessionId: string) => (
      <SessionViewProvider value={view}>
        <MediaFilePreview key={sessionId} kind="audio" reloadKey={0} sessionId={sessionId} target={mediaTarget(path)} />
      </SessionViewProvider>
    )

    try {
      const { container, rerender } = render(player('focused'))
      const source = () => container.querySelector('audio')?.getAttribute('src')
      await waitFor(() => expect(source()).toContain('hermes-media://stream/'))

      rerender(player('other-chat'))
      await waitFor(() => expect(source()).toContain('hermes-media://remote/'))
    } finally {
      $connection.set(null)
    }
  })

  it('mints a fresh stream ticket when one expires after the clip loaded', async () => {
    // Webapp/remote tickets expire: a later seek errors on the old URL. The transcript player
    // re-resolves and resumes; the rail used to drop to the failure screen instead. The gateway
    // admits only the exact query a ticket was minted for, so the URL is used untouched.
    let ticket = 0
    const getGatewayFileStreamUrl = vi.fn(async () => `https://host/api/files/stream?path=clip.mp4&ticket=t${++ticket}`)
    window.hermesDesktop = { getGatewayFileStreamUrl } as never

    const { container } = render(
      <MediaFilePreview kind="video" reloadKey={0} sessionId="sess-remote" target={mediaTarget('/srv/out/clip.mp4', 'video')} />
    )

    const video = await waitFor(() => {
      const element = container.querySelector('video')

      expect(element?.getAttribute('src')).toBe('https://host/api/files/stream?path=clip.mp4&ticket=t1')

      return element!
    })

    fireEvent.loadedMetadata(video)
    fireEvent.error(video)

    await waitFor(() =>
      expect(container.querySelector('video')?.getAttribute('src')).toBe(
        'https://host/api/files/stream?path=clip.mp4&ticket=t2'
      )
    )
    expect(screen.queryByText(/couldn't load/i)).toBeNull()
  })

  it('reloads the player when the open file is rewritten on disk', async () => {
    let emitChange: (payload: { id: string; path: string; url: string }) => void = () => {}
    const target = mediaTarget('/home/me/take.wav')
    window.hermesDesktop = {
      onPreviewFileChanged: vi.fn((cb: typeof emitChange) => {
        emitChange = cb

        return () => {}
      }),
      stopPreviewFileWatch: vi.fn(async () => true),
      watchPreviewFile: vi.fn(async () => ({ id: 'watch-1', path: target.path }))
    } as never

    const { container } = render(<PreviewPane target={target} />)
    const source = () => container.querySelector('audio')?.getAttribute('src')
    await waitFor(() => expect(source()).toBeTruthy())
    const first = source()

    // Chromium's media cache is keyed by URL, so a new element on the old URL replays the old bytes.
    act(() => emitChange({ id: 'watch-1', path: target.path!, url: target.url }))

    await waitFor(() => {
      expect(source()).toBeTruthy()
      expect(source()).not.toBe(first)
    })
  })
})
