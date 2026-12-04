import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import type { PreviewTarget } from '@/store/preview'

import { MediaFilePreview } from './preview-file'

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
    expect(player.getAttribute('src')).toBe(`hermes-media://stream/${encodeURIComponent(path)}`)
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

    await waitFor(() => expect(container.querySelector('audio')?.getAttribute('src')).toBe('hermes-media://ticket/abc'))
    expect(getGatewayFileStreamUrl).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/workspace/out/take.wav', profile: 'coder', sessionId: 'sess-docker' })
    )
    setSessionOwnerResolver(null)
  })

  it('mints a fresh stream ticket when one expires after the clip loaded', async () => {
    // Webapp/remote tickets expire: a later seek errors on the old URL. The transcript player
    // re-resolves and resumes; the rail used to drop to the failure screen instead.
    let ticket = 0
    const getGatewayFileStreamUrl = vi.fn(async () => `hermes-media://ticket/t${++ticket}`)
    window.hermesDesktop = { getGatewayFileStreamUrl } as never

    const { container } = render(
      <MediaFilePreview kind="video" reloadKey={0} sessionId="sess-remote" target={mediaTarget('/srv/out/clip.mp4', 'video')} />
    )

    const video = await waitFor(() => {
      const element = container.querySelector('video')

      expect(element?.getAttribute('src')).toBe('hermes-media://ticket/t1')

      return element!
    })

    fireEvent.loadedMetadata(video)
    fireEvent.error(video)

    await waitFor(() => expect(container.querySelector('video')?.getAttribute('src')).toBe('hermes-media://ticket/t2'))
    expect(screen.queryByText(/couldn't load/i)).toBeNull()
  })
})
