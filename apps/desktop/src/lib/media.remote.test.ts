// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import { $connection } from '@/store/session'

import {
  downloadGatewayMediaFile,
  filePathFromMediaPath,
  gatewayImageProxyDataUrl,
  mediaExternalUrl,
  mediaGatewayStreamUrl,
  resolveMediaDisplaySrc,
  resolveMediaPlaybackSrc
} from './media'

describe('filePathFromMediaPath', () => {
  it('passes through a plain path', () => {
    expect(filePathFromMediaPath('/home/u/.hermes/images/a.png')).toBe('/home/u/.hermes/images/a.png')
  })

  it('decodes a file:// URL with encoded characters', () => {
    expect(filePathFromMediaPath('file:///tmp/a%20b.png')).toBe('/tmp/a b.png')
  })

  // The URL's own `/C:/...` pathname opens nothing on Windows, and dropping a
  // UNC host named another file.
  it.each([
    ['file:///C:/Users/me/a%20b.png', 'C:\\Users\\me\\a b.png'],
    ['file://nas/share/a%20b.png', '\\\\nas\\share\\a b.png']
  ])('reads %s as the Windows path %s', (url, path) => {
    expect(filePathFromMediaPath(url)).toBe(path)
  })

  it.each(['file:///tmp/..%2f..%2fetc/a.png', 'file:///tmp/100%.png'])('keeps %s undecoded', url => {
    expect(filePathFromMediaPath(url)).toBe(url.slice('file://'.length))
  })
})

describe('mediaExternalUrl', () => {
  afterEach(() => {
    $connection.set(null)
  })

  it('passes through http(s) URLs untouched', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 't' } as never)
    expect(mediaExternalUrl('https://example.com/a.png')).toBe('https://example.com/a.png')
  })

  // Their bytes are in the URL itself, never a gateway path, so none of them gets a tokened link.
  it('passes through data: and blob: URLs untouched', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 'SECRET' } as never)

    for (const url of ['data:image/png;base64,AAAA', 'blob:https://app.example/3f1c']) {
      expect(mediaExternalUrl(url)).toBe(url)
    }
  })

  it('keeps file:// form in local mode', () => {
    $connection.set({ mode: 'local' } as never)
    expect(mediaExternalUrl('/tmp/a.png')).toBe('file:///tmp/a.png')
    expect(mediaExternalUrl('file:///tmp/a.png')).toBe('file:///tmp/a.png')
  })

  it('rewrites gateway-local paths to an authenticated download URL', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 's e/cret' } as never)
    expect(mediaExternalUrl('file:///tmp/a b.png')).toBe(
      'https://gw/api/files/download?path=%2Ftmp%2Fa%20b.png&token=s%20e%2Fcret'
    )
    expect(mediaExternalUrl('/tmp/a b.png')).toBe(
      'https://gw/api/files/download?path=%2Ftmp%2Fa%20b.png&token=s%20e%2Fcret'
    )
  })

  // #85238: the gateway resolves an agent's container path in the profile that owns the
  // session; a download URL that names no profile reads the launch profile's sandbox.
  it('carries the owning profile and session so the gateway resolves that sandbox', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 't' } as never)

    const url = new URL(mediaExternalUrl('/workspace/report.txt', { profile: 'other' }, 'local-1'))

    expect(url.pathname).toBe('/api/files/download')
    expect(url.searchParams.get('path')).toBe('/workspace/report.txt')
    expect(url.searchParams.get('profile')).toBe('other')
    expect(url.searchParams.get('session_id')).toBe('local-1')
  })

  // A scope that names another gateway is not this URL's: that gateway would look the
  // session up in a profile it does not own.
  it('leaves a scope that names another gateway out of the URL', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 't', connectionId: 'primary' } as never)

    const url = new URL(
      mediaExternalUrl('/workspace/report.txt', { connectionId: 'other', profile: 'other' }, 'local-1')
    )

    expect(url.searchParams.get('profile')).toBeNull()
    expect(url.searchParams.get('session_id')).toBeNull()
  })

  it('downloads a Windows gateway file URL by its native path', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 't' } as never)

    expect(new URL(mediaExternalUrl('file:///C:/Users/me/a%20b.png')).searchParams.get('path')).toBe(
      'C:\\Users\\me\\a b.png'
    )
    expect(new URL(mediaExternalUrl('file://nas/share/a.png')).searchParams.get('path')).toBe('\\\\nas\\share\\a.png')
  })

  // #93508 item 5: the browser-hosted Desktop's session token grants host shells. Its gateway files
  // save through the ticketed bridge, so no URL built here may carry that token.
  it('never puts the browser-hosted Desktop session token into a URL', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connection.set({ mode: 'remote', baseUrl: 'http://127.0.0.1:9119', token: 'SECRET' } as never)

    try {
      for (const path of ['/home/me/report.pdf', 'file:///tmp/a.png', 'out/render.png']) {
        expect(mediaExternalUrl(path)).not.toContain('SECRET')
      }
    } finally {
      document.documentElement.removeAttribute('data-hermes-desktop-host')
    }
  })

  it('falls back to file:// when remote connection lacks a token', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw' } as never)
    expect(mediaExternalUrl('/tmp/a.png')).toBe('file:///tmp/a.png')
  })

  // #84361: the raw `file://${path}` concat broke on URL-structural
  // characters — `#`/`?` truncated the path at the fragment/query boundary
  // and a stray `%` made the main process's fileURLToPath throw.
  it('escapes URL-structural characters so the whole path survives the round trip', () => {
    $connection.set({ mode: 'local' } as never)

    const roundTrip = (fileUrl: string): string => {
      const parsed = new URL(fileUrl)

      return decodeURIComponent(parsed.pathname)
    }

    expect(mediaExternalUrl('/tmp/Report #2.pdf')).toBe('file:///tmp/Report %232.pdf')
    expect(mediaExternalUrl('/tmp/a?b.pdf')).toBe('file:///tmp/a%3Fb.pdf')
    expect(mediaExternalUrl('/tmp/100%.pdf')).toBe('file:///tmp/100%25.pdf')

    for (const path of ['/tmp/Report #2.pdf', '/tmp/a?b.pdf', '/tmp/100%.pdf', '/tmp/café.png']) {
      expect(roundTrip(mediaExternalUrl(path))).toBe(path)
    }
  })
})

describe('mediaGatewayStreamUrl', () => {
  afterEach(() => {
    $connection.set(null)
  })

  it('rewrites gateway-local media to the main-process remote stream proxy', () => {
    $connection.set({ mode: 'remote', baseUrl: 'https://gw', token: 's e/cret' } as never)

    for (const path of [
      '/tmp/a b.mp4',
      'file:///tmp/a%20b.mp4',
      'C:/Users/Alice/video.mp4',
      'file:///C:/Users/Alice/video%20clip.mp4',
      'file://nas/share/video%20clip.mp4'
    ]) {
      const url = new URL(mediaGatewayStreamUrl(path))
      expect(url.protocol).toBe('hermes-media:')
      expect(url.hostname).toBe('remote')
      expect.soft(decodeURIComponent(url.pathname.slice(1)), path).toBe(path)
    }
  })

  it('supports OAuth remotes with no renderer-visible token and scopes pool profiles', () => {
    $connection.set({ authMode: 'oauth', mode: 'remote', profile: 'voice reviewer', token: null } as never)
    expect(mediaGatewayStreamUrl('/tmp/a.mp4')).toBe('hermes-media://remote/%2Ftmp%2Fa.mp4?profile=voice%20reviewer')
  })

  it('pins remote streams to their registered connection and profile', () => {
    $connection.set({
      connectionId: 'studio-ssh',
      mode: 'remote',
      profile: 'voice reviewer',
      remoteKind: 'ssh'
    } as never)

    expect(mediaGatewayStreamUrl('/tmp/a.mp4')).toBe(
      'hermes-media://remote/%2Ftmp%2Fa.mp4?connectionId=studio-ssh&profile=voice%20reviewer'
    )
  })
})

describe('resolveMediaDisplaySrc', () => {
  const api = vi.fn(async ({ path }: { path: string }) => {
    if (path.startsWith('/api/fs/read-data-url?')) {
      return { dataUrl: 'data:image/png;base64,ZHVtbXk=' }
    }

    throw new Error(`unexpected path ${path}`)
  })

  beforeEach(() => {
    api.mockClear()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    $connection.set(null)
  })

  it('leaves web, data, and relative markdown image sources unchanged', async () => {
    vi.stubGlobal('window', { hermesDesktop: { api } })
    $connection.set({ mode: 'remote', profile: 'remote-work' } as never)

    await expect(resolveMediaDisplaySrc('https://example.com/a.png')).resolves.toBe('https://example.com/a.png')
    await expect(resolveMediaDisplaySrc('data:image/png;base64,ZHVtbXk=')).resolves.toBe(
      'data:image/png;base64,ZHVtbXk='
    )
    await expect(resolveMediaDisplaySrc('images/a.png')).resolves.toBe('images/a.png')
    await expect(resolveMediaDisplaySrc('./images/a.png')).resolves.toBe('./images/a.png')
    await expect(resolveMediaDisplaySrc('../images/a.png')).resolves.toBe('../images/a.png')
    expect(api).not.toHaveBeenCalled()
  })

  it('reads remote gateway-local file paths through the desktop fs bridge', async () => {
    vi.stubGlobal('window', { hermesDesktop: { api } })
    $connection.set({ mode: 'remote', profile: 'remote-work' } as never)

    await expect(resolveMediaDisplaySrc('/Users/me/project/a b.png')).resolves.toBe('data:image/png;base64,ZHVtbXk=')
    expect(api).toHaveBeenCalledWith({
      path: '/api/fs/read-data-url?path=%2FUsers%2Fme%2Fproject%2Fa%20b.png',
      profile: 'remote-work'
    })
  })

  it.each([
    ['file:///C:/Users/me/a%20b.png', 'C:\\Users\\me\\a b.png'],
    ['/C:/Users/me/a b.png', 'C:/Users/me/a b.png']
  ])('sends %s to the remote fs bridge as %s', async (input, path) => {
    vi.stubGlobal('window', { hermesDesktop: { api } })
    $connection.set({ mode: 'remote', profile: 'remote-work' } as never)

    await expect(resolveMediaDisplaySrc(input)).resolves.toBe('data:image/png;base64,ZHVtbXk=')
    expect(api).toHaveBeenCalledWith({
      path: `/api/fs/read-data-url?path=${encodeURIComponent(path)}`,
      profile: 'remote-work'
    })
  })

  it('reads local desktop file paths from the local desktop shell', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,bG9jYWw=')

    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })
    $connection.set({ mode: 'local' } as never)

    await expect(resolveMediaDisplaySrc('file:///Users/me/project/a%20b.png')).resolves.toBe(
      'data:image/png;base64,bG9jYWw='
    )
    expect(readFileDataUrl).toHaveBeenCalledWith('/Users/me/project/a b.png', 'automatic')
  })

  it('reads Windows file URLs from the local desktop shell by their native path', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,bG9jYWw=')

    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })
    $connection.set({ mode: 'local' } as never)

    await resolveMediaDisplaySrc('file:///C:/Users/me/a%20b.png')
    await expect(resolveMediaDisplaySrc('file://nas/share/a.png')).resolves.toBe('')
    expect(readFileDataUrl.mock.calls).toEqual([['C:\\Users\\me\\a b.png', 'automatic']])
  })

  it('reads an owner-pinned Windows file URL through the gateway by its native path', async () => {
    vi.stubGlobal('window', { hermesDesktop: { api } })
    $connection.set({ mode: 'remote' } as never)

    await resolveMediaDisplaySrc('file:///C:/Users/me/a%20b.png', { connectionId: 'win-gw', profile: 'work' })
    expect(api).toHaveBeenCalledWith({
      connectionId: 'win-gw',
      path: `/api/fs/read-data-url?path=${encodeURIComponent('C:\\Users\\me\\a b.png')}`,
      profile: 'work'
    })
  })
})

describe('resolveMediaPlaybackSrc', () => {
  afterEach(() => {
    setSessionOwnerResolver(null)
    vi.unstubAllGlobals()
    $connection.set(null)
  })

  it('keeps a remote HTTPS video URL unchanged', async () => {
    vi.stubGlobal('window', { hermesDesktop: { api: vi.fn() } })
    $connection.set({ mode: 'remote', baseUrl: 'https://gateway.test', token: 'secret' } as never)

    await expect(resolveMediaPlaybackSrc('https://cdn.example.com/render.mp4')).resolves.toBe(
      'https://cdn.example.com/render.mp4'
    )
  })

  it('routes OAuth gateway-local video through the authenticated main-process proxy', async () => {
    vi.stubGlobal('window', { hermesDesktop: { api: vi.fn() } })
    $connection.set({ authMode: 'oauth', mode: 'remote', profile: 'default', token: null } as never)

    await expect(resolveMediaPlaybackSrc('/root/outputs/render.mp4')).resolves.toBe(
      'hermes-media://remote/%2Froot%2Foutputs%2Frender.mp4?profile=default'
    )
  })

  it('uses the Electron streaming protocol for local desktop video', async () => {
    vi.stubGlobal('window', { hermesDesktop: { api: vi.fn() } })
    $connection.set({ mode: 'local' } as never)

    await expect(resolveMediaPlaybackSrc('C:\\renders\\demo.mp4')).resolves.toBe(
      'hermes-media://stream/C%3A%5Crenders%5Cdemo.mp4'
    )
    await expect(resolveMediaPlaybackSrc('file:///C:/renders/demo.mp4')).resolves.toBe(
      'hermes-media://stream/C%3A%5Crenders%5Cdemo.mp4'
    )
  })

  it("names the chat on a local clip, so main can ask the gateway for its Docker sandbox's file", async () => {
    vi.stubGlobal('window', { hermesDesktop: {} })
    $connection.set({ mode: 'local', profile: 'default' } as never)
    setSessionOwnerResolver(id => (id === 'sess-1' ? 'work' : null))

    await expect(resolveMediaPlaybackSrc('/workspace/clip.mp4', undefined, 'sess-1')).resolves.toBe(
      'hermes-media://stream/%2Fworkspace%2Fclip.mp4?profile=work&sessionId=sess-1'
    )
    await expect(resolveMediaPlaybackSrc('/workspace/clip.mp4', { connectionId: 'local' }, 'sess-1')).resolves.toBe(
      'hermes-media://remote/%2Fworkspace%2Fclip.mp4?connectionId=local&profile=work&sessionId=sess-1'
    )
  })

  it('routes Electron playback by explicit owner or session scope instead of the foreground connection', async () => {
    vi.stubGlobal('window', { hermesDesktop: {} })
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'work' } as never)

    await expect(
      resolveMediaPlaybackSrc('/home/user/clip.mp4', { connectionId: 'vps', profile: 'default' })
    ).resolves.toBe('hermes-media://remote/%2Fhome%2Fuser%2Fclip.mp4?connectionId=vps&profile=default')

    await expect(resolveMediaPlaybackSrc('/home/user/clip.mp4', { connectionId: 'vps' })).resolves.toBe(
      'hermes-media://remote/%2Fhome%2Fuser%2Fclip.mp4?connectionId=vps'
    )

    setSessionOwnerResolver(id => (id === 'sess-vps' ? { connectionId: 'vps', profile: 'research' } : null))
    await expect(resolveMediaPlaybackSrc('/home/user/clip.mp4', undefined, 'sess-vps')).resolves.toBe(
      'hermes-media://remote/%2Fhome%2Fuser%2Fclip.mp4?connectionId=vps&profile=research&sessionId=sess-vps'
    )

    $connection.set({ connectionId: 'vps', mode: 'remote', profile: 'default' } as never)
    await expect(resolveMediaPlaybackSrc('/tmp/local.mp4', { connectionId: 'local', profile: 'work' })).resolves.toBe(
      'hermes-media://remote/%2Ftmp%2Flocal.mp4?connectionId=local&profile=work'
    )
  })

  it("reads an image from a local profile's own remote override, never this disk (#174620)", async () => {
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,bG9jYWw=')
    const api = vi.fn(async (_request: { path: string }) => ({ dataUrl: 'data:image/png;base64,cmVtb3Rl' }))
    const getConnectionConfig = vi.fn(async (profile: string) => ({ mode: profile === 'second' ? 'remote' : 'local' }))
    vi.stubGlobal('window', { hermesDesktop: { api, getConnectionConfig, readFileDataUrl } })
    $connection.set({ mode: 'remote', profile: 'second' } as never)

    await expect(
      resolveMediaDisplaySrc('/opt/data/x.png', { connectionId: 'local', profile: 'second' })
    ).resolves.toBe('data:image/png;base64,cmVtb3Rl')
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(api.mock.calls[0]?.[0]).toMatchObject({ connectionId: 'local', profile: 'second' })

    await expect(
      resolveMediaDisplaySrc('/opt/data/x.png', { connectionId: 'local', profile: 'work' })
    ).resolves.toBe('data:image/png;base64,bG9jYWw=')
    expect(api).toHaveBeenCalledOnce()
  })

  it("asks a tile's own remote override for its clip, not this disk, in a window on this computer (#174620)", async () => {
    const getConnectionConfig = vi.fn(async (profile: string) => ({ mode: profile === 'second' ? 'remote' : 'local' }))
    vi.stubGlobal('window', { hermesDesktop: { getConnectionConfig } })
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
    setSessionOwnerResolver(id => (id === 'sess-tile' ? 'second' : 'work'))

    await expect(resolveMediaPlaybackSrc('/srv/clip.mp4', undefined, 'sess-tile')).resolves.toBe(
      'hermes-media://remote/%2Fsrv%2Fclip.mp4?connectionId=local&profile=second&sessionId=sess-tile'
    )
    await expect(resolveMediaPlaybackSrc('/srv/clip.mp4', undefined, 'sess-here')).resolves.toBe(
      'hermes-media://stream/%2Fsrv%2Fclip.mp4?profile=work&sessionId=sess-here'
    )
  })

  it('names the owning session on Electron playback of a session-relative clip (#167008)', async () => {
    vi.stubGlobal('window', { hermesDesktop: {} })
    $connection.set({ connectionId: 'vps', mode: 'remote', profile: 'default' } as never)
    setSessionOwnerResolver(id => (id === 'sess-phone' ? { connectionId: 'vps', profile: 'work' } : null))

    await expect(resolveMediaPlaybackSrc('attachments/voice.m4a', undefined, 'sess-phone')).resolves.toBe(
      'hermes-media://remote/attachments%2Fvoice.m4a?connectionId=vps&profile=work&sessionId=sess-phone'
    )
  })

  it('lets main resolve a local owner, which may follow a profile SSH or URL override, on an untagged remote primary', async () => {
    vi.stubGlobal('window', { hermesDesktop: {} })
    $connection.set({ authMode: 'oauth', mode: 'remote', profile: 'default' } as never)
    setSessionOwnerResolver(id => (id === 'sess-local' ? { connectionId: 'local', profile: 'laptop' } : null))

    const ownerResolved = 'hermes-media://remote/%2Ftmp%2Fclip.mp4?connectionId=local&profile=laptop&sessionId=sess-local'

    await expect(
      resolveMediaPlaybackSrc('/tmp/clip.mp4', { connectionId: 'local', profile: 'laptop' }, 'sess-local')
    ).resolves.toBe(ownerResolved)

    await expect(resolveMediaPlaybackSrc('/tmp/clip.mp4', undefined, 'sess-local')).resolves.toBe(ownerResolved)

    setSessionOwnerResolver(id => (id === 'sess-local' ? 'laptop' : null))
    await expect(
      resolveMediaPlaybackSrc('/tmp/clip.mp4', { connectionId: 'local', profile: 'laptop' }, 'sess-local')
    ).resolves.toBe(ownerResolved)
  })

})

describe('gatewayImageProxyDataUrl (#74564)', () => {
  const api = vi.fn(async ({ path }: { path: string }) => {
    if (path.startsWith('/api/media/proxy?')) {
      return { dataUrl: 'data:image/png;base64,cGRveGllZA==' }
    }

    throw new Error(`unexpected path ${path}`)
  })

  beforeEach(() => {
    api.mockClear()
    vi.stubGlobal('window', { hermesDesktop: { api } })
    $connection.set({ mode: 'remote' } as never)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    $connection.set(null)
  })

  it('fetches a client-unreachable CDN image through the gateway proxy', async () => {
    const url = 'https://v3.fal.media/media/abc123?x=1'

    await expect(gatewayImageProxyDataUrl(url)).resolves.toBe('data:image/png;base64,cGRveGllZA==')
    expect(api).toHaveBeenCalledWith({ path: `/api/media/proxy?url=${encodeURIComponent(url)}` })
  })

  it('pins the request to the owner connection and profile when given', async () => {
    await gatewayImageProxyDataUrl('https://fal.run/img.png', {
      connectionId: 'studio-ssh',
      profile: 'voice reviewer'
    })

    expect(api).toHaveBeenCalledWith({
      connectionId: 'studio-ssh',
      path: '/api/media/proxy?url=https%3A%2F%2Ffal.run%2Fimg.png',
      profile: 'voice reviewer'
    })
  })

  it('returns an empty string for non-http sources and proxy failures', async () => {
    await expect(gatewayImageProxyDataUrl('data:image/png;base64,aGk=')).resolves.toBe('')
    await expect(gatewayImageProxyDataUrl('/local/file.png')).resolves.toBe('')
    expect(api).not.toHaveBeenCalled()

    api.mockRejectedValueOnce(new Error('403 Image host not allowed'))
    await expect(gatewayImageProxyDataUrl('https://fal.media/x.png')).resolves.toBe('')
  })
})

describe('downloadGatewayMediaFile', () => {
  const saveGatewayFile = vi.fn(async () => ({ path: '/Users/me/Downloads/report.md', saved: true }))

  beforeEach(() => {
    saveGatewayFile.mockClear()
    vi.stubGlobal('window', { hermesDesktop: { saveGatewayFile } })
    $connection.set({ connectionId: 'work-ssh', mode: 'remote', profile: 'docker-gw' } as never)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    $connection.set(null)
  })

  it('downloads gateway files through the native desktop save bridge', async () => {
    await expect(downloadGatewayMediaFile('file:///Users/me/project/a%20b.md')).resolves.toEqual({
      path: '/Users/me/Downloads/report.md',
      saved: true
    })

    expect(saveGatewayFile).toHaveBeenCalledWith({
      connectionId: 'work-ssh',
      path: 'file:///Users/me/project/a%20b.md',
      profile: 'docker-gw',
      suggestedName: 'a b.md'
    })
  })

  it('rejects when the desktop bridge is unavailable', async () => {
    vi.stubGlobal('window', { hermesDesktop: {} })

    await expect(downloadGatewayMediaFile('/Users/me/project/report.md')).rejects.toThrow(
      'Desktop file download bridge'
    )
  })

  describe('a chat file card (session id, no pinned profile)', () => {
    afterEach(() => setSessionOwnerResolver(null))

    it("sends the session id to the profile and connection that own the chat, not the window's", async () => {
      // The gateway looks session_id up in the profile the request names, so a session id travels with its owner.
      setSessionOwnerResolver(id => (id === 'sess-other' ? { connectionId: 'home-ssh', profile: 'research' } : null))

      await downloadGatewayMediaFile('/srv/out/report.zip', { sessionId: 'sess-other' })

      expect(saveGatewayFile).toHaveBeenCalledWith({
        connectionId: 'home-ssh',
        path: '/srv/out/report.zip',
        profile: 'research',
        sessionId: 'sess-other',
        suggestedName: 'report.zip'
      })
    })

    it("keeps the window's profile when the session owner is unknown", async () => {
      setSessionOwnerResolver(() => null)

      await downloadGatewayMediaFile('/srv/out/report.zip', { sessionId: 'runtime-1' })

      expect(saveGatewayFile).toHaveBeenCalledWith({
        connectionId: 'work-ssh',
        path: '/srv/out/report.zip',
        profile: 'docker-gw',
        sessionId: 'runtime-1',
        suggestedName: 'report.zip'
      })
    })

    it('keeps a caller-pinned profile with its session id', async () => {
      setSessionOwnerResolver(() => 'research')

      await downloadGatewayMediaFile('/srv/out/report.zip', { profile: 'artifacts', sessionId: 'sess-a' })

      expect(saveGatewayFile).toHaveBeenCalledWith({
        connectionId: 'work-ssh',
        path: '/srv/out/report.zip',
        profile: 'artifacts',
        sessionId: 'sess-a',
        suggestedName: 'report.zip'
      })
    })
  })
})
