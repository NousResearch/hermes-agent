// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setSessionOwnerResolver } from '@/api/client'
import { $connection } from '@/store/session'

import {
  canRenameDesktopFiles,
  captureDesktopFsOperationScope,
  createRemoteDir,
  desktopDefaultCwd,
  desktopFileDiff,
  DesktopFileMissingError,
  desktopFsCacheKey,
  desktopFsRequestRouteKey,
  desktopGitRoot,
  readDesktopDir,
  readDesktopFileDataUrl,
  readDesktopFileDataUrlLocalFirst,
  readDesktopFileText,
  renameDesktopPath,
  selectDesktopPaths,
  setDesktopFsRemotePicker,
  shouldOfferLocalReveal,
  watchCurrentRemoteFsRenameSupport,
  writeDesktopFileText
} from './desktop-fs'
import { isBrowserHostedDesktop } from './platform'
import { markRemoteFsRenameSupport, resetRemoteFsRenameSupport } from './remote-fs-rename'
import { exportReport, preflightReportExport } from './report-export'

const readDir = vi.fn(async () => ({ entries: [{ name: 'local', path: '/local', isDirectory: true }] }))
const readFileText = vi.fn(async (): Promise<unknown> => ({ path: '/local/file.txt', text: 'local', byteSize: 5 }))
const readFileDataUrl = vi.fn(async (): Promise<unknown> => 'data:text/plain;base64,bG9jYWw=')
const gitRoot = vi.fn(async () => '/local')
const selectPaths = vi.fn(async () => ['/local'])
const writeTextFile = vi.fn(async (path: string) => ({ path }))

const api = vi.fn(async ({ path }: { path: string }): Promise<unknown> => {
  if (path.startsWith('/api/fs/list?')) {
    return { entries: [{ name: 'remote', path: '/remote', isDirectory: true }] }
  }

  if (path.startsWith('/api/fs/read-text?')) {
    return { path: '/remote/file.txt', text: 'remote', byteSize: 6 }
  }

  if (path.startsWith('/api/fs/read-data-url?')) {
    return { dataUrl: 'data:text/plain;base64,cmVtb3Rl' }
  }

  if (path.startsWith('/api/fs/git-root?')) {
    return { root: '/remote' }
  }

  if (path === '/api/fs/default-cwd') {
    return { cwd: '/backend/project', branch: 'main' }
  }

  if (path === '/api/files/mkdir') {
    return { ok: true, path: '/home/user/new folder' }
  }

  if (path.startsWith('/api/git/file-diff?')) {
    return { diff: 'remote diff' }
  }

  throw new Error(`unexpected path ${path}`)
})

function stubBridge() {
  vi.stubGlobal('window', {
    hermesDesktop: {
      api,
      gitRoot,
      readDir,
      readFileDataUrl,
      readFileText,
      selectPaths,
      writeTextFile
    }
  })
}

describe('desktop filesystem facade', () => {
  beforeEach(() => {
    stubBridge()
    $connection.set(null)
    setApiRequestConnection(null)
    delete document.documentElement.dataset.hermesDesktopHost
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.clearAllMocks()
    $connection.set(null)
    setApiRequestConnection(null)
    delete document.documentElement.dataset.hermesDesktopHost
    setDesktopFsRemotePicker(null)
    resetRemoteFsRenameSupport()
  })

  it('budgets both export helper calls plus transport time without changing other file deadlines', async () => {
    const scope = { owner: { connectionId: 'gateway-a', profile: 'work' }, sessionId: 'session-1' }
    api.mockResolvedValueOnce({ formats: {} }).mockResolvedValueOnce({ ok: true })
    await preflightReportExport('/report.md', scope)
    await exportReport('/report.md', 'Approved', ['pdf'], scope)
    await createRemoteDir('/work/new')

    expect(api).toHaveBeenCalledTimes(3)
    expect(api.mock.calls[0][0]).not.toHaveProperty('timeoutMs')
    expect(api.mock.calls[1][0]).toMatchObject({
      ...scope.owner,
      body: { content: 'Approved', formats: ['pdf'], path: '/report.md', session_id: 'session-1' },
      method: 'POST',
      path: '/api/fs/export-report',
      timeoutMs: 660_000
    })
    expect(api.mock.calls[2][0]).not.toHaveProperty('timeoutMs')
  })

  it('uses local Electron filesystem methods in local mode', async () => {
    $connection.set({ mode: 'local', profile: 'team-local' } as never)

    await expect(readDesktopDir('/work')).resolves.toEqual({
      entries: [{ name: 'local', path: '/local', isDirectory: true }]
    })
    await expect(readDesktopFileText('/work/file.txt')).resolves.toMatchObject({ text: 'local' })
    await expect(readDesktopFileDataUrl('/work/file.txt')).resolves.toBe('data:text/plain;base64,bG9jYWw=')
    await expect(desktopGitRoot('/work')).resolves.toBe('/local')
    await expect(selectDesktopPaths({ directories: true })).resolves.toEqual(['/local'])

    expect(readDir).toHaveBeenCalledWith('/work')
    expect(readFileText).toHaveBeenCalledWith('/work/file.txt')
    expect(readFileDataUrl).toHaveBeenCalledWith('/work/file.txt')
    expect(gitRoot).toHaveBeenCalledWith('/work')
    expect(selectPaths).toHaveBeenCalledWith({ directories: true, profile: 'team-local' })
    expect(api).not.toHaveBeenCalled()
  })

  it('treats browser-hosted local Desktop as backend filesystem mode', async () => {
    $connection.set({ mode: 'local', profile: 'phone' } as never)
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    const remoteSelect = vi.fn(async () => ['/backend/project'])
    setDesktopFsRemotePicker({ selectPaths: remoteSelect })

    expect(isBrowserHostedDesktop()).toBe(true)
    await expect(readDesktopDir('/backend')).resolves.toMatchObject({ entries: [{ name: 'remote' }] })
    await expect(desktopDefaultCwd()).resolves.toEqual({ cwd: '/backend/project', branch: 'main' })
    await expect(selectDesktopPaths({ defaultPath: '/backend', directories: true })).resolves.toEqual([
      '/backend/project'
    ])

    expect(api).toHaveBeenCalledWith({ path: '/api/fs/list?path=%2Fbackend', profile: 'phone' })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/default-cwd', profile: 'phone' })
    expect(remoteSelect).toHaveBeenCalledWith({ defaultPath: '/backend', directories: true, multiple: false })
    expect(readDir).not.toHaveBeenCalled()
    expect(selectPaths).not.toHaveBeenCalled()
  })

  it('routes filesystem reads through authenticated backend REST in remote mode', async () => {
    $connection.set({ mode: 'remote' } as never)

    await expect(readDesktopDir('/home/user/project')).resolves.toMatchObject({ entries: [{ name: 'remote' }] })
    await expect(readDesktopFileText('/home/user/project/a b.txt')).resolves.toMatchObject({ text: 'remote' })
    await expect(readDesktopFileDataUrl('/home/user/project/a b.txt')).resolves.toBe('data:text/plain;base64,cmVtb3Rl')
    await expect(desktopGitRoot('/home/user/project')).resolves.toBe('/remote')
    await expect(desktopDefaultCwd()).resolves.toEqual({ cwd: '/backend/project', branch: 'main' })

    expect(api).toHaveBeenCalledWith({ path: '/api/fs/list?path=%2Fhome%2Fuser%2Fproject' })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/read-text?path=%2Fhome%2Fuser%2Fproject%2Fa%20b.txt' })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/read-data-url?path=%2Fhome%2Fuser%2Fproject%2Fa%20b.txt' })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/git-root?path=%2Fhome%2Fuser%2Fproject' })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/default-cwd' })
    expect(readDir).not.toHaveBeenCalled()
    expect(readFileText).not.toHaveBeenCalled()
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(gitRoot).not.toHaveBeenCalled()
  })

  it('passes full read opt-in through both local IPC and remote REST (HADESK-884)', async () => {
    $connection.set({ mode: 'local' } as never)
    await readDesktopFileText('/work/big.html', undefined, { full: true })
    expect(readFileText).toHaveBeenCalledWith('/work/big.html', { full: true })

    $connection.set({ mode: 'remote' } as never)
    await readDesktopFileText('/srv/big.html', undefined, { full: true })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/read-text?path=%2Fsrv%2Fbig.html&full=1' })
  })

  it('creates remote folders through the backend mkdir route for the active profile', async () => {
    $connection.set({ mode: 'remote', profile: 'team-remote' } as never)

    await expect(createRemoteDir('/home/user/new folder')).resolves.toBe('/home/user/new folder')

    expect(api).toHaveBeenCalledWith({
      body: { path: '/home/user/new folder' },
      method: 'POST',
      path: '/api/files/mkdir',
      profile: 'team-remote'
    })
  })

  it('does not retry the same unreadable path through the local facade', async () => {
    const error = new Error('not readable')

    $connection.set({ mode: 'local' } as never)
    readFileDataUrl.mockRejectedValueOnce(error)

    await expect(readDesktopFileDataUrlLocalFirst('/missing.png')).rejects.toBe(error)
    expect(readFileDataUrl).toHaveBeenCalledOnce()
    expect(api).not.toHaveBeenCalled()
  })

  it('falls back from local disk to the active gateway in remote mode', async () => {
    $connection.set({ mode: 'remote' } as never)
    readFileDataUrl.mockRejectedValueOnce(new Error('not on host'))

    await expect(readDesktopFileDataUrlLocalFirst('/remote/image.png')).resolves.toBe('data:text/plain;base64,cmVtb3Rl')
    expect(readFileDataUrl).toHaveBeenCalledOnce()
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/read-data-url?path=%2Fremote%2Fimage.png' })
  })

  it('targets the active profile backend so a remote profile never reads local disk', async () => {
    $connection.set({ mode: 'remote', profile: 'remote-docker' } as never)

    await readDesktopDir('/srv/project')
    await desktopDefaultCwd()

    expect(api).toHaveBeenCalledWith({ path: '/api/fs/list?path=%2Fsrv%2Fproject', profile: 'remote-docker' })
    expect(api).toHaveBeenCalledWith({ path: '/api/fs/default-cwd', profile: 'remote-docker' })
  })

  it('pins SSH filesystem reads to the active registry connection', async () => {
    $connection.set({
      connectionId: 'work-ssh',
      mode: 'remote',
      profile: 'default',
      remoteKind: 'ssh'
    } as never)
    setApiRequestConnection('work-ssh')

    await readDesktopFileDataUrl('/srv/project/image.png')

    expect(api).toHaveBeenCalledWith({
      connectionId: 'work-ssh',
      path: '/api/fs/read-data-url?path=%2Fsrv%2Fproject%2Fimage.png',
      profile: 'default'
    })
  })

  it('reads a file owned by another connection through that connection from a local-primary window', async () => {
    // HADESK-780: retrying a turn whose image was staged on connection B must read B's copy,
    // never this machine's disk (a missing path fails; a matching one uploads unrelated bytes).
    $connection.set({ mode: 'local', profile: 'default' } as never)
    setApiRequestConnection('local')
    setSessionOwnerResolver(id => (id === 'remote-chat' ? { connectionId: 'box-b', profile: 'ops' } : null))

    try {
      await expect(
        readDesktopFileDataUrl('/srv/cache/img.png', { owner: { connectionId: 'box-b', profile: 'ops' } })
      ).resolves.toBe('data:text/plain;base64,cmVtb3Rl')
      await expect(readDesktopFileDataUrl('/srv/cache/img.png', { sessionId: 'remote-chat' })).resolves.toBe(
        'data:text/plain;base64,cmVtb3Rl'
      )
      await expect(readDesktopFileText('/srv/cache/notes.md', { sessionId: 'remote-chat' })).resolves.toMatchObject({
        text: 'remote'
      })
      expect(readFileDataUrl).not.toHaveBeenCalled()
      expect(readFileText).not.toHaveBeenCalled()
      expect(api).toHaveBeenCalledWith({
        connectionId: 'box-b',
        path: '/api/fs/read-data-url?path=%2Fsrv%2Fcache%2Fimg.png&session_id=remote-chat',
        profile: 'ops'
      })

      // Editing that chat's file saves back to B, under B's save-lock key, never this disk.
      api.mockResolvedValueOnce({ ok: true, path: '/srv/cache/notes.md' })
      await expect(writeDesktopFileText('/srv/cache/notes.md', 'edited', { sessionId: 'remote-chat' })).resolves.toEqual({
        path: '/srv/cache/notes.md'
      })
      expect(writeTextFile).not.toHaveBeenCalled()
      expect(api).toHaveBeenCalledWith({
        body: { content: 'edited', path: '/srv/cache/notes.md', session_id: 'remote-chat' },
        connectionId: 'box-b',
        method: 'POST',
        path: '/api/fs/write-text',
        profile: 'ops'
      })
      expect(desktopFsRequestRouteKey({ sessionScope: { sessionId: 'remote-chat' } })).toBe('connection:box-b:ops')
      expect(desktopFsRequestRouteKey({ sessionScope: { sessionId: 'local-chat' } })).toBe('local')

      // The owner is this machine: the local disk is still the source.
      api.mockClear()
      await expect(
        readDesktopFileDataUrl('/work/img.png', { owner: { connectionId: 'local', profile: 'default' } })
      ).resolves.toBe('data:text/plain;base64,bG9jYWw=')
      expect(readFileDataUrl).toHaveBeenCalledWith('/work/img.png')
      expect(api).not.toHaveBeenCalled()
    } finally {
      setSessionOwnerResolver(null)
    }
  })

  it('keeps preview Git queries on the file owner when the primary window is remote', async () => {
    $connection.set({ connectionId: 'work', mode: 'remote', profile: 'default' } as never)
    setApiRequestConnection('work')
    const owner = { connectionId: 'local', profile: 'writer' }
    const scope = { owner, sessionId: 'notes' }

    await expect(readDesktopFileText('/work/file.md', scope)).resolves.toMatchObject({ text: 'remote' })
    await expect(desktopGitRoot('/work/file.md', scope)).resolves.toBe('/remote')
    await expect(desktopFileDiff('/remote', '/work/file.md', scope)).resolves.toBe('remote diff')
    expect(api).toHaveBeenCalledTimes(3)
    for (const [request] of api.mock.calls) {
      expect(request).toMatchObject(owner)
    }
    expect(gitRoot).not.toHaveBeenCalled()
    expect(readFileText).not.toHaveBeenCalled()
  })

  it('pins remote filesystem requests to the active registry connection', async () => {
    $connection.set({ connectionId: 'mr-small', mode: 'remote', profile: 'default' } as never)
    setApiRequestConnection('mr-small')

    await readDesktopDir('/home/doug/default-profile-workspace')
    await readDesktopFileText('/home/doug/default-profile-workspace/IDEA.md')
    await readDesktopFileDataUrl('/home/doug/default-profile-workspace/IDEA.md')
    await desktopGitRoot('/home/doug/default-profile-workspace')
    await desktopDefaultCwd()
    await desktopFileDiff('/home/doug/default-profile-workspace', 'IDEA.md')

    expect(api).toHaveBeenCalledTimes(6)

    for (const [request] of api.mock.calls) {
      expect(request).toMatchObject({ connectionId: 'mr-small', profile: 'default' })
    }
  })

  it('separates filesystem cache keys for registered connections sharing a profile', () => {
    $connection.set({
      baseUrl: 'https://gateway.example',
      connectionId: 'mr-small',
      mode: 'remote',
      profile: 'default'
    } as never)
    const mrSmallKey = desktopFsCacheKey()

    $connection.set({
      baseUrl: 'https://gateway.example',
      connectionId: 'other-default',
      mode: 'remote',
      profile: 'default'
    } as never)

    expect(desktopFsCacheKey()).not.toBe(mrSmallKey)
  })

  it('prefers registry connection identity over SSH host identity', () => {
    $connection.set({
      baseUrl: 'http://127.0.0.1:41001',
      connectionId: 'connection-a',
      mode: 'remote',
      remoteHost: 'operator@remote-box',
      remoteKind: 'ssh',
      remoteIdentity: 'operator@remote-box',
      profile: 'default'
    } as never)
    const first = desktopFsCacheKey()

    $connection.set({
      baseUrl: 'http://127.0.0.1:52002',
      connectionId: 'connection-b',
      mode: 'remote',
      remoteHost: 'operator@remote-box',
      remoteKind: 'ssh',
      remoteIdentity: 'operator@remote-box',
      profile: 'default'
    } as never)

    expect(desktopFsCacheKey()).not.toBe(first)
  })

  it('keys SSH filesystem caches by stable host identity instead of the forwarded port', () => {
    $connection.set({
      mode: 'remote',
      remoteKind: 'ssh',
      remoteHost: 'operator@remote-box',
      baseUrl: 'http://127.0.0.1:41001'
    } as never)
    const first = desktopFsCacheKey()

    $connection.set({
      mode: 'remote',
      remoteKind: 'ssh',
      remoteHost: 'operator@remote-box',
      baseUrl: 'http://127.0.0.1:52002'
    } as never)

    expect(desktopFsCacheKey()).toBe(first)
    expect(first).toContain('operator@remote-box')
    expect(first).not.toContain('41001')
  })

  it('separates SSH filesystem caches by ownership and profile', () => {
    $connection.set({
      mode: 'remote',
      remoteKind: 'ssh',
      remoteHost: 'host-a',
      remoteIdentity: 'owner-a',
      profile: 'one'
    } as never)
    const first = desktopFsCacheKey()
    $connection.set({
      mode: 'remote',
      remoteKind: 'ssh',
      remoteHost: 'host-a',
      remoteIdentity: 'owner-b',
      profile: 'one'
    } as never)
    const otherOwner = desktopFsCacheKey()
    $connection.set({
      mode: 'remote',
      remoteKind: 'ssh',
      remoteHost: 'host-a',
      remoteIdentity: 'owner-a',
      profile: 'two'
    } as never)

    expect(otherOwner).not.toBe(first)
    expect(desktopFsCacheKey()).not.toBe(first)
  })

  it('routes file diffs through backend git in remote mode', async () => {
    $connection.set({ mode: 'remote' } as never)

    await expect(desktopFileDiff('/repo', 'src/a b.ts')).resolves.toBe('remote diff')
    expect(api).toHaveBeenCalledWith({ path: '/api/git/file-diff?path=%2Frepo&file=src%2Fa%20b.ts' })
  })

  it('uses the registered in-app directory picker in remote mode', async () => {
    const remoteSelect = vi.fn(async () => ['/remote/project'])
    $connection.set({ mode: 'remote' } as never)
    setDesktopFsRemotePicker({ selectPaths: remoteSelect })

    await expect(selectDesktopPaths({ defaultPath: '/remote', directories: true, multiple: false })).resolves.toEqual([
      '/remote/project'
    ])

    expect(remoteSelect).toHaveBeenCalledWith({ defaultPath: '/remote', directories: true, multiple: false })
    expect(selectPaths).not.toHaveBeenCalled()
  })

  it('uses the local Electron picker for remote file selection', async () => {
    const remoteSelect = vi.fn(async () => ['/remote/project'])
    $connection.set({ mode: 'remote', profile: 'team-remote' } as never)
    setDesktopFsRemotePicker({ selectPaths: remoteSelect })

    await expect(selectDesktopPaths({ directories: false, multiple: false })).resolves.toEqual(['/local'])

    expect(selectPaths).toHaveBeenCalledWith({ directories: false, multiple: false, profile: 'team-remote' })
    expect(remoteSelect).not.toHaveBeenCalled()
  })

  it("browses another machine's folders as that machine, even from a local window (HADESK-814)", async () => {
    const remoteSelect = vi.fn(async () => ['/opt/data/workspace/repo'])
    const scope = { owner: { connectionId: 'box-b', profile: 'work' } }
    $connection.set({ mode: 'local', profile: 'default' } as never)
    setDesktopFsRemotePicker({ selectPaths: remoteSelect })

    await expect(desktopDefaultCwd(scope)).resolves.toEqual({ cwd: '/backend/project', branch: 'main' })
    await expect(selectDesktopPaths({ directories: true }, scope)).resolves.toEqual(['/opt/data/workspace/repo'])
    await readDesktopDir('/opt/data/workspace', scope)
    await createRemoteDir('/opt/data/workspace/new', scope)

    expect(remoteSelect).toHaveBeenCalledWith({ directories: true, multiple: false }, scope)
    expect(api).toHaveBeenCalledWith({ connectionId: 'box-b', path: '/api/fs/default-cwd', profile: 'work' })
    expect(api).toHaveBeenCalledWith({
      connectionId: 'box-b',
      path: '/api/fs/list?path=%2Fopt%2Fdata%2Fworkspace',
      profile: 'work'
    })
    expect(api).toHaveBeenCalledWith({
      body: { path: '/opt/data/workspace/new' },
      connectionId: 'box-b',
      method: 'POST',
      path: '/api/files/mkdir',
      profile: 'work'
    })
    expect(selectPaths).not.toHaveBeenCalled()
    expect(readDir).not.toHaveBeenCalled()
  })

  it('limits the remote picker to single-directory selection', async () => {
    const remoteSelect = vi.fn(async () => ['/remote/project'])
    $connection.set({ mode: 'remote' } as never)
    setDesktopFsRemotePicker({ selectPaths: remoteSelect })

    await expect(selectDesktopPaths({ directories: true })).resolves.toEqual(['/remote/project'])

    expect(remoteSelect).toHaveBeenCalledWith({ directories: true, multiple: false })
    expect(selectPaths).not.toHaveBeenCalled()
  })

  it('surfaces a missing-file bridge result as a thrown error (not an object)', async () => {
    $connection.set({ mode: 'local' } as never)

    // The main process answers "file not on disk" with a structured result
    // instead of rejecting the IPC call (so a restored preview tab pointing at
    // a deleted file doesn't spam Electron's console). The facade converts it
    // back into a rejection so every existing try/catch caller keeps working.
    readFileText.mockResolvedValueOnce({
      ok: false,
      error: 'ENOENT',
      message: 'Text preview failed: file does not exist.',
      path: '/gone.txt'
    })

    await expect(readDesktopFileText('/gone.txt')).rejects.toThrow('Text preview failed: file does not exist.')

    readFileDataUrl.mockResolvedValueOnce({
      ok: false,
      error: 'ENOENT',
      message: 'Text preview failed: file does not exist.'
    })

    await expect(readDesktopFileDataUrl('/gone.png')).rejects.toThrow('Text preview failed: file does not exist.')

    // The rejection is the typed missing-file error, so callers can tell
    // expected absence apart from real failures without string matching.
    readFileText.mockResolvedValueOnce({
      ok: false,
      error: 'ENOENT',
      message: 'gone',
      path: '/gone.txt'
    })

    await expect(readDesktopFileText('/gone.txt')).rejects.toBeInstanceOf(DesktopFileMissingError)
  })

  it('routes remote/browser renameDesktopPath through POST /api/fs/rename with connection & profile scope', async () => {
    $connection.set({ connectionId: 'relayed-box', mode: 'remote', profile: 'ops' } as never)
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    api.mockImplementationOnce(async () => ({ ok: true, path: '/srv/work/renamed.md' }))

    const scope = captureDesktopFsOperationScope()
    await expect(renameDesktopPath('/srv/work/draft.md', '  renamed.md  ', scope)).resolves.toBe(
      '/srv/work/renamed.md'
    )

    expect(api).toHaveBeenCalledWith({
      body: { name: 'renamed.md', path: '/srv/work/draft.md' },
      connectionId: 'relayed-box',
      method: 'POST',
      path: '/api/fs/rename',
      profile: 'ops'
    })
  })

  it('rejects unsafe basenames and stale connection scopes before calling /api/fs/rename', async () => {
    $connection.set({ connectionId: 'box-a', mode: 'remote', profile: 'default' } as never)

    for (const bad of ['', '   ', '.', '..', 'a/b', 'a\\b', 'bad\0name']) {
      await expect(renameDesktopPath('/srv/a.txt', bad)).rejects.toThrow('Invalid name')
    }

    const scopeA = captureDesktopFsOperationScope()
    $connection.set({ connectionId: 'box-b', mode: 'remote', profile: 'default' } as never)
    await expect(renameDesktopPath('/srv/a.txt', 'b.txt', scopeA)).rejects.toThrow(
      'Workspace connection changed while renaming'
    )
    expect(api).not.toHaveBeenCalled()
  })

  it('gates remote rename per connection/profile via /api/status and fails closed on older gateways', async () => {
    const { probeRemoteFsRenameSupport } = await import('./remote-fs-rename')
    const probeCurrent = () => {
      const connection = $connection.get()

      return probeRemoteFsRenameSupport({
        cacheKey: desktopFsCacheKey(connection),
        connectionId: connection?.connectionId || undefined,
        profile: connection?.profile || undefined
      })
    }

    // Primary new gateway advertises fs_rename: true.
    $connection.set({ connectionId: 'new-gw', mode: 'remote', profile: 'default' } as never)
    expect(canRenameDesktopFiles()).toBe(false)
    api.mockImplementationOnce(async () => ({ fs_rename: true }))
    const stopNew = watchCurrentRemoteFsRenameSupport()
    await vi.waitFor(() => expect(canRenameDesktopFiles()).toBe(true))
    stopNew()

    // Switching to an older relayed gateway (no fs_rename key) immediately re-engages the guard.
    $connection.set({ connectionId: 'old-gw', mode: 'remote', profile: 'default' } as never)
    expect(canRenameDesktopFiles()).toBe(false)
    api.mockImplementationOnce(async () => ({ version: '0.20.0' }))
    await expect(probeCurrent()).resolves.toBe(false)
    expect(canRenameDesktopFiles()).toBe(false)

    // Switching back to the new gateway restores cached support without re-probing.
    $connection.set({ connectionId: 'new-gw', mode: 'remote', profile: 'default' } as never)
    expect(canRenameDesktopFiles()).toBe(true)

    // A 405 Method Not Allowed from POST /api/fs/rename immediately downgrades that gateway to unsupported.
    api.mockRejectedValueOnce(Object.assign(new Error('405: {"detail":"Method Not Allowed"}'), { status: 405 }))
    await expect(renameDesktopPath('/srv/a.txt', 'b.txt')).rejects.toThrow('Rename is not supported by this gateway')
    expect(canRenameDesktopFiles()).toBe(false)

    // A 404 "Path not found" (missing file, not missing route) keeps rename enabled.
    markRemoteFsRenameSupport(desktopFsCacheKey(), true)
    api.mockRejectedValueOnce(Object.assign(new Error('404: {"detail":"Path not found"}'), { status: 404 }))
    await expect(renameDesktopPath('/srv/missing.txt', 'b.txt')).rejects.toThrow('Path not found')
    expect(canRenameDesktopFiles()).toBe(true)

    // Per-filesystem atomic rename refusal carries structured code "atomic_rename_unsupported"
    // and keeps gateway rename enabled.
    api.mockRejectedValueOnce(
      Object.assign(
        new Error('501: {"code":"atomic_rename_unsupported","detail":"Atomic rename is not supported on this filesystem"}'),
        { status: 501 }
      )
    )
    await expect(renameDesktopPath('/mnt/fuse/dir', 'dir2')).rejects.toThrow('atomic_rename_unsupported')
    expect(canRenameDesktopFiles()).toBe(true)

    // Backend-level 501 (no atomic_rename_unsupported code) DOES downgrade gateway capability.
    api.mockRejectedValueOnce(
      Object.assign(new Error('501: {"code":"rename_backend_unsupported","detail":"Not supported"}'), { status: 501 })
    )
    await expect(renameDesktopPath('/mnt/fuse/dir', 'dir2')).rejects.toThrow('Rename is not supported by this gateway')
    expect(canRenameDesktopFiles()).toBe(false)
  })

  it('retries after a transient status probe failure, refreshes expired false on workspace ticks without restarting failed probes', async () => {
    const {
      didRemoteFsRenameProbeFail,
      isRemoteFsRenameProbePending,
      probeRemoteFsRenameSupport,
      REMOTE_FS_RENAME_FALSE_TTL_MS
    } = await import('./remote-fs-rename')
    const { $workspaceChangeTick } = await import('@/store/workspace-events')
    const probeCurrent = () => {
      const connection = $connection.get()

      return probeRemoteFsRenameSupport({
        cacheKey: desktopFsCacheKey(connection),
        connectionId: connection?.connectionId || undefined,
        profile: connection?.profile || undefined
      })
    }

    $connection.set({ connectionId: 'flaky-gw', mode: 'remote', profile: 'default' } as never)
    const key = desktopFsCacheKey()

    // First status probe fails transiently — must mark probe failure (not permanent false) so retry succeeds.
    api.mockRejectedValueOnce(new Error('network blip'))
    await expect(probeCurrent()).resolves.toBe(false)
    expect(didRemoteFsRenameProbeFail(key)).toBe(true)
    expect(canRenameDesktopFiles()).toBe(false)

    // Next probe succeeds -> clears failure flag and enables rename.
    api.mockImplementationOnce(async () => ({ fs_rename: true }))
    await expect(probeCurrent()).resolves.toBe(true)
    expect(didRemoteFsRenameProbeFail(key)).toBe(false)
    expect(canRenameDesktopFiles()).toBe(true)

    // Pending SSH probe (`fs_rename_pending: true`) must NOT cache confirmed false and must
    // mark pending (distinct from transport failure) so mounted trees keep polling until settled (A18).
    $connection.set({ connectionId: 'ssh-warming-gw', mode: 'remote', profile: 'default' } as never)
    const sshKey = desktopFsCacheKey()
    api.mockImplementationOnce(async () => ({ fs_rename: false, fs_rename_pending: true }))
    await expect(probeCurrent()).resolves.toBe(false)
    expect(isRemoteFsRenameProbePending(sshKey)).toBe(true)
    expect(didRemoteFsRenameProbeFail(sshKey)).toBe(false)
    expect(canRenameDesktopFiles()).toBe(false)
    api.mockImplementationOnce(async () => ({ fs_rename: true }))
    await expect(probeCurrent()).resolves.toBe(true)
    expect(isRemoteFsRenameProbePending(sshKey)).toBe(false)
    expect(didRemoteFsRenameProbeFail(sshKey)).toBe(false)
    expect(canRenameDesktopFiles()).toBe(true)

    // Workspace ticks recheck expired confirmed-false entries without restarting failed/pending watchers.
    const originalApiImpl = api.getMockImplementation()
    vi.useFakeTimers()
    vi.setSystemTime(1_000_000)
    try {
      // Failing watcher stays bounded to 1 + 3 retries even across rapid workspace ticks.
      let failCalls = 0
      api.mockImplementation(async () => {
        failCalls += 1
        throw new Error('offline')
      })
      $connection.set({ connectionId: 'failing-tick-gw', mode: 'remote', profile: 'default' } as never)
      const stopFailing = watchCurrentRemoteFsRenameSupport()
      await vi.advanceTimersByTimeAsync(120_000)
      expect(failCalls).toBe(4)
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(60_000)
      expect(failCalls).toBe(4)
      stopFailing()

      // Confirmed-false watcher stays quiet within TTL; after TTL, a workspace tick runs through the
      // same watcher so a pending SSH transition continues polling automatically until settled (A1).
      let upgradeCalls = 0
      api.mockImplementation(async () => {
        upgradeCalls += 1
        if (upgradeCalls === 1) {
          return { fs_rename: false }
        }
        if (upgradeCalls === 2) {
          return { fs_rename: false, fs_rename_pending: true }
        }

        return { fs_rename: true }
      })
      $connection.set({ connectionId: 'upgrading-gw', mode: 'remote', profile: 'default' } as never)
      const stopUpgrading = watchCurrentRemoteFsRenameSupport()
      await vi.advanceTimersByTimeAsync(0)
      expect(upgradeCalls).toBe(1)
      expect(canRenameDesktopFiles()).toBe(false)

      // Within TTL: workspace tick does not re-probe.
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(0)
      expect(upgradeCalls).toBe(1)

      // Past TTL: workspace tick re-probes (gets pending), then watcher's own timer polls to true without extra ticks.
      await vi.advanceTimersByTimeAsync(REMOTE_FS_RENAME_FALSE_TTL_MS + 1)
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(0)
      expect(upgradeCalls).toBe(2)
      expect(canRenameDesktopFiles()).toBe(false)
      // Extra workspace ticks while pending do not poll early.
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(0)
      expect(upgradeCalls).toBe(2)
      // Scheduled 2s pending poll completes and flips fs_rename to true.
      await vi.advanceTimersByTimeAsync(2_000)
      expect(upgradeCalls).toBe(3)
      expect(canRenameDesktopFiles()).toBe(true)
      stopUpgrading()

      // Expired-false refresh that fails stays bounded to 1 + 3 retries even with extra workspace ticks.
      let expiredFailCalls = 0
      api.mockImplementation(async () => {
        expiredFailCalls += 1
        if (expiredFailCalls === 1) {
          return { fs_rename: false }
        }

        throw new Error('gateway restarting')
      })
      $connection.set({ connectionId: 'expired-fail-gw', mode: 'remote', profile: 'default' } as never)
      const stopExpiredFail = watchCurrentRemoteFsRenameSupport()
      await vi.advanceTimersByTimeAsync(0)
      expect(expiredFailCalls).toBe(1)
      await vi.advanceTimersByTimeAsync(REMOTE_FS_RENAME_FALSE_TTL_MS + 1)
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(120_000)
      expect(expiredFailCalls).toBe(5) // 1 initial false + 1 refresh attempt + 3 bounded backoff retries
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(60_000)
      expect(expiredFailCalls).toBe(5)
      stopExpiredFail()

      // Third retry confirming fs_rename: false clears failedProbeKeys and allows later expired-false refresh (A5).
      let recoverFalseCalls = 0
      api.mockImplementation(async () => {
        recoverFalseCalls += 1
        if (recoverFalseCalls <= 3) {
          throw new Error('booting')
        }
        if (recoverFalseCalls === 4) {
          return { fs_rename: false }
        }

        return { fs_rename: true }
      })
      $connection.set({ connectionId: 'retry3-false-gw', mode: 'remote', profile: 'default' } as never)
      const stopRetry3False = watchCurrentRemoteFsRenameSupport()
      await vi.advanceTimersByTimeAsync(17_000) // initial + 2s + 5s + 10s = 4th attempt confirms false
      expect(recoverFalseCalls).toBe(4)
      expect(canRenameDesktopFiles()).toBe(false)
      await vi.advanceTimersByTimeAsync(REMOTE_FS_RENAME_FALSE_TTL_MS + 1)
      $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
      await vi.advanceTimersByTimeAsync(0)
      expect(recoverFalseCalls).toBe(5)
      expect(canRenameDesktopFiles()).toBe(true)
      stopRetry3False()
    } finally {
      vi.useRealTimers()
      if (originalApiImpl) {
        api.mockImplementation(originalApiImpl)
      }
    }
  })
})

describe('shouldOfferLocalReveal', () => {
  // The OS file manager can only show what is on this computer (#115167): the
  // focused row's backend decides; the primary's mode only when it is untagged.
  it.each([
    ['', false, true],
    ['', true, false],
    ['local', true, true],
    ['mini', false, false],
    [undefined, true, false]
  ])('connection %s with primaryRemote=%s -> %s', (connectionId, primaryRemote, expected) => {
    expect(shouldOfferLocalReveal(connectionId, primaryRemote)).toBe(expected)
  })

  it('never offers it in a Webapp tab, whose `local` is the gateway serving the page', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'

    try {
      expect(shouldOfferLocalReveal('local', true)).toBe(false)
    } finally {
      delete window.document.documentElement.dataset.hermesDesktopHost
    }
  })
})
