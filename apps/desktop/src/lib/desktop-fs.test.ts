// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { $connection } from '@/store/session'

import {
  canRenameDesktopFiles,
  captureDesktopFsOperationScope,
  createRemoteDir,
  desktopDefaultCwd,
  desktopFileDiff,
  DesktopFileMissingError,
  desktopFsCacheKey,
  desktopGitRoot,
  ensureRemoteFsRenameSupport,
  readDesktopDir,
  readDesktopFileDataUrl,
  readDesktopFileDataUrlLocalFirst,
  readDesktopFileText,
  renameDesktopPath,
  selectDesktopPaths,
  setDesktopFsRemotePicker
} from './desktop-fs'
import { isBrowserHostedDesktop } from './platform'
import { markRemoteFsRenameSupport, resetRemoteFsRenameSupport } from './remote-fs-rename'

const readDir = vi.fn(async () => ({ entries: [{ name: 'local', path: '/local', isDirectory: true }] }))
const readFileText = vi.fn(async (): Promise<unknown> => ({ path: '/local/file.txt', text: 'local', byteSize: 5 }))
const readFileDataUrl = vi.fn(async (): Promise<unknown> => 'data:text/plain;base64,bG9jYWw=')
const gitRoot = vi.fn(async () => '/local')
const selectPaths = vi.fn(async () => ['/local'])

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
      selectPaths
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
    // Primary new gateway advertises fs_rename: true.
    $connection.set({ connectionId: 'new-gw', mode: 'remote', profile: 'default' } as never)
    expect(canRenameDesktopFiles()).toBe(false)
    api.mockImplementationOnce(async () => ({ fs_rename: true }))
    await expect(ensureRemoteFsRenameSupport()).resolves.toBe(true)
    expect(canRenameDesktopFiles()).toBe(true)

    // Switching to an older relayed gateway (no fs_rename key) immediately re-engages the guard.
    $connection.set({ connectionId: 'old-gw', mode: 'remote', profile: 'default' } as never)
    expect(canRenameDesktopFiles()).toBe(false)
    api.mockImplementationOnce(async () => ({ version: '0.20.0' }))
    await expect(ensureRemoteFsRenameSupport()).resolves.toBe(false)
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

  it('retries after a transient status probe failure and refreshes stale false results after TTL', async () => {
    const { didRemoteFsRenameProbeFail, isRemoteFsRenameProbePending, REMOTE_FS_RENAME_FALSE_TTL_MS } = await import(
      './remote-fs-rename'
    )

    $connection.set({ connectionId: 'flaky-gw', mode: 'remote', profile: 'default' } as never)
    const key = desktopFsCacheKey()

    // First status probe fails transiently — must mark probe failure (not permanent false) so retry succeeds.
    api.mockRejectedValueOnce(new Error('network blip'))
    await expect(ensureRemoteFsRenameSupport()).resolves.toBe(false)
    expect(didRemoteFsRenameProbeFail(key)).toBe(true)
    expect(canRenameDesktopFiles()).toBe(false)

    // Next probe succeeds -> clears failure flag and enables rename.
    api.mockImplementationOnce(async () => ({ fs_rename: true }))
    await expect(ensureRemoteFsRenameSupport()).resolves.toBe(true)
    expect(didRemoteFsRenameProbeFail(key)).toBe(false)
    expect(canRenameDesktopFiles()).toBe(true)

    // Pending SSH probe (`fs_rename_pending: true`) must NOT cache confirmed false and must
    // mark pending (distinct from transport failure) so mounted trees keep polling until settled (A18).
    $connection.set({ connectionId: 'ssh-warming-gw', mode: 'remote', profile: 'default' } as never)
    const sshKey = desktopFsCacheKey()
    api.mockImplementationOnce(async () => ({ fs_rename: false, fs_rename_pending: true }))
    await expect(ensureRemoteFsRenameSupport()).resolves.toBe(false)
    expect(isRemoteFsRenameProbePending(sshKey)).toBe(true)
    expect(didRemoteFsRenameProbeFail(sshKey)).toBe(false)
    expect(canRenameDesktopFiles()).toBe(false)
    api.mockImplementationOnce(async () => ({ fs_rename: true }))
    await expect(ensureRemoteFsRenameSupport()).resolves.toBe(true)
    expect(isRemoteFsRenameProbePending(sshKey)).toBe(false)
    expect(didRemoteFsRenameProbeFail(sshKey)).toBe(false)
    expect(canRenameDesktopFiles()).toBe(true)

    // Confirmed false result refreshes after REMOTE_FS_RENAME_FALSE_TTL_MS (e.g. after gateway upgrade).
    $connection.set({ connectionId: 'upgrading-gw', mode: 'remote', profile: 'default' } as never)
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(1_000_000)
    try {
      api.mockImplementationOnce(async () => ({ fs_rename: false }))
      await expect(ensureRemoteFsRenameSupport()).resolves.toBe(false)
      expect(canRenameDesktopFiles()).toBe(false)

      // Within TTL: cached false without calling /api/status again.
      const callsBefore = api.mock.calls.length
      await expect(ensureRemoteFsRenameSupport()).resolves.toBe(false)
      expect(api.mock.calls.length).toBe(callsBefore)

      // Past TTL: re-probes /api/status and picks up fs_rename: true.
      nowSpy.mockReturnValue(1_000_000 + REMOTE_FS_RENAME_FALSE_TTL_MS + 1)
      api.mockImplementationOnce(async () => ({ fs_rename: true }))
      await expect(ensureRemoteFsRenameSupport()).resolves.toBe(true)
      expect(canRenameDesktopFiles()).toBe(true)
    } finally {
      nowSpy.mockRestore()
    }
  })
})
