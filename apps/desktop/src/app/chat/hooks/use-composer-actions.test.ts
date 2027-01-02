// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  $composerAttachments,
  type ComposerAttachment,
  stashSessionDraft,
  takeSessionDraft,
  updateComposerAttachment
} from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, $messagingSessions, $selectedStoredSessionId } from '@/store/session'

import { droppedFileInlineRefs } from '../composer/inline-refs'
import { LARGE_PASTE_MAX_BYTES } from '../composer/large-paste'

import {
  attachmentPreviewDataUrl,
  clipboardFileDrops,
  type DroppedFile,
  extractDroppedFiles,
  HERMES_PATHS_MIME,
  partitionDroppedFiles,
  resolveImageAttachmentPreview,
  stageDroppedFilePath,
  useComposerActions
} from './use-composer-actions'

afterEach(clearNotifications)

// A Finder/Explorer drop carries a native File handle; an in-app drag (project
// tree, gutter line ref) is path-only. The split decides whether a drop becomes
// an inline @file: ref (in-app, workspace-relative, gateway-resolvable) or goes
// through the upload pipeline (OS drop — absolute local path a remote gateway
// can't read, plus image bytes for vision).
const osDrop = (path: string, type = ''): DroppedFile => ({
  file: new File(['x'], path.split('/').pop() || 'f', { type }),
  path
})
const inAppRef = (path: string, extra: Partial<DroppedFile> = {}): DroppedFile => ({ path, ...extra })

describe('partitionDroppedFiles', () => {
  it('routes File-bearing OS drops to osDrops and path-only in-app drags to inAppRefs', () => {
    const finderPdf = osDrop('/Users/mahmoud/Downloads/DEVIS_signed.pdf')
    const projectFile = inAppRef('src/index.ts')

    const { inAppRefs, osDrops } = partitionDroppedFiles([finderPdf, projectFile])

    expect(osDrops).toEqual([finderPdf])
    expect(inAppRefs).toEqual([projectFile])
  })

  it('splits a mixed drop and preserves order within each group', () => {
    const a = inAppRef('a.ts')
    const b = osDrop('/abs/b.pdf')
    const c = inAppRef('c.ts')
    const d = osDrop('/abs/d.png')

    const { inAppRefs, osDrops } = partitionDroppedFiles([a, b, c, d])

    expect(inAppRefs).toEqual([a, c])
    expect(osDrops).toEqual([b, d])
  })

  it('keeps workspace drops inline and stages files outside the session workspace', () => {
    const finderPdf = osDrop('/Users/mahmoud/Downloads/DEVIS_signed.pdf')
    const screenshot = osDrop('/var/folders/shot.png')
    const pathless = { file: new File(['x'], 'notes.txt'), path: '' }
    const score = osDrop('/Users/mahmoud/projects/app/demo.mid', 'audio/midi')
    const sibling = osDrop('/Users/mahmoud/projects/app-old/song.mid', 'audio/midi')
    const local = partitionDroppedFiles([finderPdf, screenshot, pathless, score, sibling], {
      backendCwd: '/Users/mahmoud/projects/app',
      remote: false,
      terminalBackend: 'local'
    })

    expect(local.inAppRefs).toEqual([score])
    expect(local.osDrops).toEqual([finderPdf, screenshot, pathless, sibling])
    expect(partitionDroppedFiles([score], { remote: false }).osDrops).toEqual([score])
    const windows = osDrop('C:/Work/files/demo.mid')
    expect(partitionDroppedFiles([windows], { backendCwd: 'c:\\work' }).inAppRefs).toEqual([windows])

    // Remote gateway: this machine's paths never resolve there.
    const remote = partitionDroppedFiles([finderPdf], {
      backendCwd: '/home/gateway/app',
      remote: true,
      terminalBackend: 'local'
    })

    expect(remote).toEqual({ inAppRefs: [], osDrops: [finderPdf] })

    // Local connection but a container backend: the host path would dangle
    // inside the sandbox (#76577).
    const docker = partitionDroppedFiles([finderPdf], {
      backendCwd: '/workspace',
      remote: false,
      terminalBackend: 'docker'
    })

    expect(docker.osDrops).toEqual([finderPdf])

    // Local connection, POSIX backend cwd, Windows host path (#15317).
    const wsl = partitionDroppedFiles([osDrop('C:\\Users\\al\\Downloads\\report.txt')], {
      backendCwd: '/home/gateway/app',
      remote: false,
      terminalBackend: 'local'
    })

    expect(wsl.osDrops).toHaveLength(1)
  })
})

// Minimal DataTransfer stand-in. A real OS drop populates BOTH `items` (which
// alone carries webkitGetAsEntry for folder detection) and `files`; the mock
// mirrors that so the dedup path is exercised too.
interface StubEntry {
  path: string
  isDirectory: boolean
}

function stubTransfer(
  entries: StubEntry[],
  internalRaw = '',
  uriList = ''
): DataTransfer & { _pathByFile: Map<File, string> } {
  const files = entries.map(entry => new File(['x'], entry.path.split('/').pop() || 'f'))
  // A virtual shortcut File (browser link drag on Windows) has a name but no path.
  const pathByFile = new Map(files.map((file, i) => [file, entries[i].path.includes('/') ? entries[i].path : '']))

  const items: Record<number | string, unknown> = { length: entries.length }
  entries.forEach((entry, i) => {
    items[i] = {
      kind: 'file' as const,
      getAsFile: () => files[i],
      webkitGetAsEntry: () => ({ isDirectory: entry.isDirectory, isFile: !entry.isDirectory })
    }
  })

  return {
    getData: (mime: string) => (mime === HERMES_PATHS_MIME ? internalRaw : mime === 'text/uri-list' ? uriList : ''),
    files: {
      length: files.length,
      item: (i: number) => files[i] ?? null
    },
    items,
    _pathByFile: pathByFile
  } as unknown as DataTransfer & { _pathByFile: Map<File, string> }
}

describe('extractDroppedFiles', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  const stubBridge = (transfer: DataTransfer & { _pathByFile: Map<File, string> }) => {
    vi.stubGlobal('window', {
      hermesDesktop: {
        getPathForFile: (file: File) => transfer._pathByFile.get(file) ?? ''
      }
    })
  }

  it('emits a dropped directory as a path-only entry with isDirectory (no File to upload)', () => {
    const transfer = stubTransfer([{ path: '/Users/jeff/projects/hermes', isDirectory: true }]) as DataTransfer & {
      _pathByFile: Map<File, string>
    }

    stubBridge(transfer)

    const result = extractDroppedFiles(transfer)

    expect(result).toHaveLength(1)
    expect(result[0]?.isDirectory).toBe(true)
    expect(result[0]?.path).toBe('/Users/jeff/projects/hermes')
    // A directory carries no bytes — it must NOT ride the File/upload pipeline.
    expect(result[0]?.file).toBeUndefined()
    // And it partitions as an in-app ref (→ @folder:), never an OS upload drop.
    expect(partitionDroppedFiles(result).osDrops).toEqual([])
  })

  it('classifies a mixed folder+file drop independently', () => {
    const transfer = stubTransfer([
      { path: '/abs/src', isDirectory: true },
      { path: '/abs/notes.txt', isDirectory: false }
    ]) as DataTransfer & { _pathByFile: Map<File, string> }

    stubBridge(transfer)

    const result = extractDroppedFiles(transfer)
    const { inAppRefs, osDrops } = partitionDroppedFiles(result)

    expect(inAppRefs.map(entry => entry.path)).toEqual(['/abs/src'])
    expect(inAppRefs[0]?.isDirectory).toBe(true)
    expect(osDrops.map(entry => entry.path)).toEqual(['/abs/notes.txt'])
  })

  it('turns a browser link drag into an @url chip instead of failing on the virtual .url stub', () => {
    // Dragging a link out of a browser on Windows lands as `text/uri-list` plus a
    // path-less `<title>.url` shortcut File. That stub used to reach the upload
    // pipeline and toast "Could not attach agent-wiki.url".
    const transfer = stubTransfer(
      [{ path: 'agent-wiki.url', isDirectory: false }],
      '',
      'https://example.com/wiki/agent?x=1\r\n'
    ) as DataTransfer & { _pathByFile: Map<File, string> }

    stubBridge(transfer)

    const result = extractDroppedFiles(transfer)

    expect(result).toEqual([{ path: '', url: 'https://example.com/wiki/agent?x=1' }])
    expect(partitionDroppedFiles(result).osDrops).toEqual([])
    expect(droppedFileInlineRefs(result, '/w')).toEqual(['@url:https://example.com/wiki/agent?x=1'])
  })

  it.each(['song.mid', 'track.caf', 'README', 'notes.txt', 'photo.heic', 'photo.avif'])('keeps %s ahead of its source URL and rejects an empty paste', name => {
    const transfer = stubTransfer([{ path: name, isDirectory: false }], '', 'https://example.com/' + name)
    stubBridge(transfer)
    const file = transfer.files.item(0)!
    expect(clipboardFileDrops(transfer)).toEqual([{ file, path: '' }])

    Object.defineProperty(file, 'size', { value: 0 })
    expect(clipboardFileDrops(transfer)).toEqual([])
  })

  it('discards the browser shortcut even when the file arrives first', () => {
    const transfer = stubTransfer(
      [{ path: 'report.pdf', isDirectory: false }, { path: 'report.webloc', isDirectory: false }],
      '',
      'https://example.com/report.pdf'
    )
    stubBridge(transfer)

    expect(extractDroppedFiles(transfer)).toEqual([{ file: transfer.files.item(0), path: '' }])
  })

  it('keeps a path-less image dragged off a web page as an upload, not a link chip', () => {
    const transfer = stubTransfer(
      [{ path: 'logo.png', isDirectory: false }],
      '',
      'https://example.com/logo.png'
    ) as DataTransfer & { _pathByFile: Map<File, string> }

    stubBridge(transfer)

    const result = extractDroppedFiles(transfer)

    expect(result).toHaveLength(1)
    expect(result[0]?.file).toBeInstanceOf(File)
    expect(result[0]?.url).toBeUndefined()
  })

  // The browser Webapp has no host path for a dropped folder: report it, never drop it silently.
  it('keeps a path-less dropped folder on the attach pipeline, where it is reported', async () => {
    const transfer = stubTransfer([{ path: 'samples.wav', isDirectory: true }])
    stubBridge(transfer)

    const result = extractDroppedFiles(transfer)

    expect(result).toEqual([{ file: expect.any(File), isDirectory: true, path: '' }])
    expect(partitionDroppedFiles(result).osDrops).toHaveLength(1)
    await expect(stageDroppedFilePath(result[0]!)).rejects.toThrow("Folders can't be attached by dropping them")
  })
})

describe('attachmentPreviewDataUrl', () => {
  const LOCAL_PREVIEW = 'data:image/png;base64,bG9jYWw='
  const REMOTE_PREVIEW = 'data:image/png;base64,cmVtb3Rl'

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.clearAllMocks()
    $connection.set(null)
  })

  it('reads a local path via the local bridge even in remote mode (paperclip/paste/OS drop)', async () => {
    const readFileDataUrl = vi.fn(async () => LOCAL_PREVIEW)
    const api = vi.fn()

    vi.stubGlobal('window', { hermesDesktop: { api, readFileDataUrl } })
    $connection.set({ mode: 'remote' } as never)

    await expect(attachmentPreviewDataUrl('/Users/me/Pictures/pic.png')).resolves.toBe(LOCAL_PREVIEW)

    expect(readFileDataUrl).toHaveBeenCalledWith('/Users/me/Pictures/pic.png')
    expect(api).not.toHaveBeenCalled()
  })

  it('falls back to the remote fs bridge when the path is not on this machine (project-tree drag)', async () => {
    const readFileDataUrl = vi.fn(async () => {
      throw new Error('ENOENT')
    })

    const api = vi.fn(async ({ path }: { path: string }) => {
      if (path.startsWith('/api/fs/read-data-url?')) {
        return { dataUrl: REMOTE_PREVIEW }
      }

      throw new Error(`unexpected path ${path}`)
    })

    vi.stubGlobal('window', { hermesDesktop: { api, readFileDataUrl } })
    $connection.set({ mode: 'remote' } as never)

    await expect(attachmentPreviewDataUrl('/home/gateway/shot.png')).resolves.toBe(REMOTE_PREVIEW)

    expect(api).toHaveBeenCalledWith({
      path: '/api/fs/read-data-url?path=%2Fhome%2Fgateway%2Fshot.png'
    })
  })

  it('falls back when the local bridge returns an empty read', async () => {
    const readFileDataUrl = vi.fn(async () => '')

    const api = vi.fn(async () => ({ dataUrl: REMOTE_PREVIEW }))

    vi.stubGlobal('window', { hermesDesktop: { api, readFileDataUrl } })
    $connection.set({ mode: 'remote' } as never)

    await expect(attachmentPreviewDataUrl('/home/gateway/shot.png')).resolves.toBe(REMOTE_PREVIEW)
  })
})

describe('useComposerActions native image drops', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.unstubAllGlobals()
    vi.clearAllMocks()
  })

  it('does not attach a screenshot when its draft changes during native image saving', async () => {
    let finishSave!: (path: string) => void

    const saveImageBuffer = vi.fn(
      () =>
        new Promise<string>(resolve => {
          finishSave = resolve
        })
    )

    const add = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { saveImageBuffer } })

    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: null,
        currentCwd: '/test',
        requestGateway: vi.fn(),
        scope: {
          add,
          remove: vi.fn(() => null),
          target: 'main',
          update: vi.fn(() => true),
          updateIfCurrent: vi.fn(() => true)
        }
      })
    )

    let current = true

    const pending = result.current.attachImageBlob(
      new Blob([new Uint8Array([1])], { type: 'image/png' }),
      () => current
    )

    await vi.waitFor(() => expect(saveImageBuffer).toHaveBeenCalledOnce())
    current = false
    finishSave('/test/screenshot.png')
    expect(await pending).toBe(false)
    expect(add).not.toHaveBeenCalled()
  })

  it('copies dropped screenshot bytes before trusting a transient macOS path', async () => {
    const transientPath =
      '/var/folders/x7/example/T/TemporaryItems/NSIRD_screencaptureui_4roSuW/Screen Shot 2026-08-11.png'

    const durablePath = '/Users/test/Library/Application Support/Hermes/composer-images/composer_saved.png'
    const previewUrl = 'data:image/png;base64,c2NyZWVuc2hvdA=='

    const screenshot = new File([new Uint8Array([1, 2, 3])], 'Screen Shot 2026-08-11.png', {
      type: 'image/png'
    })

    const saveImageBuffer = vi.fn(async () => durablePath)

    const readFileDataUrl = vi.fn(async (path: string) => {
      if (path === transientPath) {
        throw new Error('temporary screenshot path disappeared')
      }

      return previewUrl
    })

    const add = vi.fn<(attachment: ComposerAttachment) => void>()

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        readFileDataUrl,
        saveImageBuffer
      }
    })

    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: null,
        currentCwd: '/Users/test/project',
        requestGateway: vi.fn(),
        scope: {
          add,
          remove: vi.fn(() => null),
          target: 'test-composer',
          update: vi.fn(() => true),
          updateIfCurrent: vi.fn(() => true)
        }
      })
    )

    let attached = false

    await act(async () => {
      attached = await result.current.attachDroppedItems([{ file: screenshot, path: transientPath }])
    })

    expect(attached).toBe(true)
    expect(saveImageBuffer).toHaveBeenCalledWith(expect.any(Uint8Array), '.png', 'Screen Shot 2026-08-11.png')
    // The in-hand blob backs the chip preview (object URL — #63682), so the
    // durable path is never base64-read over IPC either.
    expect(readFileDataUrl).not.toHaveBeenCalled()
    // The attachment is keyed to the DURABLE path, not the transient one.
    expect(add).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: 'image',
        path: durablePath
      })
    )
  })
})

describe('useComposerActions audio and video clips', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.clearAllMocks()
  })

  it('stages local clips by path and keeps workspace files as inline refs', () => {
    const song = osDrop('/Users/me/Music/beeps.wav')
    const movie = osDrop('/Users/me/Movies/clip.mp4')
    const mp2 = osDrop('/Users/me/Music/take.mp2', 'audio/mpeg')
    const score = osDrop('/Users/me/Music/song.mid', 'audio/midi')

    const { inAppRefs, osDrops } = partitionDroppedFiles([song, movie, mp2, score], {
      backendCwd: '/Users/me/Music',
      remote: false,
      terminalBackend: 'local'
    })

    expect(inAppRefs).toEqual([mp2, score])
    expect(osDrops).toEqual([song, movie])
  })

  it.each([
    ['song.MIDI', 'audio/midi'],
    ['take.caf', 'audio/x-caf'],
    ['outline.svg', 'image/svg+xml'],
    ['untyped.png', 'application/octet-stream'],
    ['archive.tar.gz', 'application/gzip'],
    ['notes.markdown', 'text/markdown'],
    ['README', '']
  ])('attaches a virtual %s as a file with its original bytes and name', async (name, type) => {
    const bytes = new Uint8Array([0, 255, 3, 4])
    const file = new File([bytes], name, { type })
    const saveAttachmentBuffer = vi.fn(async () => `/cache/drop/${name}`)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { saveAttachmentBuffer } })
    const add = vi.fn<(attachment: ComposerAttachment) => void>()
    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: 'a',
        currentCwd: '',
        requestGateway: vi.fn(),
        scope: { add, remove: vi.fn(() => null), target: 'main', update: vi.fn(() => true), updateIfCurrent: vi.fn(() => true) }
      })
    )

    await act(async () => {
      await result.current.attachDroppedItems([{ file, path: '' }])
    })

    expect(saveAttachmentBuffer).toHaveBeenCalledWith(bytes, name)
    expect(add).toHaveBeenCalledWith(expect.objectContaining({ kind: 'file', label: name, refText: `@file:/cache/drop/${name}` }))
  })

  it('rejects empty and oversized files before buffering on Desktop', async () => {
    const file = new File([], 'notes.txt')
    const read = vi.fn()
    Object.defineProperty(file, 'arrayBuffer', { value: read })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { saveAttachmentBuffer: vi.fn() } })

    await expect(stageDroppedFilePath({ file, path: '' })).rejects.toThrow('empty')
    Object.defineProperty(file, 'size', { value: 64 * 1024 * 1024 + 1 })
    await expect(stageDroppedFilePath({ file, path: '' })).rejects.toThrow('64 MiB')
    expect(read).not.toHaveBeenCalled()
  })

  it('saves a pathless Desktop clip with its media extension and never writes a late chip into another draft', async () => {
    const bytes = new Uint8Array([1, 2, 3])
    const file = new File([bytes], 'clipboard', { type: 'video/mp4' })
    Object.defineProperty(file, 'arrayBuffer', { value: async () => bytes.buffer })
    const saveImageBuffer = vi.fn(async () => '/cache/clipboard_abcd12.mp4')
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { saveImageBuffer } })
    const add = vi.fn<(attachment: ComposerAttachment) => void>()
    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: 'a',
        currentCwd: '',
        requestGateway: vi.fn(),
        scope: { add, remove: vi.fn(() => null), target: 'main', update: vi.fn(() => true), updateIfCurrent: vi.fn(() => true) }
      })
    )

    await act(async () => {
      await result.current.attachDroppedItems([{ file, path: '' }])
    })
    expect(saveImageBuffer).toHaveBeenCalledWith(bytes, '.mp4', file.name)
    expect(add).toHaveBeenCalledWith(expect.objectContaining({ kind: 'video', label: 'clipboard.mp4', path: '/cache/clipboard_abcd12.mp4' }))

    let current = true
    saveImageBuffer.mockImplementationOnce(async () => {
      current = false

      return '/cache/late.mp4'
    })
    await act(async () => {
      await result.current.attachDroppedItems([{ file, path: '' }, osDrop('/late.mp3')], () => current)
    })
    expect(saveImageBuffer).toHaveBeenCalledTimes(2)
    expect(add).toHaveBeenCalledTimes(1)
  })

  it('rejects an oversized clip before reading it and attaches the remaining clips', async () => {
    const oversized = new File([], 'large.mp4', { type: 'video/mp4' })
    const read = vi.fn()
    Object.defineProperties(oversized, { size: { value: 64 * 1024 * 1024 + 1 }, arrayBuffer: { value: read } })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { saveImageBuffer: vi.fn() } })
    const add = vi.fn<(attachment: ComposerAttachment) => void>()

    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: null,
        currentCwd: '/Users/me/project',
        requestGateway: vi.fn(),
        scope: { add, remove: vi.fn(() => null), target: 'main', update: vi.fn(() => true), updateIfCurrent: vi.fn(() => true) }
      })
    )

    await act(async () => {
      await result.current.attachDroppedItems([
        { file: oversized, path: '' },
        osDrop('/Users/me/Music/beeps.wav'),
        osDrop('/Users/me/Movies/clip.mp4', 'video/mp4')
      ])
    })

    expect(read).not.toHaveBeenCalled()
    expect($notifications.get().at(-1)).toMatchObject({ kind: 'warning', message: expect.stringMatching(/large.mp4.*64 MiB/) })
    expect(add.mock.calls.map(([attachment]) => [attachment.kind, attachment.path, attachment.refText])).toEqual([
      ['audio', '/Users/me/Music/beeps.wav', undefined],
      ['video', '/Users/me/Movies/clip.mp4', undefined]
    ])
  })
})

describe('useComposerActions generated paste title metadata', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.clearAllMocks()
  })

  it('marks only a Hermes-generated large paste with a bounded title preview', async () => {
    const savePastedText = vi.fn(async () => '/tmp/composer-pastes/pasted-content.txt')
    const add = vi.fn<(attachment: ComposerAttachment) => void>()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { savePastedText } })

    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: null,
        currentCwd: '/test',
        requestGateway: vi.fn(),
        scope: {
          add,
          remove: vi.fn(() => null),
          target: 'main',
          update: vi.fn(() => true),
          updateIfCurrent: vi.fn(() => true)
        }
      })
    )

    const pasted = `Database migration incident\n${'x'.repeat(1_500)}`
    await expect(result.current.attachPastedText(pasted)).resolves.toBe(true)

    expect(add).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: 'file',
        path: '/tmp/composer-pastes/pasted-content.txt',
        refText: '@file:/tmp/composer-pastes/pasted-content.txt',
        titlePreview: pasted.slice(0, 1_000)
      })
    )
  })
})

describe('useComposerActions large paste in a messaging-platform chat', () => {
  afterEach(() => {
    $messagingSessions.set([])
    $selectedStoredSessionId.set(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.clearAllMocks()
  })

  // The gateway refuses a file attach for a session that is not a local one, so a paste
  // turned into a file there could never be sent. It stays inline, like a typed message.
  const pasteInto = (storedSessionId?: null | string) => {
    const savePastedText = vi.fn(async () => '/tmp/composer-pastes/pasted-content.txt')
    const add = vi.fn<(attachment: ComposerAttachment) => void>()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { savePastedText } })
    $messagingSessions.set([{ id: 'tg-1', source: 'telegram' }] as never)

    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: 'runtime-1',
        currentCwd: '/test',
        requestGateway: vi.fn(),
        scope: {
          add,
          remove: vi.fn(() => null),
          target: 'main',
          update: vi.fn(() => true),
          updateIfCurrent: vi.fn(() => true)
        },
        ...(storedSessionId === undefined ? {} : { storedSessionId })
      })
    )

    return { add, result, savePastedText }
  }

  it('leaves the paste inline and writes no file', async () => {
    const { add, result, savePastedText } = pasteInto('tg-1')

    await expect(result.current.attachPastedText('x'.repeat(4_000))).resolves.toBe(false)

    expect(savePastedText).not.toHaveBeenCalled()
    expect(add).not.toHaveBeenCalled()
  })

  it('drops a paste over the save cap after the error toast instead of inlining it', async () => {
    const { add, result, savePastedText } = pasteInto('tg-1')

    // Two UTF-8 bytes per character: the cap counts bytes, not string length.
    await expect(result.current.attachPastedText('é'.repeat(LARGE_PASTE_MAX_BYTES / 2 + 1))).resolves.toBe(true)

    expect(savePastedText).not.toHaveBeenCalled()
    expect(add).not.toHaveBeenCalled()
    expect($notifications.get().at(-1)).toMatchObject({ kind: 'error', message: expect.stringContaining('too large') })
  })

  it('uses the selected chat when the main composer names none', async () => {
    $selectedStoredSessionId.set('tg-1')
    const { add, result, savePastedText } = pasteInto()

    await expect(result.current.attachPastedText('x'.repeat(4_000))).resolves.toBe(false)

    expect(savePastedText).not.toHaveBeenCalled()
    expect(add).not.toHaveBeenCalled()
  })

  it('does not borrow the selected chat for a composer with no stored chat', async () => {
    $selectedStoredSessionId.set('tg-1')
    const { add, result } = pasteInto(null)

    await expect(result.current.attachPastedText('x'.repeat(4_000))).resolves.toBe(true)

    expect(add).toHaveBeenCalledWith(expect.objectContaining({ kind: 'file' }))
  })

  it('still attaches the paste in any other chat', async () => {
    const { add, result } = pasteInto('desktop-1')

    await expect(result.current.attachPastedText('x'.repeat(4_000))).resolves.toBe(true)

    expect(add).toHaveBeenCalledWith(expect.objectContaining({ kind: 'file' }))
  })
})

describe('useComposerActions oversized paste rejection', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.clearAllMocks()
  })

  const renderWithSave = (savePastedText: () => Promise<string>) => {
    const add = vi.fn<(attachment: ComposerAttachment) => void>()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { savePastedText } })

    const { result } = renderHook(() =>
      useComposerActions({
        activeSessionId: null,
        currentCwd: '/test',
        requestGateway: vi.fn(),
        scope: {
          add,
          remove: vi.fn(() => null),
          target: 'main',
          update: vi.fn(() => true),
          updateIfCurrent: vi.fn(() => true)
        }
      })
    )

    return { add, result }
  }

  it('consumes a paste the main process rejects for size instead of inlining it', async () => {
    const { add, result } = renderWithSave(async () => {
      throw new Error(
        "Error invoking remote method 'hermes:savePastedText': Error: savePastedText: text is too large (70000000 bytes; limit 67108864)."
      )
    })

    await expect(result.current.attachPastedText('x'.repeat(2_000))).resolves.toBe(true)
    expect(add).not.toHaveBeenCalled()
  })

  it('still falls back to inline insertion on an ordinary write failure', async () => {
    const { add, result } = renderWithSave(async () => {
      throw new Error("Error invoking remote method 'hermes:savePastedText': Error: EACCES: permission denied")
    })

    await expect(result.current.attachPastedText('x'.repeat(2_000))).resolves.toBe(false)
    expect(add).not.toHaveBeenCalled()
  })
})

describe('attachImagePath thumbnail separation', () => {
  // Full-resolution data URL the local bridge returns for a pasted screenshot.
  // Content is irrelevant — the mock bitmap below reports 4000×3000 so the
  // real downscale path runs (the data URL itself is never decoded in jsdom).
  const FULL_RES =
    'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+GkZcAAAAASUVORK5CYII='

  afterEach(() => {
    vi.unstubAllGlobals()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $composerAttachments.set([])
    $connection.set(null)
  })

  it('does not resurrect an attachment removed while its queued resize is in flight', async () => {
    const readFileDataUrl = vi.fn(async () => FULL_RES)

    ;(
      window as unknown as {
        hermesDesktop: { readFileDataUrl: typeof readFileDataUrl }
      }
    ).hermesDesktop = { readFileDataUrl }

    let resolveBitmap!: (bitmap: { close: () => void; height: number; width: number }) => void

    const createBitmap = vi.fn(
      () =>
        new Promise<{ close: () => void; height: number; width: number }>(resolve => {
          resolveBitmap = resolve
        })
    )

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ blob: async () => new Blob([new Uint8Array([0])], { type: 'image/png' }) }))
    )
    vi.stubGlobal('createImageBitmap', createBitmap)

    class MockOffscreenCanvas {
      getContext = () => ({ drawImage: vi.fn() })
      convertToBlob = vi.fn(async () => new Blob(['x'], { type: 'image/png' }))
      constructor(_width: number, _height: number) {}
    }

    vi.stubGlobal('OffscreenCanvas', MockOffscreenCanvas)

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '', requestGateway: vi.fn() })
    )

    let pending!: Promise<boolean>

    act(() => {
      pending = result.current.attachImagePath('/tmp/shot.png')
    })

    await waitFor(() => expect(createBitmap).toHaveBeenCalledOnce())
    expect($composerAttachments.get()).toHaveLength(1)

    await act(async () => {
      await result.current.removeAttachment('image:/tmp/shot.png')
    })
    expect($composerAttachments.get()).toEqual([])

    resolveBitmap({ close: vi.fn(), height: 3000, width: 4000 })

    await act(async () => {
      await pending
    })

    expect($composerAttachments.get()).toEqual([])
  })

  it('does not apply a removed occurrence thumbnail to the same path when reattached', async () => {
    let resolveSecondRead!: (value: string) => void

    const secondRead = new Promise<string>(resolve => {
      resolveSecondRead = resolve
    })

    const readFileDataUrl = vi.fn().mockResolvedValueOnce(FULL_RES).mockReturnValueOnce(secondRead)

    ;(
      window as unknown as {
        hermesDesktop: { readFileDataUrl: typeof readFileDataUrl }
      }
    ).hermesDesktop = { readFileDataUrl }

    let resolveBitmap!: (bitmap: { close: () => void; height: number; width: number }) => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ blob: async () => new Blob([new Uint8Array([0])], { type: 'image/png' }) }))
    )
    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(
        () =>
          new Promise<{ close: () => void; height: number; width: number }>(resolve => {
            resolveBitmap = resolve
          })
      )
    )

    class MockOffscreenCanvas {
      getContext = () => ({ drawImage: vi.fn() })
      convertToBlob = vi.fn(async () => new Blob(['first'], { type: 'image/png' }))
      constructor(_width: number, _height: number) {}
    }

    vi.stubGlobal('OffscreenCanvas', MockOffscreenCanvas)

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '', requestGateway: vi.fn() })
    )

    let first!: Promise<boolean>
    let replacement!: Promise<boolean>

    act(() => {
      first = result.current.attachImagePath('/tmp/shot.png')
    })

    await waitFor(() => expect(createImageBitmap).toHaveBeenCalledOnce())

    await act(async () => {
      await result.current.removeAttachment('image:/tmp/shot.png')
    })

    act(() => {
      replacement = result.current.attachImagePath('/tmp/shot.png')
    })

    resolveBitmap({ close: vi.fn(), height: 3000, width: 4000 })
    await waitFor(() => expect(readFileDataUrl).toHaveBeenCalledTimes(2))

    const afterRemovedOccurrenceResolved = $composerAttachments.get()[0]

    resolveSecondRead('data:text/plain;base64,c2Vjb25k')

    await act(async () => {
      await Promise.all([first, replacement])
    })

    expect(afterRemovedOccurrenceResolved?.thumbnailUrl).toBeUndefined()
    expect($composerAttachments.get()[0]?.previewUrl).toBe('data:text/plain;base64,c2Vjb25k')
  })

  it('merges a delayed thumbnail into the latest staged state of the same occurrence', async () => {
    const readFileDataUrl = vi.fn(async () => FULL_RES)

    ;(
      window as unknown as {
        hermesDesktop: { readFileDataUrl: typeof readFileDataUrl }
      }
    ).hermesDesktop = { readFileDataUrl }

    let resolveBitmap!: (bitmap: { close: () => void; height: number; width: number }) => void

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ blob: async () => new Blob([new Uint8Array([0])], { type: 'image/png' }) }))
    )
    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(
        () =>
          new Promise<{ close: () => void; height: number; width: number }>(resolve => {
            resolveBitmap = resolve
          })
      )
    )

    class MockOffscreenCanvas {
      getContext = () => ({ drawImage: vi.fn() })
      convertToBlob = vi.fn(async () => new Blob(['thumbnail'], { type: 'image/png' }))
      constructor(_width: number, _height: number) {}
    }

    vi.stubGlobal('OffscreenCanvas', MockOffscreenCanvas)

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '', requestGateway: vi.fn() })
    )

    let pending!: Promise<boolean>

    act(() => {
      pending = result.current.attachImagePath('C:\\Users\\alice\\Pictures\\photo.png')
    })

    await waitFor(() => expect(createImageBitmap).toHaveBeenCalledOnce())

    const original = $composerAttachments.get()[0]!
    updateComposerAttachment({
      ...original,
      attachedSessionId: 'session-1',
      label: 'photo.png',
      path: '/root/.hermes/attachments/photo.png',
      uploadState: undefined
    })

    resolveBitmap({ close: vi.fn(), height: 3000, width: 4000 })

    await act(async () => {
      await pending
    })

    expect($composerAttachments.get()[0]).toMatchObject({
      attachedSessionId: 'session-1',
      path: '/root/.hermes/attachments/photo.png',
      thumbnailUrl: expect.stringMatching(/^data:image\/png;base64,/)
    })
  })

  it('retains only the bounded thumbnail after creating a composer image preview', async () => {
    const readFileDataUrl = vi.fn(async () => FULL_RES)

    ;(
      window as unknown as {
        hermesDesktop: { readFileDataUrl: typeof readFileDataUrl }
      }
    ).hermesDesktop = { readFileDataUrl }

    // Exercise the real downscale path: 4000×3000 bitmap → 512×384 canvas.
    const drawImage = vi.fn()
    const close = vi.fn()

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({
        blob: async () => new Blob([new Uint8Array([0])], { type: 'image/png' })
      }))
    )
    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(async () => ({ width: 4000, height: 3000, close }))
    )

    class MockOffscreenCanvas {
      getContext = () => ({ drawImage })
      convertToBlob = vi.fn(async () => new Blob(['x'], { type: 'image/png' }))
      constructor(_width: number, _height: number) {}
    }

    vi.stubGlobal('OffscreenCanvas', MockOffscreenCanvas)

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '', requestGateway: vi.fn() })
    )

    await act(async () => {
      await result.current.attachImagePath('/tmp/shot.png')
    })

    const attachment = $composerAttachments.get()[0]

    expect(attachment).toBeDefined()
    // The composer retains only the bounded value; full bytes are re-read from
    // `path` on demand by the lightbox and independently by submit/upload.
    expect(attachment?.previewUrl).toBeUndefined()
    expect(attachment?.thumbnailUrl).toBeDefined()
    expect(attachment?.thumbnailUrl).not.toBe(FULL_RES)
    expect(JSON.stringify(attachment)).not.toContain(FULL_RES)
    expect(drawImage).toHaveBeenCalledWith(expect.anything(), 0, 0, 512, 384)
    expect(close).toHaveBeenCalled()
  })

  it('processes 72 image reads one at a time and retains only bounded thumbnails', async () => {
    let activeReads = 0
    let maxActiveReads = 0

    const readFileDataUrl = vi.fn(async () => {
      activeReads += 1
      maxActiveReads = Math.max(maxActiveReads, activeReads)
      await Promise.resolve()
      activeReads -= 1

      return FULL_RES
    })

    ;(
      window as unknown as {
        hermesDesktop: { readFileDataUrl: typeof readFileDataUrl }
      }
    ).hermesDesktop = { readFileDataUrl }

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => ({ blob: async () => new Blob([new Uint8Array([0])], { type: 'image/png' }) }))
    )
    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(async () => ({ close: vi.fn(), height: 6000, width: 6000 }))
    )

    class MockOffscreenCanvas {
      getContext = () => ({ drawImage: vi.fn() })
      convertToBlob = vi.fn(async () => new Blob(['x'], { type: 'image/png' }))
      constructor(_width: number, _height: number) {}
    }

    vi.stubGlobal('OffscreenCanvas', MockOffscreenCanvas)

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '', requestGateway: vi.fn() })
    )

    await act(async () => {
      await Promise.all(Array.from({ length: 72 }, (_, index) => result.current.attachImagePath(`/tmp/${index}.png`)))
    })

    const attachments = $composerAttachments.get()

    expect(readFileDataUrl).toHaveBeenCalledTimes(72)
    expect(maxActiveReads).toBe(1)
    expect(attachments).toHaveLength(72)
    expect(attachments.every(attachment => attachment.thumbnailUrl?.startsWith('data:image/'))).toBe(true)
    expect(attachments.every(attachment => attachment.previewUrl === undefined)).toBe(true)
    expect(JSON.stringify(attachments)).not.toContain(FULL_RES)
  })

  it('leaves the thumbnail undefined when the preview is not an image', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:text/plain;base64,aGVsbG8=')

    ;(
      window as unknown as {
        hermesDesktop: { readFileDataUrl: typeof readFileDataUrl }
      }
    ).hermesDesktop = { readFileDataUrl }

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '', requestGateway: vi.fn() })
    )

    await act(async () => {
      await result.current.attachImagePath('/tmp/shot.txt')
    })

    const attachment = $composerAttachments.get()[0]

    expect(attachment?.previewUrl).toBe('data:text/plain;base64,aGVsbG8=')
    expect(attachment?.thumbnailUrl).toBeUndefined()
  })
})

describe('resolveImageAttachmentPreview', () => {
  const LOCAL_PREVIEW = 'data:image/png;base64,bG9jYWw='

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    $connection.set(null)
  })

  it('uses an object URL for an in-hand File/Blob (OS Explorer drop) and skips IPC base64', async () => {
    const readFileDataUrl = vi.fn(async () => LOCAL_PREVIEW)
    const createObjectURL = vi.fn(() => 'blob:hermes-preview-1')

    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })
    vi.stubGlobal('URL', { ...URL, createObjectURL, revokeObjectURL: vi.fn() })

    const file = new File([new Uint8Array([1, 2, 3, 4])], 'Lattice.png', { type: 'image/png' })
    const preview = await resolveImageAttachmentPreview('C:\\Users\\Administrator\\Desktop\\Lattice.png', file)

    expect(preview).toBe('blob:hermes-preview-1')
    expect(createObjectURL).toHaveBeenCalledWith(file)
    // The freeze path: never base64-load the dropped image over IPC.
    expect(readFileDataUrl).not.toHaveBeenCalled()
  })

  it('falls back to IPC data-URL preview when only a path is available (paperclip)', async () => {
    const readFileDataUrl = vi.fn(async () => LOCAL_PREVIEW)

    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })

    await expect(resolveImageAttachmentPreview('/Users/me/Pictures/pic.png')).resolves.toBe(LOCAL_PREVIEW)
    expect(readFileDataUrl).toHaveBeenCalledWith('/Users/me/Pictures/pic.png')
  })

  it('ignores an empty Blob and falls back to the path preview', async () => {
    const readFileDataUrl = vi.fn(async () => LOCAL_PREVIEW)

    vi.stubGlobal('window', { hermesDesktop: { readFileDataUrl } })

    const empty = new Blob([])

    await expect(resolveImageAttachmentPreview('/tmp/shot.png', empty)).resolves.toBe(LOCAL_PREVIEW)
    expect(readFileDataUrl).toHaveBeenCalledWith('/tmp/shot.png')
  })
})

describe('useComposerActions pickContextPaths', () => {
  const PREVIEW = 'data:image/png;base64,c2hvdA=='

  afterEach(() => {
    $composerAttachments.set([])
    takeSessionDraft('chat-a')
    $connection.set(null)

    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('keeps classic file picks as @file: refs unless attachImages is opted in, and keeps unsupported image formats as @file:', async () => {
    const selectPaths = vi.fn(async () => ['/client/shot.PNG', '/workspace/icon.svg', '/workspace/fav.ico', '/workspace/scan.tiff'])
    const readFileDataUrl = vi.fn(async () => PREVIEW)

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl, selectPaths }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    // Classic "Files" command calls pickContextPaths('file') without attachImages -> stays @file:.
    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect($composerAttachments.get().map(a => ({ id: a.id, kind: a.kind }))).toEqual([
      { id: 'file:/client/shot.PNG', kind: 'file' },
      { id: 'file:icon.svg', kind: 'file' },
      { id: 'file:fav.ico', kind: 'file' },
      { id: 'file:scan.tiff', kind: 'file' }
    ])

    // Portal "Files and photos" opts into attachImages: only image-upload-supported formats become image chips.
    $composerAttachments.set([])
    await act(async () => {
      await result.current.pickContextPaths('file', { attachImages: true })
    })

    expect(readFileDataUrl).toHaveBeenCalledTimes(1)
    expect(readFileDataUrl).toHaveBeenCalledWith('/client/shot.PNG')
    expect($composerAttachments.get().map(a => ({ id: a.id, kind: a.kind }))).toEqual([
      { id: 'image:/client/shot.PNG', kind: 'image' },
      { id: 'file:icon.svg', kind: 'file' },
      { id: 'file:fav.ico', kind: 'file' },
      { id: 'file:scan.tiff', kind: 'file' }
    ])
  })

  it('routes picked images to image attachments while keeping non-image files as @file: refs', async () => {
    const selectPaths = vi.fn(async () => ['/client/shot.PNG', '/workspace/notes.txt'])
    const readFileDataUrl = vi.fn(async () => PREVIEW)

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl, selectPaths }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    await act(async () => {
      await result.current.pickContextPaths('file', { attachImages: true })
    })

    expect(selectPaths).toHaveBeenCalledWith({
      defaultPath: '/workspace',
      directories: false,
      multiple: true,
      title: 'Add files as context'
    })
    expect(readFileDataUrl).toHaveBeenCalledTimes(1)
    expect(readFileDataUrl).toHaveBeenCalledWith('/client/shot.PNG')
    expect($composerAttachments.get()).toEqual([
      expect.objectContaining({
        detail: '/client/shot.PNG',
        id: 'image:/client/shot.PNG',
        kind: 'image',
        label: 'shot.PNG',
        path: '/client/shot.PNG',
        thumbnailUrl: expect.stringMatching(/^data:image\//)
      }),
      expect.objectContaining({
        detail: 'notes.txt',
        id: 'file:notes.txt',
        kind: 'file',
        label: 'notes.txt',
        path: '/workspace/notes.txt',
        refText: '@file:notes.txt'
      })
    ])
    expect($composerAttachments.get()[0]?.refText).toBeUndefined()
  })

  it('keeps a folder whose name ends in an image extension as a @folder: attachment', async () => {
    const selectPaths = vi.fn(async () => ['/workspace/exports.png'])
    const readFileDataUrl = vi.fn(async () => PREVIEW)

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl, selectPaths }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    await act(async () => {
      await result.current.pickContextPaths('folder', { attachImages: true })
    })

    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect($composerAttachments.get()).toEqual([
      expect.objectContaining({
        detail: 'exports.png',
        id: 'folder:exports.png',
        kind: 'folder',
        label: 'exports.png',
        path: '/workspace/exports.png',
        refText: '@folder:exports.png'
      })
    ])
  })

  it('keeps the original display name for a browser-staged photo without attaching file provenance', async () => {
    const stagedPath = '/srv/hermes/uploads/web-deadbeef-photo.jpg'
    const selectPaths = vi.fn(async () => [stagedPath])
    const readFileDataUrl = vi.fn(async () => 'data:image/jpeg;base64,/9j/')
    const getStagedFileDisplayName = vi.fn((filePath: string) => (filePath === stagedPath ? 'photo.jpg' : undefined))
    const getStagedFileForAttach = vi.fn(() => ({
      install_id: 'install-1',
      path: stagedPath,
      profile_home: '/srv/hermes'
    }))

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { getStagedFileDisplayName, getStagedFileForAttach, readFileDataUrl, selectPaths }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    await act(async () => {
      await result.current.pickContextPaths('file', { attachImages: true })
    })

    expect(getStagedFileForAttach).not.toHaveBeenCalled()
    expect($composerAttachments.get()).toEqual([
      expect.objectContaining({
        detail: stagedPath,
        id: `image:${stagedPath}`,
        kind: 'image',
        label: 'photo.jpg',
        path: stagedPath,
        thumbnailUrl: expect.stringMatching(/^data:image\//)
      })
    ])
    expect($composerAttachments.get()[0]?.stagedUpload).toBeUndefined()
  })

  it('adds every picked chip before awaiting previews so switching chats does not leak later files', async () => {
    let resolvePreview!: (url: string) => void
    const previewDeferred = new Promise<string>(resolve => {
      resolvePreview = resolve
    })
    const selectPaths = vi.fn(async () => ['/client/shot.png', '/workspace/notes.txt'])
    const readFileDataUrl = vi.fn(() => previewDeferred)

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl, selectPaths }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    let pickPromise!: Promise<void>

    await act(async () => {
      pickPromise = result.current.pickContextPaths('file', { attachImages: true })
      await Promise.resolve()
      await Promise.resolve()
    })

    // User switches from chat-a to chat-b while the image preview is still loading.
    stashSessionDraft('chat-a', '', $composerAttachments.get())
    $composerAttachments.set([])

    await act(async () => {
      resolvePreview(PREVIEW)
      await pickPromise
    })

    // chat-b must stay clean; chat-a's stashed draft must hold both the image (with thumbnail) and the file.
    expect($composerAttachments.get()).toEqual([])
    const restored = takeSessionDraft('chat-a')
    expect(restored.attachments).toEqual([
      expect.objectContaining({
        id: 'image:/client/shot.png',
        kind: 'image',
        thumbnailUrl: expect.stringMatching(/^data:image\//)
      }),
      expect.objectContaining({
        id: 'file:notes.txt',
        kind: 'file',
        refText: '@file:notes.txt'
      })
    ])
  })

  it('adds every pickImages chip before awaiting previews so switching chats does not leak later photos', async () => {
    let resolveFirst!: (url: string) => void
    const firstDeferred = new Promise<string>(resolve => {
      resolveFirst = resolve
    })
    const selectPaths = vi.fn(async () => ['/client/first.png', '/client/second.png'])
    const readFileDataUrl = vi.fn((filePath: string) =>
      filePath === '/client/first.png' ? firstDeferred : Promise.resolve(PREVIEW)
    )

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl, selectPaths }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    let pickPromise!: Promise<void>

    await act(async () => {
      pickPromise = result.current.pickImages()
      await Promise.resolve()
      await Promise.resolve()
    })

    stashSessionDraft('chat-a', '', $composerAttachments.get())
    $composerAttachments.set([])

    await act(async () => {
      resolveFirst(PREVIEW)
      await pickPromise
    })

    expect($composerAttachments.get()).toEqual([])
    const restored = takeSessionDraft('chat-a')
    expect(selectPaths).toHaveBeenCalledWith(expect.objectContaining({ multiple: true }))
    expect(restored.attachments).toEqual([
      expect.objectContaining({
        id: 'image:/client/first.png',
        kind: 'image',
        thumbnailUrl: expect.stringMatching(/^data:image\//)
      }),
      expect.objectContaining({
        id: 'image:/client/second.png',
        kind: 'image',
        thumbnailUrl: expect.stringMatching(/^data:image\//)
      })
    ])
  })
})

describe('batch attachment ingestion (HADESK-593)', () => {
  afterEach(() => {
    cleanup()
    $composerAttachments.set([])
    $notifications.set([])
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  const previewUrl = () => {
    let created = 0
    const createObjectURL = vi.fn(() => `blob:batch-preview-${++created}`)

    vi.stubGlobal('URL', { ...URL, createObjectURL, revokeObjectURL: vi.fn() })

    return createObjectURL
  }

  it('attaches every image and mixed file in a single multi-file drop, in drop order', async () => {
    previewUrl()

    let saved = 0
    const saveImageBuffer = vi.fn(async (_data: Uint8Array, ext: string, name?: string) => {
      saved += 1

      return `/tmp/drop-${saved}-${name || `image${ext}`}`
    })

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      writable: true,
      value: { saveImageBuffer }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    const attached = await result.current.attachDroppedItems([
      { file: new File(['a'], 'a.png', { type: 'image/png' }), path: '/drops/a.png' },
      { file: new File(['pdf'], 'report.pdf', { type: 'application/pdf' }), path: '/drops/report.pdf' },
      { file: new File(['b'], 'b.png', { type: 'image/png' }), path: '/drops/b.png' }
    ])

    expect(attached).toBe(true)
    expect($composerAttachments.get().map(attachment => attachment.id)).toEqual([
      'image:/tmp/drop-1-a.png',
      'file:/drops/report.pdf',
      'image:/tmp/drop-2-b.png'
    ])
    expect(saveImageBuffer.mock.calls.map(([, , name]) => name)).toEqual(['a.png', 'b.png'])
    expect($notifications.get()).toEqual([])
  })

  it('keeps the valid images and files when one item in the drop fails', async () => {
    previewUrl()

    const saveImageBuffer = vi.fn(async (_data: Uint8Array, ext: string, name?: string) => {
      if (name === 'broken.png') {
        throw new Error('Could not write image')
      }

      return `/tmp/good-${name || `image${ext}`}`
    })
    const stageFileForAttach = vi.fn(async () => '/staged/report.pdf')

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      writable: true,
      value: { saveImageBuffer, stageFileForAttach }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    const attached = await result.current.attachDroppedItems([
      { file: new File(['a'], 'good.png', { type: 'image/png' }), path: '' },
      { file: new File(['b'], 'broken.png', { type: 'image/png' }), path: '' },
      { file: new File(['pdf'], 'report.pdf', { type: 'application/pdf' }), path: '' }
    ])

    expect(attached).toBe(true)
    expect($composerAttachments.get().map(attachment => attachment.id)).toEqual([
      'image:/tmp/good-good.png',
      'file:/staged/report.pdf'
    ])
    expect($notifications.get()).toContainEqual(
      expect.objectContaining({ kind: 'warning', message: expect.stringContaining('broken.png') })
    )
  })

  it('keeps two pasted images with the same clipboard name as distinct attachments', async () => {
    previewUrl()

    let saved = 0
    const saveImageBuffer = vi.fn(async (_data: Uint8Array, ext: string, _name?: string) => {
      saved += 1

      return `/composer-images/image-${saved}${ext}`
    })

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      writable: true,
      value: { saveImageBuffer }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    const first = new File(['first'], 'image.png', { type: 'image/png' })
    const second = new File(['second'], 'image.png', { type: 'image/png' })

    await Promise.all([
      result.current.attachImageBlob(first),
      result.current.attachImageBlob(second)
    ])

    const attachments = $composerAttachments.get()

    expect(attachments.map(attachment => attachment.id)).toEqual([
      'image:/composer-images/image-1.png',
      'image:/composer-images/image-2.png'
    ])
    expect(new Set(attachments.map(attachment => attachment.occurrenceId)).size).toBe(2)
    expect(attachments.map(attachment => attachment.previewUrl)).toEqual([
      'blob:batch-preview-1',
      'blob:batch-preview-2'
    ])
  })
})

describe('pasting a clipboard with nothing to attach', () => {
  const paste = async (pathless: boolean | undefined, options?: { silent?: boolean }) => {
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        saveClipboardImage: async () => '',
        ...(pathless === undefined ? {} : { clipboardHoldsPathlessFile: async () => pathless })
      }
    })

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/w', requestGateway: vi.fn() })
    )

    await act(() => result.current.pasteClipboardImage(options))

    return $notifications.get().map(({ message }) => message)
  }

  afterEach(() => {
    cleanup()
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('says that a file copied over Remote Desktop cannot be pasted, for Ctrl+V (silent) and the menu', async () => {
    expect(await paste(true, { silent: true })).toEqual([expect.stringContaining('Remote Desktop')])
    clearNotifications()
    expect(await paste(true)).toEqual([expect.stringContaining('Remote Desktop')])
  })

  it('stays as it was for an empty clipboard, and where the host cannot tell', async () => {
    expect(await paste(false, { silent: true })).toEqual([])
    expect(await paste(undefined)).toEqual(['No image found in clipboard'])
  })
})
