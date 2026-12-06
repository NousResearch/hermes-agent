// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { uploadComposerAttachment } from '.'

// Per-file copy, matching the convention of the other shards in this directory
// (preview-open.test.tsx, session-tile-actions.test.ts): the id the desktop
// holds is the *runtime* session id from session.create.
const RUNTIME_SESSION_ID = 'rt-abc123'

// Kept byte-identical to index.test.tsx: both specifiers are alias-based and
// this file sits in the same directory, so the mocks resolve to the same
// modules the parent suite mocks.
vi.mock('@/hermes', () => ({
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

describe('uploadComposerAttachment remote read failures', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('turns the raw 16MB IPC cap error into a friendly remote-gateway message', async () => {
    // electron/hardening.ts rejects the readFileDataUrl IPC with this exact
    // shape when a file exceeds the configured data-URL read cap.
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        readFileDataUrl: vi.fn(async () => {
          throw new Error('File preview failed: file is too large (20971520 bytes; limit 16777216 bytes).')
        })
      }
    })

    const requestGateway = vi.fn(async () => ({}) as never)

    await expect(
      uploadComposerAttachment(
        { id: 'file:big', kind: 'file', label: 'huge.csv', path: '/abs/huge.csv' },
        { remote: true, requestGateway, sessionId: RUNTIME_SESSION_ID }
      )
    ).rejects.toThrow(/huge\.csv.*16 MB/)

    // The cap is hit before any gateway round-trip.
    expect(requestGateway).not.toHaveBeenCalled()
  })
})

describe('uploadComposerAttachment image cache contract', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('always re-reads the image from disk, even when a stale previewUrl is cached', async () => {
    // attachImagePath drops `previewUrl` as soon as a thumbnail exists, so a
    // populated `previewUrl` here does not mean it holds full-resolution
    // bytes (#93324) — the upload must never trust it and must always read
    // the on-disk file for the bytes the model receives.
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,ZnJvbS1kaXNr')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'image.attach_bytes') {
        return { attached: true, path: '/gw/images/shot.png' } as never
      }

      return {} as never
    })

    const uploaded = await uploadComposerAttachment(
      {
        id: 'image:shot.png',
        kind: 'image',
        label: 'shot.png',
        path: '/local/shot.png',
        previewUrl: 'data:image/png;base64,c3RhbGUtY2FjaGVk'
      },
      { remote: true, requestGateway, sessionId: RUNTIME_SESSION_ID }
    )

    expect(readFileDataUrl).toHaveBeenCalledWith('/local/shot.png')
    expect(requestGateway).toHaveBeenCalledWith('image.attach_bytes', {
      content_base64: 'ZnJvbS1kaXNr',
      filename: 'shot.png',
      session_id: RUNTIME_SESSION_ID
    })
    expect(uploaded.path).toBe('/gw/images/shot.png')
  })
})

describe('uploadComposerAttachment local cross-platform staging', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('uses image.attach_bytes for a Windows image when the local backend cwd is POSIX', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:image/jpeg;base64,aGVsbG8=')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'image.attach_bytes') {
        return { attached: true, path: '/root/tmp/photo.jpg' } as never
      }

      return {} as never
    })

    const uploaded = await uploadComposerAttachment(
      {
        id: 'image:photo.jpg',
        kind: 'image',
        label: 'photo.jpg',
        path: 'C:\\Users\\alice\\Pictures\\photo.jpg'
      },
      {
        backendCwd: '/root',
        remote: false,
        requestGateway,
        sessionId: RUNTIME_SESSION_ID
      }
    )

    expect(readFileDataUrl).toHaveBeenCalledWith('C:\\Users\\alice\\Pictures\\photo.jpg')
    expect(requestGateway).toHaveBeenCalledWith('image.attach_bytes', {
      content_base64: 'aGVsbG8=',
      filename: 'photo.jpg',
      session_id: RUNTIME_SESSION_ID
    })
    expect(requestGateway).not.toHaveBeenCalledWith('image.attach', expect.anything())
    expect(uploaded.path).toBe('/root/tmp/photo.jpg')
  })
})

describe('uploadComposerAttachment pasted-content staging name', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('stages a large paste under its on-disk .txt basename, not the localized display label (#157667)', async () => {
    const pastePath = '/home/alice/.hermes/composer-pastes/pasted_content_2026-11-19_12-00-00-000_abc123.txt'
    const readFileDataUrl = vi.fn(async () => 'data:text/plain;base64,aGVsbG8=')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'file.attach') {
        return { attached: true, ref_text: '@file:pasted_content_2026-11-19_12-00-00-000_abc123.txt' } as never
      }

      return {} as never
    })

    const uploaded = await uploadComposerAttachment(
      {
        id: 'file:paste',
        kind: 'file',
        // Localized chip label: "Pasted content (23.7 KB)" in Chinese. The
        // gateway stages the file under `file.attach`'s `name`, so sending
        // this label stages an extension-less file the preview cannot resolve.
        label: '粘贴内容 (23.7 KB)',
        path: pastePath
      },
      { remote: true, requestGateway, sessionId: RUNTIME_SESSION_ID }
    )

    expect(requestGateway).toHaveBeenCalledWith('file.attach', {
      data_url: 'data:text/plain;base64,aGVsbG8=',
      name: 'pasted_content_2026-11-19_12-00-00-000_abc123.txt',
      path: pastePath,
      session_id: RUNTIME_SESSION_ID
    })
    // The display label is untouched: only the staged name changes.
    expect(uploaded.label).toBe('粘贴内容 (23.7 KB)')
  })

  it('stages a Windows paste path under its .txt basename (#157667)', async () => {
    // The bug was reported from a Windows 11 desktop, where the paste path
    // uses backslashes. Both the predicate and the basename split handle
    // them, but pin it so a regression on either side is caught.
    const pastePath = 'C:\\Users\\alice\\AppData\\Roaming\\Hermes\\composer-pastes\\pasted_content_2026-11-19_12-00-00-000_abc123.txt'
    const readFileDataUrl = vi.fn(async () => 'data:text/plain;base64,aGVsbG8=')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'file.attach') {
        return { attached: true, ref_text: '@file:pasted_content_2026-11-19_12-00-00-000_abc123.txt' } as never
      }

      return {} as never
    })

    await uploadComposerAttachment(
      { id: 'file:paste-win', kind: 'file', label: 'Pasted content (23.7 KB)', path: pastePath },
      { remote: true, requestGateway, sessionId: RUNTIME_SESSION_ID }
    )

    expect(requestGateway).toHaveBeenCalledWith('file.attach', {
      data_url: 'data:text/plain;base64,aGVsbG8=',
      name: 'pasted_content_2026-11-19_12-00-00-000_abc123.txt',
      path: pastePath,
      session_id: RUNTIME_SESSION_ID
    })
  })

  it('keeps staging a regular file under its label', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:application/pdf;base64,aGVsbG8=')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'file.attach') {
        return { attached: true, ref_text: '@file:Report.pdf' } as never
      }

      return {} as never
    })

    await uploadComposerAttachment(
      { id: 'file:report', kind: 'file', label: 'My Report (final).pdf', path: '/abs/Report.pdf' },
      { remote: true, requestGateway, sessionId: RUNTIME_SESSION_ID }
    )

    expect(requestGateway).toHaveBeenCalledWith('file.attach', {
      data_url: 'data:application/pdf;base64,aGVsbG8=',
      name: 'My Report (final).pdf',
      path: '/abs/Report.pdf',
      session_id: RUNTIME_SESSION_ID
    })
  })
})
