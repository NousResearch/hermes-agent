import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PreviewDownloadView } from './preview-download-types'
import type { PreviewDownloadDeps } from './preview-downloads'

type Handler = (event: { sender: { id: number } }, payload: unknown) => unknown

const roots: string[] = []

// IPC handlers register once per process, so each case loads a fresh module.
async function rig() {
  vi.resetModules()
  const { installPreviewDownloadReview, PREVIEW_DOWNLOAD_DECIDE, PREVIEW_DOWNLOAD_REVEAL } = await import('./preview-downloads')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'preview-downloads-'))
  roots.push(root)
  const downloads = path.join(root, 'Downloads')
  fs.mkdirSync(downloads)
  const handlers = new Map<string, Handler>()
  const revealed: string[] = []
  const sent: PreviewDownloadView[] = []
  const host = {
    id: 7,
    isDestroyed: () => false,
    once: () => undefined,
    send: (_channel: string, view: PreviewDownloadView) => sent.push(view)
  }
  let willDownload: ((event: { preventDefault: () => void }, item: unknown, guest: unknown) => void) | null = null
  const session = { on: (_name: string, listener: typeof willDownload) => (willDownload = listener) }
  const deps: PreviewDownloadDeps = {
    downloadsDir: () => downloads,
    stagingDir: () => path.join(root, 'staging'),
    reveal: filePath => revealed.push(filePath),
    registerHandler: (channel, handler) => handlers.set(channel, handler as Handler)
  }
  installPreviewDownloadReview(session as never, deps)

  // A Chromium download as Electron hands it over: bytes land at the save path while running.
  function start(filename: string, mimeType: string, urlChain: string[], body: string) {
    let savePath = ''
    let done: ((event: unknown, state: string) => void) | null = null
    const calls: string[] = []
    const item = {
      cancel: () => {
        calls.push('cancel')
        fs.rmSync(savePath, { force: true })
        done?.(null, 'cancelled')
      },
      getFilename: () => filename,
      getMimeType: () => mimeType,
      getTotalBytes: () => body.length,
      getURL: () => urlChain.at(-1),
      getURLChain: () => urlChain,
      once: (_name: string, listener: typeof done) => (done = listener),
      pause: () => calls.push('pause'),
      resume: () => {
        calls.push('resume')
        fs.writeFileSync(savePath, body)
        done?.(null, 'completed')
      },
      setSavePath: (target: string) => {
        savePath = target
        calls.push('setSavePath')
      }
    }
    willDownload!({ preventDefault: () => calls.push('preventDefault') }, item, { hostWebContents: host, id: 3 })

    return { calls, savePath: () => savePath }
  }

  const decide = (senderId: number, id: string, action: string) =>
    handlers.get(PREVIEW_DOWNLOAD_DECIDE)!({ sender: { id: senderId } }, { action, id })

  const reveal = (id: string) => handlers.get(PREVIEW_DOWNLOAD_REVEAL)!({ sender: { id: 7 } }, { id })

  return { decide, downloads, reveal, revealed, sent, start }
}

afterEach(() => {
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { force: true, recursive: true })
  }
})

describe('installPreviewDownloadReview', () => {
  it('holds a redirected download until its window saves it, then places it without overwriting', async () => {
    const r = await rig()
    fs.writeFileSync(path.join(r.downloads, 'report.pdf'), 'older report')
    const download = r.start('report.pdf', 'application/pdf', ['https://example.com/go', 'https://files.example.net/r.pdf'], 'PDF')

    expect(download.calls).toEqual(['setSavePath', 'pause'])
    expect(download.savePath().startsWith(r.downloads)).toBe(false)
    const card = r.sent.at(-1)!
    expect(card).toMatchObject({
      active: false,
      filename: 'report.pdf',
      redirectedFrom: 'example.com',
      sourceHost: 'files.example.net',
      state: 'review'
    })
    expect(fs.readdirSync(r.downloads)).toEqual(['report.pdf'])

    // Another window cannot approve it.
    expect(r.decide(99, card.id, 'save')).toBe(false)
    expect(download.calls).not.toContain('resume')

    expect(r.decide(7, card.id, 'save')).toBe(true)
    expect(r.sent.at(-1)).toMatchObject({ savedName: 'report (1).pdf', state: 'saved' })
    expect(fs.readFileSync(path.join(r.downloads, 'report.pdf'), 'utf8')).toBe('older report')
    expect(fs.readFileSync(path.join(r.downloads, 'report (1).pdf'), 'utf8')).toBe('PDF')
    expect(fs.existsSync(download.savePath())).toBe(false)

    expect(r.reveal(card.id)).toBe(true)
    expect(r.revealed).toEqual([path.join(r.downloads, 'report (1).pdf')])
    // A decided download cannot be decided again.
    expect(r.decide(7, card.id, 'discard')).toBe(false)
  })

  it('flags a file that can run code and discards it without anything reaching Downloads', async () => {
    const r = await rig()
    const download = r.start('setup.exe', 'application/x-msdownload', ['https://example.com/setup.exe'], 'MZ')
    const card = r.sent.at(-1)!

    expect(card).toMatchObject({ active: true, redirectedFrom: null, sourceHost: 'example.com', state: 'review' })
    expect(r.start('blob', 'application/octet-stream', ['https://example.com/x'], 'x').calls).toEqual([
      'setSavePath',
      'pause'
    ])
    expect(r.sent.at(-1)!.active).toBe(true)

    expect(r.decide(7, card.id, 'discard')).toBe(true)
    expect(download.calls).toContain('cancel')
    expect(r.sent.find(view => view.id === card.id && view.state === 'discarded')).toBeTruthy()
    expect(r.reveal(card.id)).toBe(false)
    expect(fs.readdirSync(r.downloads)).toEqual([])
  })
})
