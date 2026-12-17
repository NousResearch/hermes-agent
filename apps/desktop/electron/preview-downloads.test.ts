import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PreviewDownloadView } from './preview-download-types'
import type { PreviewDownloadDeps } from './preview-downloads'

type Handler = (event: { sender: { id: number } }, payload: unknown) => unknown

const roots: string[] = []

// IPC handlers register once per process, so each case loads a fresh module.
async function rig(downloadsRoot?: string) {
  vi.resetModules()
  const { installPreviewDownloadReview, PREVIEW_DOWNLOAD_DECIDE, PREVIEW_DOWNLOAD_FORGET, PREVIEW_DOWNLOAD_REVEAL } =
    await import('./preview-downloads')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'preview-downloads-'))
  roots.push(root)
  const downloads = downloadsRoot ?? path.join(root, 'Downloads')
  fs.mkdirSync(downloads, { recursive: true })
  const handlers = new Map<string, Handler>()
  const revealed: string[] = []
  const sent: PreviewDownloadView[] = []
  let destroyed = false
  let onDestroyed: (() => void) | null = null
  const host = {
    id: 7,
    isDestroyed: () => destroyed,
    once: (_name: string, listener: () => void) => (onDestroyed = listener),
    send: (_channel: string, view: PreviewDownloadView) => sent.push(view)
  }
  // The person closes the window hosting the browser.
  const closeWindow = () => {
    destroyed = true
    onDestroyed?.()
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
  const forget = (senderId: number, id: string) => handlers.get(PREVIEW_DOWNLOAD_FORGET)!({ sender: { id: senderId } }, { id })
  const settled = (id: string) =>
    vi.waitFor(() => expect(['saved', 'failed']).toContain(sent.filter(view => view.id === id).at(-1)?.state))

  return { closeWindow, decide, downloads, forget, reveal, revealed, sent, settled, staging: deps.stagingDir(), start }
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
    await r.settled(card.id)
    expect(r.sent.at(-1)).toMatchObject({ savedName: 'report (1).pdf', state: 'saved' })
    expect(fs.readFileSync(path.join(r.downloads, 'report.pdf'), 'utf8')).toBe('older report')
    expect(fs.readFileSync(path.join(r.downloads, 'report (1).pdf'), 'utf8')).toBe('PDF')
    expect(fs.existsSync(download.savePath())).toBe(false)

    expect(r.reveal(card.id)).toBe(true)
    expect(r.revealed).toEqual([path.join(r.downloads, 'report (1).pdf')])
    // A decided download cannot be decided again.
    expect(r.decide(7, card.id, 'discard')).toBe(false)

    // Dismissing the settled card forgets it in Electron too; only its own window may.
    expect(r.forget(99, card.id)).toBe(false)
    expect(r.forget(7, card.id)).toBe(true)
    expect(r.reveal(card.id)).toBe(false)
    expect(r.forget(7, card.id)).toBe(false)
  })

  // Real files on two Linux filesystems: staging under TMPDIR, Downloads on the tmpfs at /dev/shm.
  const shm = '/dev/shm'
  const crossDevice = fs.existsSync(shm) && fs.statSync(shm).dev !== fs.statSync(os.tmpdir()).dev

  it.skipIf(!crossDevice)('saves across filesystems without blocking and without overwriting', async () => {
    const downloads = fs.mkdtempSync(path.join(shm, 'hermes-preview-downloads-'))
    roots.push(downloads)
    const r = await rig(downloads)
    fs.writeFileSync(path.join(downloads, 'big.bin.pdf'), 'older')
    const body = 'x'.repeat(48 * 1024 * 1024)
    const card = (r.start('big.bin.pdf', 'application/pdf', ['https://example.com/big'], body), r.sent.at(-1)!)
    let ticks = 0
    const timer = setInterval(() => (ticks += 1), 0)

    expect(r.decide(7, card.id, 'save')).toBe(true)
    // The decision returns before the copy: the main process keeps serving other windows.
    const ticksAtDecision = ticks
    await r.settled(card.id)
    clearInterval(timer)

    expect(r.sent.at(-1)).toMatchObject({ savedName: 'big.bin (1).pdf', state: 'saved' })
    expect(ticks).toBeGreaterThan(ticksAtDecision)
    expect(fs.readFileSync(path.join(downloads, 'big.bin.pdf'), 'utf8')).toBe('older')
    expect(fs.statSync(path.join(downloads, 'big.bin (1).pdf')).size).toBe(body.length)
    expect(fs.readdirSync(r.staging)).toEqual([])
  })

  it.skipIf(!crossDevice)('finishes an approved cross-filesystem save after its window closes', async () => {
    const downloads = fs.mkdtempSync(path.join(shm, 'hermes-preview-downloads-'))
    roots.push(downloads)
    const r = await rig(downloads)
    fs.writeFileSync(path.join(downloads, 'big.pdf'), 'older')
    const body = 'x'.repeat(48 * 1024 * 1024)
    const approved = (r.start('big.pdf', 'application/pdf', ['https://example.com/big'], body), r.sent.at(-1)!)
    const undecided = r.start('later.pdf', 'application/pdf', ['https://example.com/later'], 'later')

    expect(r.decide(7, approved.id, 'save')).toBe(true)
    // Closed while the copy runs: the approved save completes, the unanswered card is discarded.
    r.closeWindow()
    expect(undecided.calls).toContain('cancel')
    const saved = path.join(downloads, 'big (1).pdf')
    await vi.waitFor(() => expect(fs.readdirSync(r.staging)).toEqual([]), { timeout: 10_000 })
    expect(fs.statSync(saved).size).toBe(body.length)
    expect(fs.readFileSync(path.join(downloads, 'big.pdf'), 'utf8')).toBe('older')
    expect(fs.readdirSync(downloads).sort()).toEqual(['big (1).pdf', 'big.pdf'])
    // Nothing is left for the closed window to act on.
    expect(r.reveal(approved.id)).toBe(false)

    // A placement that fails after the close still cleans up its staged bytes and partial copy.
    const locked = fs.mkdtempSync(path.join(shm, 'hermes-preview-locked-'))
    roots.push(locked)
    const failing = await rig(locked)
    const card = (failing.start('blocked.pdf', 'application/pdf', ['https://example.com/b'], body), failing.sent.at(-1)!)
    fs.chmodSync(locked, 0o500)
    expect(failing.decide(7, card.id, 'save')).toBe(true)
    failing.closeWindow()
    await vi.waitFor(() => expect(fs.readdirSync(failing.staging)).toEqual([]), { timeout: 10_000 })
    fs.chmodSync(locked, 0o700)
    expect(fs.readdirSync(locked)).toEqual([])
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
