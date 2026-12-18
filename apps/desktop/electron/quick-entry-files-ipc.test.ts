import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const handlers = new Map<string, (event: unknown, value: unknown) => unknown>()

vi.mock('electron', () => ({
  ipcMain: { handle: (channel: string, fn: (event: unknown, value: unknown) => unknown) => handlers.set(channel, fn) }
}))

const { parseQuickEntrySubmit } = await import('./quick-entry')
const { installQuickEntryFiles } = await import('./quick-entry-files-ipc')
const { QUICK_ENTRY_MAX_FILES } = await import('./quick-entry-files')

function quickWindow(id: number) {
  const mainFrame = {}
  const webContents = { id, mainFrame, on: () => webContents, once: () => webContents }

  return { visible: true, webContents }
}

describe('Quick Entry file staging over IPC', () => {
  let dir = ''

  beforeEach(() => {
    handlers.clear()
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'quick-handles-'))
  })

  afterEach(() => fs.rmSync(dir, { force: true, recursive: true }))

  it('frees the handles of an accepted send even though the window hid on success', async () => {
    const win = quickWindow(7)
    const files = installQuickEntryFiles(sender => win.visible && (sender as unknown) === win.webContents)
    files.bind(win as never)
    const invoke = (name: string, value: unknown, sender: unknown = win.webContents) =>
      handlers.get(`hermes:quick-entry:${name}`)!(
        { sender, senderFrame: (sender as typeof win.webContents).mainFrame },
        value
      )

    const file = (name: string) => {
      const full = path.join(dir, name)
      fs.writeFileSync(full, name)

      return full
    }

    const sent = await Promise.all([file('a.pdf'), file('b.pdf')].map(f => invoke('stage-file', f)))
    const ids = sent.map(staged => (staged as { id: string }).id)
    const request = await parseQuickEntrySubmit(
      { fileAttachments: ids, target: 'current', text: 'summarize' },
      async () => null,
      claimed => files.claim(7, claimed)
    )
    expect(request).toMatchObject({ files: [{ label: 'a.pdf' }, { label: 'b.pdf' }] })

    // Accepted: main hides the window first, then the renderer's submit-ok
    // releases what it sent. Another renderer cannot release these handles.
    win.visible = false
    await invoke('release-file', ids[0], { id: 99, mainFrame: {} })
    expect(await files.claim(7, ids)).toMatchObject({ files: expect.any(Array) })
    await Promise.all(ids.map(id => invoke('release-file', id)))
    expect(await files.claim(7, ids)).toEqual({ expired: true })

    win.visible = true
    const next = Array.from({ length: QUICK_ENTRY_MAX_FILES }, (_, i) => file(`${String(i + 1).padStart(2, '0')}.pdf`))
    const staged = await Promise.all(next.map(f => invoke('stage-file', f)))
    expect(staged.filter(Boolean)).toHaveLength(QUICK_ENTRY_MAX_FILES)
  })
})
