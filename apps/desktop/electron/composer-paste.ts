import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import type { IpcMain } from 'electron'

import { COMPOSER_PASTE_MAX_BYTES, composerBufferFromIpc, composerPasteTextFromIpc } from './hardening'
import { WIN_RESERVED_RE } from './plugin-files-guards'

export const COMPOSER_PASTES_DIRNAME = 'composer-pastes'

/**
 * Persist a large plain-text paste as a `.txt` file the composer can attach
 * as a chip instead of flooding the input. The renderer never chooses the
 * path: the file lands in a Desktop-managed directory with a generated name,
 * mirroring how `writeComposerImage` handles pasted images.
 *
 * `hermesHome` must be the HERMES_HOME root, not Electron's userData dir: the
 * backend admits `@file:` attachments outside the chat's cwd only from
 * `<HERMES_HOME>/composer-pastes` (agent/context_references.py::_resolve_path),
 * and on Linux/macOS userData is a different tree (#117149).
 */
export async function writeComposerPaste(hermesHome: string, text: string): Promise<string> {
  const dir = path.join(hermesHome, COMPOSER_PASTES_DIRNAME)
  await fs.promises.mkdir(dir, { recursive: true })
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').replace('T', '_').replace('Z', '')
  const random = crypto.randomBytes(3).toString('hex')
  const filePath = path.join(dir, `pasted_content_${stamp}_${random}.txt`)
  await fs.promises.writeFile(filePath, text, 'utf8')

  return filePath
}

const MAX_ATTACHMENT_NAME_BYTES = 200

function trimUtf8Bytes(text: string, maxBytes: number): string {
  if (Buffer.byteLength(text, 'utf8') <= maxBytes) {
    return text
  }

  let out = ''
  let used = 0
  for (const ch of text) {
    const n = Buffer.byteLength(ch, 'utf8')
    if (used + n > maxBytes) {
      break
    }

    out += ch
    used += n
  }

  return out
}

function capAttachmentFilename(name: string): string {
  if (Buffer.byteLength(name, 'utf8') <= MAX_ATTACHMENT_NAME_BYTES) {
    return name
  }

  const dot = name.lastIndexOf('.')
  const ext = dot > 0 ? name.slice(dot) : ''
  const keepExt = ext && Buffer.byteLength(ext, 'utf8') <= 32 ? ext : ''
  const stemBudget = Math.max(1, MAX_ATTACHMENT_NAME_BYTES - Buffer.byteLength(keepExt, 'utf8'))
  const stem = trimUtf8Bytes(keepExt ? name.slice(0, dot) : name, stemBudget).replace(/[. ]+$/, '') || 'attachment'

  return `${stem}${keepExt}`
}

/** A private directory per drop preserves the basename even when two files share it. */
export async function writeComposerAttachment(userData: string, data: Buffer, name: unknown): Promise<string> {
  const base = typeof name === 'string' ? path.win32.basename(name) : ''
  const leaf = base.replace(/[<>:"|?*\p{Cc}]/gu, '_').replace(/(?<![. ])[. ]+$/, '') || 'attachment'
  const guarded = WIN_RESERVED_RE.test(leaf.split('.', 1)[0]!.trimEnd()) ? `_${leaf}` : leaf
  const filename = capAttachmentFilename(guarded)
  const root = path.join(userData, 'composer-files')
  await fs.promises.mkdir(root, { recursive: true })
  const dir = await fs.promises.mkdtemp(path.join(root, 'drop-'))
  const filePath = path.join(dir, filename)

  try {
    await fs.promises.writeFile(filePath, data, { flag: 'wx', mode: 0o600 })
    return filePath
  } catch (error) {
    await fs.promises.rm(dir, { recursive: true, force: true })
    throw error
  }
}

export function registerComposerPasteIpc(ipcMain: Pick<IpcMain, 'handle'>, userData: string, hermesHome: string): void {
  ipcMain.handle('hermes:saveAttachmentBuffer', (_event, payload) => {
    const data = composerBufferFromIpc(payload?.data, COMPOSER_PASTE_MAX_BYTES)

    return writeComposerAttachment(userData, data, payload?.name)
  })

  ipcMain.handle('hermes:savePastedText', (_event, payload) =>
    writeComposerPaste(hermesHome, composerPasteTextFromIpc(payload?.text))
  )
}
