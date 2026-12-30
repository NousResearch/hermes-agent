import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

export const COMPOSER_PASTES_DIRNAME = 'composer-pastes'

/**
 * Write a pasted file only this account can read: a paste can hold anything, credentials included. An
 * existing folder is closed too, which covers files older versions left readable in it.
 */
export async function writePrivateComposerFile(dir: string, name: string, data: string | Uint8Array): Promise<string> {
  await fs.promises.mkdir(dir, { recursive: true, mode: 0o700 })
  await fs.promises.chmod(dir, 0o700).catch(() => {})
  const filePath = path.join(dir, name)
  await fs.promises.writeFile(filePath, data, { mode: 0o600 })

  return filePath
}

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
 *
 * A home with a `.managed` marker (NixOS) is shared with the service account the
 * gateway runs as, which has to read the paste, so files there keep the default modes.
 */
export async function writeComposerPaste(hermesHome: string, text: string): Promise<string> {
  const dir = path.join(hermesHome, COMPOSER_PASTES_DIRNAME)
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').replace('T', '_').replace('Z', '')
  const random = crypto.randomBytes(3).toString('hex')
  const name = `pasted_content_${stamp}_${random}.txt`

  if (!fs.existsSync(path.join(hermesHome, '.managed'))) {
    return writePrivateComposerFile(dir, name, text)
  }

  const filePath = path.join(dir, name)
  await fs.promises.mkdir(dir, { recursive: true })
  await fs.promises.writeFile(filePath, text, 'utf8')

  return filePath
}
