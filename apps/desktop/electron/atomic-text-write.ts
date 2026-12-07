/**
 * Replace a text file without ever leaving it empty or half-written.
 *
 * `fs.writeFile(target)` truncates first and writes second, so a save that
 * hits a full disk (ENOSPC), a quota, or a crash mid-write leaves the user's
 * file empty or cut short. Here the new text goes to a sibling temp file,
 * is fsynced, then renamed over the target: the target holds either the old
 * text or the new text, never neither. (Hermes' REST twin
 * `POST /api/fs/write-text` already saves this way via
 * `utils/files.py::atomic_write_text`.)
 *
 * `target` must already be the real path (callers resolve symlinks), so a
 * symlinked file keeps its link and the real file is the one replaced.
 */
import fs from 'node:fs'
import path from 'node:path'

// Windows refuses to rename onto a file another program holds open without
// delete sharing (Office, some editors, AV scanners): try a few times, then
// fall back to the old in-place write so those saves keep working.
const WINDOWS_CONTENDED = new Set(['EPERM', 'EACCES', 'EBUSY'])
const RENAME_ATTEMPTS = 5
const RENAME_RETRY_MS = 50

export interface AtomicTextWriteOptions {
  /** Permission bits for the result; defaults to the existing file's, or the umask default when new. */
  mode?: number
  /** Called with the temp path once it exists, before any byte is written; throw to abort. */
  checkTemp?: (tempPath: string) => Promise<void>
  platform?: NodeJS.Platform
}

const errorCode = (error: unknown) =>
  error && typeof error === 'object' && 'code' in error ? String((error as { code?: unknown }).code) : ''

// A fixed-size name: copying the target's basename in would overflow the
// 255-byte name limit for a long (but valid) file name and fail every save.
const tempPathFor = (target: string) =>
  path.join(path.dirname(target), `.hermes-save-${process.pid}-${Math.random().toString(36).slice(2, 10)}.tmp`)

async function renameOver(temp: string, target: string, text: string, platform: NodeJS.Platform) {
  for (let attempt = 1; ; attempt += 1) {
    try {
      await fs.promises.rename(temp, target)

      return
    } catch (error) {
      if (platform !== 'win32' || !WINDOWS_CONTENDED.has(errorCode(error))) {
        throw error
      }

      if (attempt >= RENAME_ATTEMPTS) {
        // Free the temp's space first so the in-place write has room for it.
        await fs.promises.rm(temp, { force: true })
        await fs.promises.writeFile(target, text, 'utf8')

        return
      }

      await new Promise(resolve => setTimeout(resolve, RENAME_RETRY_MS * attempt))
    }
  }
}

export async function writeTextFileAtomic(target: string, text: string, options: AtomicTextWriteOptions = {}) {
  let mode = options.mode

  if (mode === undefined) {
    try {
      mode = (await fs.promises.stat(target)).mode & 0o7777
    } catch (error) {
      if (errorCode(error) !== 'ENOENT') {
        throw error
      }
    }
  }

  const temp = tempPathFor(target)
  const handle = await fs.promises.open(temp, 'wx', 0o600)
  let published = false

  try {
    try {
      await options.checkTemp?.(temp)
      await handle.writeFile(text, 'utf8')
      // Through the open handle, never by path: a temp name swapped for a link
      // after the check must not hand these bits to some other file. A new file
      // gets what a plain write would have given it (0666 minus umask).
      await handle.chmod(mode ?? 0o666 & ~process.umask())
      await handle.sync()
    } finally {
      await handle.close()
    }

    await renameOver(temp, target, text, options.platform ?? process.platform)
    published = true
  } finally {
    if (!published) {
      await fs.promises.rm(temp, { force: true }).catch(() => undefined)
    }
  }
}

// Linux and macOS give up on a link chain after 40 / 32 hops (ELOOP).
const MAX_LINK_HOPS = 40

/** The real path a save should replace: a symlink's final target, or `filePath`
 *  when nothing is there yet. A dangling link resolves to the file it names, so
 *  the save creates that file (as a plain write would) instead of replacing the
 *  link itself with a regular file. */
export async function realSaveTarget(filePath: string, hops = 0): Promise<string> {
  try {
    return await fs.promises.realpath(filePath)
  } catch (error) {
    if (errorCode(error) !== 'ENOENT') {
      throw error
    }
  }

  const link = await fs.promises.lstat(filePath).catch(() => null)

  if (!link?.isSymbolicLink()) {
    return filePath
  }

  if (hops >= MAX_LINK_HOPS) {
    throw Object.assign(new Error(`Too many symbolic links: ${filePath}`), { code: 'ELOOP' })
  }

  const named = path.resolve(path.dirname(filePath), await fs.promises.readlink(filePath))

  return realSaveTarget(named, hops + 1)
}
