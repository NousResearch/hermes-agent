/**
 * Replace a text file without leaving it empty or half-written on a full disk.
 *
 * `fs.writeFile(target)` truncates first and writes second, so a save that
 * hits a full disk (ENOSPC) or a quota mid-write leaves the user's file empty
 * or cut short. Here the new text is first staged in an owner-only sibling
 * temp file and fsynced: when the disk cannot hold it, the save fails before
 * the real file is touched. An existing file is then rewritten IN PLACE (same
 * inode), so its hard links, ACLs, extended attributes, owner and mode stay as
 * a plain write left them: the bytes past the old end are written first (the
 * only ones needing new blocks; on failure the file is cut back to its old
 * text), then the old bytes are overwritten. If that second step fails, the
 * staged copy is kept and named in the error. This is not crash-atomic (an
 * atomic rename is what drops ACLs, xattrs and hard links); a crash mid-write
 * leaves the staged copy beside the file. A file that does not exist yet is
 * created by renaming the staged copy into place.
 *
 * `target` must already be the real path (callers resolve symlinks), so a
 * symlinked file keeps its link and the real file is the one written.
 */
import fs from 'node:fs'
import path from 'node:path'

export interface SafeTextWriteOptions {
  /** Permission bits for a NEW file; defaults to the umask default. */
  mode?: number
  /** Called with the temp path once it exists, before any byte is written; throw to abort. */
  checkTemp?: (tempPath: string) => Promise<void>
  /** An already identity-checked handle on `target`, opened for update without truncation. It is written in
   *  place instead of reopening `target` by name; the caller keeps ownership and closes it. */
  handle?: fs.promises.FileHandle
}

const errorCode = (error: unknown) =>
  error && typeof error === 'object' && 'code' in error ? String((error as { code?: unknown }).code) : ''

// A fixed-size name: copying the target's basename in would overflow the
// 255-byte name limit for a long (but valid) file name and fail every save.
const tempPathFor = (target: string) =>
  path.join(path.dirname(target), `.hermes-save-${process.pid}-${Math.random().toString(36).slice(2, 10)}.tmp`)

// Owner-only (0600) unless it becomes a NEW file (`publishMode`): a copy with
// the target's mode bits but not its ACL would let a user the ACL denies read
// the text mid-save.
async function stageCopy(temp: string, text: string, publishMode: null | number, checkTemp?: SafeTextWriteOptions['checkTemp']) {
  const handle = await fs.promises.open(temp, 'wx', 0o600)

  try {
    await checkTemp?.(temp)
    await handle.writeFile(text, 'utf8')

    // Through the open handle, never by path: a temp name swapped for a link
    // after the check must not hand these bits to some other file.
    if (publishMode !== null) {
      await handle.chmod(publishMode)
    }

    await handle.sync()
  } finally {
    await handle.close()
  }
}

async function writeRange(handle: fs.promises.FileHandle, bytes: Buffer, start: number, end: number) {
  for (let offset = start; offset < end; ) {
    offset += (await handle.write(bytes, offset, end - offset, offset)).bytesWritten
  }
}

/** The in-place write ran out after touching the old text; `recoveryPath`
 *  holds the full new text (owner-only), left for the user to recover from. */
export class SaveInterruptedError extends Error {
  readonly code: string
  readonly recoveryPath: string

  constructor(target: string, recoveryPath: string, cause: unknown) {
    super(`Saving ${target} was interrupted; the full text is kept in ${recoveryPath}`, { cause })
    this.code = errorCode(cause)
    this.recoveryPath = recoveryPath
  }
}

// Grow first: the bytes past the old end are the only ones that need new
// blocks, so a full disk fails there and the file is cut back to its old text.
// Then overwrite the old bytes, cut the tail, fsync; the file is never empty.
async function rewriteInPlace(handle: fs.promises.FileHandle, bytes: Buffer, target: string, temp: string) {
  const oldSize = (await handle.stat()).size

  if (bytes.length > oldSize) {
    try {
      await writeRange(handle, bytes, oldSize, bytes.length)
    } catch (error) {
      await handle.truncate(oldSize)

      throw error
    }
  }

  try {
    await writeRange(handle, bytes, 0, Math.min(oldSize, bytes.length))
    await handle.truncate(bytes.length)
    await handle.sync()
  } catch (error) {
    throw new SaveInterruptedError(target, temp, error)
  }
}

export async function writeTextFileSafe(target: string, text: string, options: SafeTextWriteOptions = {}) {
  const existing = options.handle
    ? true
    : await fs.promises.stat(target).then( // NOSONAR -- target already resolved/validated by the fs-ipc handler (resolveRequestedPathForIpc)
        () => true,
        error => {
          if (errorCode(error) !== 'ENOENT') {
            throw error
          }

          return false
        }
      )

  const temp = tempPathFor(target)
  let keepTemp = false

  try {
    // A full disk fails here, before the real file is touched.
    await stageCopy(temp, text, existing ? null : (options.mode ?? 0o666 & ~process.umask()), options.checkTemp)

    if (!existing) {
      // Nothing to keep yet: the staged copy becomes the new file.
      await fs.promises.rename(temp, target)
      keepTemp = true

      return
    }

    // Reopening without O_TRUNC: a file another program holds without write
    // sharing (Windows) refuses here and keeps its old text.
    const handle = options.handle ?? (await fs.promises.open(target, 'r+'))

    try {
      await rewriteInPlace(handle, Buffer.from(text, 'utf8'), target, temp)
    } catch (error) {
      keepTemp = error instanceof SaveInterruptedError

      throw error
    } finally {
      if (!options.handle) {
        await handle.close()
      }
    }
  } finally {
    if (!keepTemp) {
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
