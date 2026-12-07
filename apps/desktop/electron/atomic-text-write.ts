/**
 * Replace a text file without leaving it empty or half-written on a full disk.
 *
 * `fs.writeFile(target)` truncates first and writes second, so a save that
 * hits a full disk (ENOSPC) or a quota mid-write leaves the user's file empty
 * or cut short. Here the new text is first staged in a sibling temp file and
 * fsynced: when the disk cannot hold it, the save fails before the real file
 * is touched. An existing file is then rewritten IN PLACE (same inode), so its
 * hard links, ACLs, extended attributes, owner and mode stay exactly as a plain
 * write left them; only if that in-place write itself fails does the staged
 * copy get renamed over the target, so the file holds the full new text
 * (as a new inode) rather than a cut-off one. A file that does not exist yet
 * is created by renaming the staged copy into place.
 *
 * `target` must already be the real path (callers resolve symlinks), so a
 * symlinked file keeps its link and the real file is the one written.
 */
import fs from 'node:fs'
import path from 'node:path'

export interface SafeTextWriteOptions {
  /** Permission bits for a NEW file (or the fallback copy); defaults to the existing file's, or the umask default. */
  mode?: number
  /** Called with the temp path once it exists (and again before the fallback rename); throw to abort. */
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

async function stageCopy(temp: string, text: string, mode: number, checkTemp?: SafeTextWriteOptions['checkTemp']) {
  const handle = await fs.promises.open(temp, 'wx', 0o600)

  try {
    await checkTemp?.(temp)
    await handle.writeFile(text, 'utf8')
    // Through the open handle, never by path: a temp name swapped for a link
    // after the check must not hand these bits to some other file.
    await handle.chmod(mode)
    await handle.sync()
  } finally {
    await handle.close()
  }
}

// Overwrite from offset 0 and only then cut the tail, so the file is never
// empty at any point of the write.
async function rewriteInPlace(handle: fs.promises.FileHandle, text: string) {
  const bytes = Buffer.from(text, 'utf8')
  let offset = 0

  while (offset < bytes.length) {
    const { bytesWritten } = await handle.write(bytes, offset, bytes.length - offset, offset)
    offset += bytesWritten
  }

  await handle.truncate(bytes.length)
  await handle.sync()
}

export async function writeTextFileSafe(target: string, text: string, options: SafeTextWriteOptions = {}) {
  const existing = options.handle
    ? await options.handle.stat()
    : await fs.promises.stat(target).catch(error => {
        if (errorCode(error) !== 'ENOENT') {
          throw error
        }

        return null
      })

  const mode = options.mode ?? (existing ? existing.mode & 0o7777 : 0o666 & ~process.umask())
  const temp = tempPathFor(target)
  let published = false

  try {
    // A full disk fails here, before the real file is touched.
    await stageCopy(temp, text, mode, options.checkTemp)

    if (!existing) {
      await fs.promises.rename(temp, target)
      published = true

      return
    }

    // Reopening without O_TRUNC: a file another program holds without write
    // sharing (Windows) refuses here and keeps its old text.
    const handle = options.handle ?? (await fs.promises.open(target, 'r+'))

    try {
      await rewriteInPlace(handle, text)
    } catch (error) {
      // The real file may now be cut off mid-text: publish the staged full copy
      // over it (a new inode, so links/ACLs detach, but the new text is whole).
      await options.checkTemp?.(temp)
      await fs.promises.rename(temp, target).catch(() => {
        throw error
      })
      published = true
    } finally {
      if (!options.handle) {
        await handle.close()
      }
    }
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
