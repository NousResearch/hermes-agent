import fs from 'node:fs'
import path from 'node:path'

export const DEFAULT_PROJECT_DIR_CONFIG_FILENAME = 'project-dir.json'

/**
 * Atomically persist the user's default project directory preference.
 *
 * Writes JSON to a unique sibling temp file in the same directory, fsyncs it,
 * and renames it over `target`. On any error the temp file is removed (best
 * effort) and the error is re-thrown so callers never silently report success
 * or corrupt the previous config file.
 */
export function writeDefaultProjectDirFile(target: string, dir: null | string): void {
  const payload = dir ? JSON.stringify({ dir: path.resolve(dir) }, null, 2) : JSON.stringify({}, null, 2)
  const dirPath = path.dirname(target)
  const tmp = path.join(
    dirPath,
    `.${path.basename(target)}.${process.pid}.${Math.random().toString(36).slice(2, 10)}.tmp`
  )

  fs.mkdirSync(dirPath, { recursive: true })

  let fd: null | number = null

  try {
    fd = fs.openSync(tmp, 'wx')
    fs.writeFileSync(fd, payload, 'utf8')
    fs.fsyncSync(fd)
    fs.closeSync(fd)
    fd = null
    fs.renameSync(tmp, target)
  } catch (error) {
    if (fd !== null) {
      try {
        fs.closeSync(fd)
      } catch {
        // Preserve the original error.
      }
    }

    try {
      fs.rmSync(tmp, { force: true })
    } catch {
      // Preserve the original error.
    }

    throw error
  }
}
