/**
 * The AppImage an update replaced. It stays on disk until the new version's window has connected, so a
 * version that cannot start leaves a way back.
 *
 * `previous-appimage.json` is Hermes' only claim on that file: anything else with a similar name is left
 * alone. The record goes once its build has connected, so while there is one, no version since has
 * worked and its file is the one to go back to.
 */
import fs from 'node:fs'
import path from 'node:path'

interface KeptAppImage {
  /** The build that replaced it; only that build may delete it. */
  build: string
  file: string
  /** Which file it was: another one can turn up at the same path. */
  id: string
}

let pending: { file: string; record: string } | null = null

function recordPath(userDataDir: string): string {
  return path.join(userDataDir, 'previous-appimage.json')
}

function fileId(file: string): string | null {
  const stat = fs.lstatSync(file, { throwIfNoEntry: false })

  return stat?.isFile() ? `${stat.ino}:${stat.size}:${stat.mtimeMs}` : null
}

/**
 * `Hermes.AppImage` becomes `Hermes-previous.AppImage`, or `Hermes-previous-2.AppImage` when that is
 * taken. Never the path it had: that ends up empty or holds the new version, which is how a later
 * launch knows the swap was done.
 */
function previousAppImageName(appImage: string): string {
  const ext = /\.appimage$/i.exec(appImage)?.[0] ?? ''
  const base = appImage.slice(0, appImage.length - ext.length).replace(/-previous(-\d+)?$/, '')

  for (let count = 1; ; count++) {
    const name = `${base}-previous${count > 1 ? `-${count}` : ''}${ext}`

    if (name !== appImage && !fs.lstatSync(name, { throwIfNoEntry: false })) {
      return name
    }
  }
}

/** Hard-link `source` at `target`, or copy it where links are not possible. False when it is gone. */
export function linkOrCopyAppImage(source: string, target: string): boolean {
  try {
    fs.linkSync(source, target)

    return true
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code

    if (code === 'ENOENT') {
      return false
    }

    if (code !== 'EXDEV' && code !== 'EPERM' && code !== 'EMLINK' && code !== 'ENOTSUP' && code !== 'ENOSYS') {
      throw error
    }
  }

  fs.copyFileSync(source, target, fs.constants.COPYFILE_FICLONE)

  return true
}

/** Keep `file` under the name people can find it by, leaving it in place too when `leave` is set. */
export function setAsideAppImage(file: string, { original = file, leave = false } = {}): string {
  const target = previousAppImageName(original)

  if (leave) {
    linkOrCopyAppImage(file, target)
  } else {
    fs.renameSync(file, target)
  }

  return target
}

function readRecord(userDataDir: string): KeptAppImage | null {
  try {
    const kept = JSON.parse(fs.readFileSync(recordPath(userDataDir), 'utf8')) as KeptAppImage

    return path.isAbsolute(kept.file) && kept.id === fileId(kept.file) ? kept : null
  } catch {
    return null
  }
}

/** True while the version that last worked is kept in another file, so `file` holds one that never did. */
export function mayDiscardAppImage(userDataDir: string, file: string): boolean {
  const kept = readRecord(userDataDir)

  return kept !== null && kept.id !== fileId(file)
}

/**
 * Remember the `file` that `build` replaced, or without one hand an earlier record on to `build`.
 * On disk because the new version can restart, or be closed, before it ever connects.
 */
export function recordPreviousAppImage(userDataDir: string, build: string | null, file: string | null): void {
  try {
    const kept = file ? { file, id: fileId(file) } : readRecord(userDataDir)

    if (build && kept?.id) {
      fs.writeFileSync(recordPath(userDataDir), JSON.stringify({ build, file: kept.file, id: kept.id }))
    }
  } catch {
    // Without a record the old file simply stays.
  }
}

/** Pick up the file this `build` replaced, if it has not connected since. */
export function loadPreviousAppImage(userDataDir: string, build: string | null): void {
  const kept = readRecord(userDataDir)

  pending = kept && kept.build === build ? { file: kept.file, record: recordPath(userDataDir) } : null
}

export function previousAppImage(): string | null {
  return pending?.file ?? null
}

/** A window has connected: the replaced version is no longer needed. */
export function dropPreviousAppImage(log: (message: string) => void): void {
  if (!pending) {
    return
  }

  const { file, record } = pending
  pending = null

  // It may have been swapped for another file while Hermes was starting.
  if (!readRecord(path.dirname(record))) {
    return
  }

  try {
    fs.rmSync(file, { force: true })
    fs.rmSync(record, { force: true })
    log(`[install] this version opened; removed the previous AppImage ${file}`)
  } catch (error) {
    log(`[install] could not remove the previous AppImage ${file}: ${String(error)}`)
  }
}
