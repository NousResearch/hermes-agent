/**
 * Which AppImage last worked, so an update that cannot start leaves a way back to it.
 *
 * `previous-appimage.json` names the file whose window last connected. An update sets the file it replaces
 * aside instead of deleting it, until the new version connects too. Only a file that started and never
 * connected is deleted right away: a version from before this record leaves no trace of having worked.
 */
import fs from 'node:fs'
import path from 'node:path'

export interface AppImageSwap {
  activeAppImage: string
  /** The new AppImage now sits at the old one's path. */
  replaced: boolean
  /** Where the replaced version still is, when it was kept. */
  previous?: string | null
}

interface KeptAppImage {
  file: string
  /** The build that replaced it and may delete it, or null while it is in its own place. */
  replacedBy: string | null
}

interface AppImageRecord {
  /** The version to go back to, or null when it is gone: moved, deleted, or another file is at its path now. */
  wayBack: KeptAppImage | null
  /** Which file that was. */
  id: string | null
  /** Whether each file that started since has connected. */
  connected: Record<string, boolean>
}

/** The version to go back to while the running one has yet to connect. */
let previous: string | null = null

const recordPath = (userDataDir: string): string => path.join(userDataDir, 'previous-appimage.json')

function fileId(file: string): string | null {
  const stat = fs.lstatSync(file, { throwIfNoEntry: false })

  return stat?.isFile() ? `${stat.ino}:${stat.size}:${stat.mtimeMs}` : null
}

function readRecord(userDataDir: string): AppImageRecord {
  try {
    const { file, id, replacedBy, connected } = JSON.parse(fs.readFileSync(recordPath(userDataDir), 'utf8'))

    return { wayBack: id && id === fileId(file) ? { file, replacedBy } : null, id, connected: connected ?? {} }
  } catch {
    return { wayBack: null, id: null, connected: {} }
  }
}

function writeRecord(userDataDir: string, kept: KeptAppImage | null, connected: AppImageRecord['connected']): void {
  try {
    const id = kept && fileId(kept.file)
    fs.writeFileSync(recordPath(userDataDir), JSON.stringify({ ...kept, id, connected }))
  } catch {
    // Without a record nothing is deleted.
  }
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

interface RunningAppImage {
  userDataDir: string
  build: string | null
  running: string
}

/** Let `swap` put the running version in place of `old`, telling it whether to keep `old`. */
export function replaceAppImage(
  { userDataDir, build, running }: RunningAppImage,
  old: string,
  swap: (keep: boolean) => AppImageSwap
): AppImageSwap {
  const { wayBack, id, connected } = readRecord(userDataDir)
  const worked = wayBack && connected[id ?? ''] !== false ? wayBack : null

  if (worked && id === fileId(running)) {
    // Going back to a kept version and installing it again: it works already, and the record follows the file.
    const result = swap(false)
    writeRecord(userDataDir, { file: result.activeAppImage, replacedBy: null }, connected)

    return result
  }

  // The old version can go when there is a better one to go back to: this update set that aside already
  // (the in-app updater replaces its own file first, then the installed one), or the old one never connected.
  const result = swap(!worked || (worked.replacedBy !== build && connected[fileId(old) ?? ''] !== false))

  const activeId = fileId(result.activeAppImage)
  const nextWayBack = result.previous ? { file: result.previous } : wayBack?.replacedBy ? wayBack : null
  writeRecord(
    userDataDir,
    nextWayBack ? { ...nextWayBack, replacedBy: build } : wayBack,
    // Noted here already: a version that crashes before it gets any further has not connected either.
    activeId ? { [activeId]: false, ...connected } : connected
  )

  return result
}

/** The start-up checks passed. Returns what to do once a window has connected, which proves this version works. */
export function startAppImage({ userDataDir, build, running }: RunningAppImage, log: (message: string) => void): () => void {
  const runningId = fileId(running)
  const { wayBack, id, connected } = readRecord(userDataDir)
  previous = wayBack && id !== runningId ? wayBack.file : null

  if (runningId && !(wayBack && id === runningId)) {
    writeRecord(userDataDir, wayBack, { [runningId]: false, ...connected })
  }

  return () => connects({ userDataDir, build, running }, runningId, log)
}

function connects({ userDataDir, build, running }: RunningAppImage, runningId: string | null, log: (message: string) => void): void {
  const { wayBack, id, connected } = readRecord(userDataDir)
  previous = null

  // Another file can be at its path by now.
  if (!runningId || runningId !== fileId(running)) {
    return
  }

  const nowConnected = { ...connected, [runningId]: true }

  if (wayBack && id === runningId) {
    // Going back to a kept version leaves it kept, for the version that replaced it.
    writeRecord(userDataDir, wayBack, nowConnected)

    return
  }

  if (wayBack?.replacedBy && wayBack.replacedBy === build) {
    try {
      fs.rmSync(wayBack.file, { force: true })
      log(`[install] this version opened; removed the previous AppImage ${wayBack.file}`)
    } catch (error) {
      log(`[install] could not remove the previous AppImage ${wayBack.file}: ${String(error)}`)
    }
  }

  writeRecord(userDataDir, { file: running, replacedBy: null }, nowConnected)
}

/** The version to go back to when the running one cannot open. */
export function previousAppImage(): string | null {
  return previous
}
