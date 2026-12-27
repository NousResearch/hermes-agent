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
  /** Others the same update replaced, to delete along with it. */
  others?: Array<{ file: string; id: string | null }>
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
    const { id, connected, ...kept } = JSON.parse(fs.readFileSync(recordPath(userDataDir), 'utf8'))

    return { wayBack: id && id === fileId(kept.file) ? kept : null, id, connected: connected ?? {} }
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

/** A copy of an AppImage works or fails as that file did; a hard link or a rename is still the same file. */
export function copyAppImageStatus(userDataDir: string, from: string, to: string): void {
  const { wayBack, connected } = readRecord(userDataDir)
  const [fromId, toId] = [fileId(from), fileId(to)]

  if (fromId && toId && fromId in connected) {
    writeRecord(userDataDir, wayBack, { ...connected, [toId]: connected[fromId] })
  }
}

/** Whether `build` has to leave the version it replaces to go back to. */
function mustKeep({ wayBack, id, connected }: AppImageRecord, oldId: string, build: string | null): boolean {
  if (!wayBack || id === oldId) {
    return true
  }

  // One that never connected can go, as there is another.
  if (connected[oldId] === false) {
    return false
  }

  // So can one that may work, when this update set aside another that did connect: the in-app updater replaces
  // its own file first, then the installed one.
  return !(connected[id ?? ''] === true && wayBack.replacedBy === build)
}

/** Let `swap` put the running version in place of `old`, telling it whether to keep `old`. */
export function replaceAppImage(
  { userDataDir, build, running }: RunningAppImage,
  old: string,
  swap: (keep: boolean) => AppImageSwap
): AppImageSwap {
  const record = readRecord(userDataDir)
  const { wayBack, id, connected } = record
  const [oldId, runningId] = [fileId(old) ?? '', fileId(running) ?? '']
  // Going back to a kept version and installing it again: it works already, and the record follows the file.
  const again = wayBack !== null && id === runningId && connected[runningId]
  const result = swap(!again && mustKeep(record, oldId, build))

  // The swap can have copied either file. The new one counts as not connected from here on, so that a version
  // that crashes before it gets any further does too.
  const next = { ...connected, [fileId(result.activeAppImage) ?? '']: connected[runningId] ?? false }

  if (result.previous && oldId in connected) {
    next[fileId(result.previous) ?? ''] = connected[oldId]
  }

  if (again) {
    writeRecord(userDataDir, { file: result.activeAppImage, replacedBy: null }, next)
  } else if (result.previous) {
    const others = wayBack && wayBack.replacedBy === build ? [{ file: wayBack.file, id }, ...(wayBack.others ?? [])] : []
    writeRecord(userDataDir, { file: result.previous, replacedBy: build, others }, next)
  } else {
    writeRecord(userDataDir, wayBack?.replacedBy ? { ...wayBack, replacedBy: build } : wayBack, next)
  }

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

function removeReplaced({ file, id }: { file: string; id: string | null }, log: (message: string) => void): void {
  if (!id || id !== fileId(file)) {
    return
  }

  try {
    fs.rmSync(file, { force: true })
    log(`[install] this version opened; removed the previous AppImage ${file}`)
  } catch (error) {
    log(`[install] could not remove the previous AppImage ${file}: ${String(error)}`)
  }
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
    for (const old of [{ file: wayBack.file, id }, ...(wayBack.others ?? [])]) {
      if (old.id !== runningId) {
        removeReplaced(old, log)
      }
    }
  }

  writeRecord(userDataDir, { file: running, replacedBy: null }, nowConnected)
}

/** The version to go back to when the running one cannot open. */
export function previousAppImage(): string | null {
  return previous
}
