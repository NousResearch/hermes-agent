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
  /** Where the replaced version still is, null when it was removed, or absent when there was none. */
  previous?: string | null
  /** Which file that was when it was set aside: another can take its path while a long copy runs. */
  previousId?: string | null
}

interface AppImageRecord {
  /** The version to go back to, or null when it is gone: moved, deleted, or another file is at its path now. */
  wayBack: string | null
  /** Which file that was. */
  id: string | null
  /** The build that set the `replaced` files aside, and may delete them once it connects. */
  replacedBy: string | null
  /** `by` is the build that set that one aside; `replacedBy` can be a later one. */
  replaced: Array<{ file: string; id: string | null; by?: string | null }>
  /** Whether each file that started since has connected. */
  connected: Record<string, boolean>
}

/** The version to go back to while the running one has yet to connect. */
let previous: string | null = null

const recordPath = (userDataDir: string): string => path.join(userDataDir, 'previous-appimage.json')

/** Which file is at a path, or null when there is none or it cannot be told. */
export function fileId(file: string): string | null {
  try {
    const stat = fs.lstatSync(file)

    return stat.isFile() ? `${stat.ino}:${stat.size}:${stat.mtimeMs}` : null
  } catch {
    return null
  }
}

function readRecord(userDataDir: string): AppImageRecord {
  const none: AppImageRecord = { wayBack: null, id: null, replacedBy: null, replaced: [], connected: {} }

  try {
    const { file, ...record } = JSON.parse(fs.readFileSync(recordPath(userDataDir), 'utf8'))

    return { ...none, ...record, wayBack: record.id && record.id === fileId(file) ? file : null }
  } catch {
    return none
  }
}

/** False when it could not be written: the old record stays then. Without any, nothing is deleted. */
function writeRecord(userDataDir: string, { wayBack, ...record }: AppImageRecord): boolean {
  try {
    // Not in place: a full disk would take the record of the way back with it.
    const written = `${recordPath(userDataDir)}.tmp`
    fs.writeFileSync(written, JSON.stringify({ file: wayBack, ...record }))
    fs.renameSync(written, recordPath(userDataDir))

    return true
  } catch {
    return false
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

export interface RunningAppImage {
  userDataDir: string
  build: string | null
  running: string
}

/** A copy of an AppImage works or fails as that file did; a hard link or a rename is still the same file. */
export function copyAppImageStatus(userDataDir: string, from: string, to: string): void {
  const record = readRecord(userDataDir)
  const [fromId, toId] = [fileId(from), fileId(to)]

  if (fromId && toId && fromId in record.connected) {
    writeRecord(userDataDir, { ...record, connected: { ...record.connected, [toId]: record.connected[fromId] } })
  }
}

/** Whether `build` has to leave the version it replaces to go back to. */
function mustKeep(
  { wayBack, id, replacedBy, replaced, connected }: AppImageRecord,
  oldId: string,
  build: string | null
): boolean {
  if (!wayBack || !id || id === oldId) {
    return true
  }

  // One that never connected can go, as there is another.
  if (connected[oldId] === false) {
    return false
  }

  // So can one that may work, when this update set aside another that did connect: the in-app updater replaces
  // its own file first, then the installed one.
  const setAsideByThisUpdate = replacedBy === build && replaced.some(kept => kept.id === id && kept.by === build)

  return !(connected[id] && build && setAsideByThisUpdate)
}

/** Let `swap` put the running version in place of `old`, telling it whether to keep `old`. */
export function replaceAppImage(
  { userDataDir, build, running }: RunningAppImage,
  old: string,
  swap: (keep: boolean) => AppImageSwap
): AppImageSwap {
  const record = readRecord(userDataDir)
  const { wayBack, id, replacedBy, connected } = record
  const [oldId, runningId] = [fileId(old) ?? '', fileId(running) ?? '']
  const result = swap(mustKeep(record, oldId, build))

  // The swap can have copied either file. The new one counts as not connected from here on, so that a version
  // that crashes before it gets any further does too.
  const next = { ...connected, [fileId(result.activeAppImage) ?? '']: connected[runningId] ?? false }

  // Null when it could not be told at that time: by now another file can be there.
  const previousId =
    result.previousId === undefined && result.previous ? fileId(result.previous) : (result.previousId ?? null)

  if (previousId && oldId in connected) {
    next[previousId] = connected[oldId]
  }

  if (result.previous === undefined) {
    // There was nothing to replace, so whoever set the earlier ones aside still cleans them up.
    writeRecord(userDataDir, { ...record, connected: next })
  } else if (result.previous) {
    const replaced = [
      ...(replacedBy === build ? record.replaced : []),
      { file: result.previous, id: previousId, by: build }
    ]
    writeRecord(userDataDir, { wayBack: result.previous, id: previousId, replacedBy: build, replaced, connected: next })
  } else if (wayBack && id === runningId) {
    // The way back is the running file itself, installed again: follow it to where it is now.
    const active = result.activeAppImage
    writeRecord(userDataDir, { wayBack: active, id: fileId(active), replacedBy: null, replaced: [], connected: next })
  } else {
    // Removing the version it replaced makes this build the one that cleans up the earlier ones.
    writeRecord(userDataDir, { ...record, replacedBy: replacedBy && build, connected: next })
  }

  return result
}

/** The start-up checks passed. Returns what to do once a window has connected, which proves this version works. */
export function startAppImage(
  { userDataDir, build, running }: RunningAppImage,
  log: (message: string) => void
): () => void {
  const runningId = fileId(running)
  const record = readRecord(userDataDir)
  const isWayBack = record.wayBack !== null && record.id === runningId
  previous = isWayBack ? null : record.wayBack

  if (runningId && !isWayBack) {
    writeRecord(userDataDir, { ...record, connected: { [runningId]: false, ...record.connected } })
  }

  return () => connects({ userDataDir, build, running }, runningId, log)
}

function connects(
  { userDataDir, build, running }: RunningAppImage,
  runningId: string | null,
  log: (message: string) => void
): void {
  const record = readRecord(userDataDir)
  previous = null

  // Another file can be at its path by now.
  if (!runningId || runningId !== fileId(running)) {
    return
  }

  const connected = { ...record.connected, [runningId]: true }

  const recordConnected = (next: Partial<AppImageRecord>): void => {
    // A record that still says this version never connected would let the next update delete it. Any other is
    // worth keeping: it names the way back.
    if (!writeRecord(userDataDir, { ...record, ...next, connected }) && record.connected[runningId] === false) {
      try {
        fs.rmSync(recordPath(userDataDir), { force: true })
      } catch (error) {
        log(`[install] could not record that this version works: ${String(error)}`)
      }
    }
  }

  if (record.wayBack && record.id === runningId) {
    // Going back to a kept version leaves it kept, for the version that replaced it.
    recordConnected({})

    return
  }

  if (record.replacedBy && record.replacedBy === build) {
    for (const { file, id } of record.replaced) {
      if (id && id !== runningId && id === fileId(file)) {
        removeReplaced(file, log)
      }
    }
  }

  recordConnected({ wayBack: running, id: runningId, replacedBy: null, replaced: [] })
}

function removeReplaced(file: string, log: (message: string) => void): void {
  try {
    fs.rmSync(file, { force: true })
    log(`[install] this version opened; removed the previous AppImage ${file}`)
  } catch (error) {
    log(`[install] could not remove the previous AppImage ${file}: ${String(error)}`)
  }
}

/** The version to go back to when the running one cannot open. */
export function previousAppImage(): string | null {
  return previous
}
