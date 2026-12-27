/**
 * Which AppImage last worked, so an update that cannot start leaves a way back to it.
 *
 * `previous-appimage.json` names the file whose window last connected. An update that replaces that file
 * sets it aside instead of deleting it, until the new version connects too. Hermes deletes no other file
 * it kept: without a matching record, a file is not Hermes' to remove.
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

interface WorkingAppImage {
  file: string
  /** Which file it was: another one can turn up at the same path. */
  id: string
  /** The build that replaced it and may delete it, or null while it is in its own place. */
  replacedBy: string | null
}

/** The version that last worked, while the running one has yet to connect. */
let wayBack: string | null = null

const recordPath = (userDataDir: string): string => path.join(userDataDir, 'previous-appimage.json')

function fileId(file: string): string | null {
  const stat = fs.lstatSync(file, { throwIfNoEntry: false })

  return stat?.isFile() ? `${stat.ino}:${stat.size}:${stat.mtimeMs}` : null
}

function readRecord(userDataDir: string): WorkingAppImage | null {
  try {
    const record = JSON.parse(fs.readFileSync(recordPath(userDataDir), 'utf8')) as WorkingAppImage

    return record.id && record.id === fileId(record.file) ? record : null
  } catch {
    return null
  }
}

function writeRecord(userDataDir: string, file: string, replacedBy: string | null): void {
  try {
    fs.writeFileSync(recordPath(userDataDir), JSON.stringify({ file, id: fileId(file), replacedBy }))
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

/** Let `swap` put the running version in place of `old`, keeping `old` only if it is the one that last worked. */
export function replaceAppImage(
  { userDataDir, build, running }: RunningAppImage,
  old: string,
  swap: (keep: boolean) => AppImageSwap
): AppImageSwap {
  const record = readRecord(userDataDir)
  const runningWorked = record?.id === fileId(running)
  // With no record yet, the version in use until now is the one that worked.
  const result = swap(!record || record.id === fileId(old))

  if (runningWorked) {
    // Going back to a kept version and installing it again: the record follows the file.
    writeRecord(userDataDir, result.activeAppImage, null)
  } else if (result.previous) {
    writeRecord(userDataDir, result.previous, build)
  } else if (record?.replacedBy) {
    writeRecord(userDataDir, record.file, build)
  }

  return result
}

/** The start-up checks passed. Returns what to do once a window has connected, which proves this version works. */
export function startAppImage({ userDataDir, build, running }: RunningAppImage, log: (message: string) => void): () => void {
  const id = fileId(running)
  const lastWorked = readRecord(userDataDir)
  wayBack = lastWorked && lastWorked.id !== id ? lastWorked.file : null

  return () => {
    const record = readRecord(userDataDir)
    wayBack = null

    // The file can have been replaced since, and going back to a kept version leaves it kept.
    if (!id || id !== fileId(running) || record?.id === id) {
      return
    }

    if (record?.replacedBy && record.replacedBy === build) {
      try {
        fs.rmSync(record.file, { force: true })
        log(`[install] this version opened; removed the previous AppImage ${record.file}`)
      } catch (error) {
        log(`[install] could not remove the previous AppImage ${record.file}: ${String(error)}`)
      }
    }

    writeRecord(userDataDir, running, null)
  }
}

/** The version that last worked, to go back to when the running one cannot open. */
export function previousAppImage(): string | null {
  return wayBack
}
