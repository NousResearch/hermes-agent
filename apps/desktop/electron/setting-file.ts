/** The one writer for a setting main keeps as JSON under userData. */
import fs from 'node:fs'
import path from 'node:path'

function writeTarget(file: string): string {
  try {
    // A linked settings file stays a link; the real file is the one replaced.
    return fs.realpathSync(file)
  } catch {
    return file
  }
}

/**
 * Save a setting, or throw and leave the saved one as it was. Call it BEFORE
 * applying the new value, and let the error reach the renderer: that is what
 * shows the user the failure and the value still in force. Synchronous, so two
 * quick changes to one file cannot overlap.
 */
export function writeSettingFile(file: string, value: unknown): void {
  const target = writeTarget(file)
  const temp = `${target}.${process.pid}.tmp`

  try {
    fs.mkdirSync(path.dirname(target), { recursive: true })

    // Swapping a file in needs no write access to the one it replaces, so a read-only setting has to be refused here.
    if (fs.existsSync(target)) {
      fs.accessSync(target, fs.constants.W_OK)
    }

    fs.writeFileSync(temp, JSON.stringify(value, null, 2), { encoding: 'utf8', flush: true })
    fs.renameSync(temp, target)
  } catch (error) {
    try {
      fs.rmSync(temp, { force: true })
    } catch {
      // The failed write is the error worth reporting.
    }

    // Node's text ends in the temp path; name the settings file instead, short enough for a toast.
    const reason = String((error as Error).message).split(', ')[0]

    throw new Error(`Could not write ${path.basename(file)} (${reason})`, { cause: error })
  }
}

/**
 * Save a setting unless the file already says the same. Every window reports its settings while it loads,
 * and rewriting them each time makes the whole app wait for the disk.
 */
export function writeSettingFileIfChanged(file: string, value: unknown): void {
  try {
    if (fs.readFileSync(file, 'utf8') === JSON.stringify(value, null, 2)) {
      return
    }
  } catch {
    // Missing or unreadable: write it.
  }

  writeSettingFile(file, value)
}
