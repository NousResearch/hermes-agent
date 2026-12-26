import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

const FIRST_DATE = Date.UTC(2001, 0, 1) / 1000
// Two-second steps, the finest a plain zip date holds. This many end in 2018.
const DATE_STEPS = 2 ** 28

function contentDate(content) {
  return FIRST_DATE + (createHash('sha256').update(content).digest().readUInt32BE(0) % DATE_STEPS) * 2
}

/**
 * Date everything inside an app: each file by its contents, folders and links alike.
 *
 * A zip stores each file's date beside its data, so a build that dates 125,000
 * files "now" changes most blocks of the update zip, and a differential update
 * downloads files that did not change. The date must still move when a file
 * does: Python's bytecode cache and several plugin caches compare only date and
 * size, so one date for everything would leave them reading old code.
 *
 * The app folder keeps its own date: electron-builder skips making a zip when
 * one newer than that folder is already there.
 */
export function setContentDates(appPath) {
  for (const entry of fs.readdirSync(appPath, { withFileTypes: true })) {
    const entryPath = path.join(appPath, entry.name)
    if (entry.isDirectory()) {
      setContentDates(entryPath)
      fs.utimesSync(entryPath, FIRST_DATE, FIRST_DATE)
    } else if (entry.isFile()) {
      const date = contentDate(fs.readFileSync(entryPath))
      fs.utimesSync(entryPath, date, date)
    } else if (entry.isSymbolicLink()) {
      fs.lutimesSync(entryPath, FIRST_DATE, FIRST_DATE)
    }
  }
}
