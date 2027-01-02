import fs from 'node:fs/promises'
import { setTimeout as sleep } from 'node:timers/promises'

// An antivirus scanner inspects every freshly written exe and can keep it mapped for seconds.
// Windows then refuses to truncate the file with ERROR_USER_MAPPED_FILE, which Node reports as
// UNKNOWN; an open handle gives EBUSY, EPERM or EACCES, and an exclusive one refuses reads too.
// A refused open leaves the file intact.
const heldCodes = new Set(['UNKNOWN', 'EBUSY', 'EPERM', 'EACCES'])
const retryDelays = [100, 200, 400, 800, 1600, ...Array(14).fill(2000)] // ~31s in all

export async function retryHeldOpen(file, operation, wait = sleep) {
  for (const [attempt, delay] of [...retryDelays, undefined].entries()) {
    try {
      return await operation()
    } catch (error) {
      // Any failure past the open (a full disk, an I/O error) never clears by waiting.
      if (delay === undefined || error?.syscall !== 'open' || !heldCodes.has(error.code)) throw error
      if (attempt === 0) console.warn(`[held-exe] ${file} is held (${error.code}); retrying`)
      await wait(delay)
    }
  }
}

export const readFile = file => retryHeldOpen(file, () => fs.readFile(file))
export const writeFile = (file, data) => retryHeldOpen(file, () => fs.writeFile(file, data))
