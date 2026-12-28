/**
 * macOS 27 unloads the installer job (ShipIt) of an app that quits, about a second after it exits, and launchd
 * kills it at most 60 s later. ShipIt copies and verifies the whole bundle only after the quit: 90 s and more for
 * ours, so the old version came back. Here the slow part runs while Hermes is still open and the swap is one
 * atomic exchange. ShipIt then finds its staged update gone, skips the install and only reopens the app.
 */
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)
// Squirrel's housekeeping also removes `update.*` folders that hold no staged update.
const REPLACED_PREFIX = 'update.replaced-'

export interface MacBundleHost {
  /** The running .app. */
  bundlePath: string
  /** e.g. `27.2.1`. */
  systemVersion: string
  log: (message: string) => void
  home?: string
}

export interface MacBundleSwap {
  /** True: the new bundle is in place. False: nothing changed, ShipIt installs it as before. */
  commit: () => Promise<boolean>
}

async function run(file: string, args: string[]): Promise<string> {
  const { stdout, stderr } = await execFileAsync(file, args, { timeout: 600_000, maxBuffer: 16 * 1024 * 1024 })

  return stdout + stderr
}

async function shipItLabel(host: MacBundleHost): Promise<string> {
  const plist = path.join(host.bundlePath, 'Contents', 'Info.plist')
  const id = await run('/usr/bin/plutil', ['-extract', 'CFBundleIdentifier', 'raw', '-o', '-', plist])

  return `${id.trim()}.ShipIt`
}

const shipItCaches = (host: MacBundleHost, label: string): string =>
  path.join(host.home ?? os.homedir(), 'Library', 'Caches', label)

/** renamex_np(RENAME_SWAP): both paths exist at every moment. Node has no binding; osascript ships with macOS. */
const EXCHANGE = `
ObjC.bindFunction('renamex_np', ['int', ['char *', 'char *', 'unsigned int']])
function run([a, b]) { if ($.renamex_np(a, b, 2) !== 0) throw new Error('renamex_np refused') }
`

/** Exit status, not a timeout or a missing tool. */
const toolAnswered = (error: unknown): boolean => typeof (error as { code?: unknown }).code === 'number'

class InvalidUpdateError extends Error {
  constructor() {
    super('The downloaded update did not pass its signature check. Hermes was not changed. Try the update again.')
  }
}

/**
 * Verify the update Squirrel staged against the running app's own signing requirement, the check ShipIt makes.
 * Null keeps Squirrel's installer: older macOS, a folder that needs an admin password, another volume, or a
 * quarantined copy. Throws when the update fails its signature check; nothing has been stopped or replaced then.
 */
export async function prepareMacBundleSwap(host: MacBundleHost): Promise<MacBundleSwap | null> {
  if (Number.parseInt(host.systemVersion, 10) < 27) {
    return null
  }

  try {
    const caches = await fs.promises.realpath(shipItCaches(host, await shipItLabel(host)))
    const request = JSON.parse(await fs.promises.readFile(path.join(caches, 'ShipItState.plist'), 'utf8'))
    const staged = await fs.promises.realpath(fileURLToPath(request.updateBundleURL))
    const target = await fs.promises.realpath(host.bundlePath)

    if ((await fs.promises.realpath(fileURLToPath(request.targetBundleURL))) !== target) {
      throw new Error('the staged update is for another app')
    }

    if (!staged.startsWith(caches + path.sep)) {
      throw new Error('the staged update is outside the update folder')
    }

    await fs.promises.access(path.dirname(target), fs.constants.W_OK)

    if ((await fs.promises.stat(staged)).dev !== (await fs.promises.stat(target)).dev) {
      throw new Error('the staged update is on another volume')
    }

    const requirement = /^(?:# )?designated => (.+)$/m.exec(await run('/usr/bin/codesign', ['-d', '-r-', target]))?.[1]

    if (!requirement) {
      throw new Error('the running app has no signing requirement')
    }

    if ((await run('/usr/bin/xattr', [staged])).includes('com.apple.quarantine')) {
      throw new Error('the staged update is quarantined')
    }

    try {
      await run('/usr/bin/codesign', ['--verify', '--deep', '--strict', `-R=${requirement}`, staged])
    } catch (error) {
      if (toolAnswered(error)) {
        host.log(`[updates] rejected the staged update: ${String(error)}`)
        // The waiting ShipIt must not find it either. Deleting takes long and can fail halfway; the next start does it.
        await park(caches, staged).catch(failure => host.log(`[updates] could not set it aside: ${String(failure)}`))

        throw new InvalidUpdateError()
      }

      throw error
    }

    return { commit: () => swapBundles(host, caches, staged, target) }
  } catch (error) {
    if (error instanceof InvalidUpdateError) {
      throw error
    }

    host.log(`[updates] leaving the install to ShipIt: ${String(error)}`)

    return null
  }
}

/** Move the staged copy where ShipIt does not look and removeReplacedMacBundles does. */
async function park(caches: string, staged: string): Promise<string> {
  const parked = path.join(await fs.promises.mkdtemp(path.join(caches, REPLACED_PREFIX)), path.basename(staged))
  await fs.promises.rename(staged, parked)

  return parked
}

async function swapBundles(host: MacBundleHost, caches: string, staged: string, target: string): Promise<boolean> {
  // Out of ShipIt's reach first: after the exchange this path holds the old version, which it would install.
  const parked = await park(caches, staged)
  const { ino } = await fs.promises.stat(parked)
  let refusal: unknown

  try {
    await run('/usr/bin/osascript', ['-l', 'JavaScript', '-e', EXCHANGE, parked, target])
  } catch (error) {
    refusal = error
  }

  // The disk decides, not the tool's exit status.
  if ((await fs.promises.stat(target)).ino !== ino) {
    await fs.promises.rename(parked, staged)
    host.log(`[updates] leaving the install to ShipIt: ${String(refusal)}`)

    return false
  }

  // A ShipIt killed halfway through an earlier install left a note to put that older version back.
  await deleteShipItNote(host, 'SQRLInstallerOwnedBundle')

  return true
}

async function deleteShipItNote(host: MacBundleHost, key: string): Promise<void> {
  try {
    await run('/usr/bin/defaults', ['-currentHost', 'delete', await shipItLabel(host), key])
  } catch {
    // Nothing recorded: `defaults delete` fails on a missing key.
  }
}

/** Delete the versions earlier updates replaced. Call at startup: a running app still reads its own old bundle. */
export async function removeReplacedMacBundles(host: MacBundleHost): Promise<void> {
  try {
    const caches = shipItCaches(host, await shipItLabel(host))
    const replaced = (await fs.promises.readdir(caches)).filter(name => name.startsWith(REPLACED_PREFIX))
    await Promise.all(replaced.map(name => fs.promises.rm(path.join(caches, name), { recursive: true, force: true })))
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {
      host.log(`[updates] could not remove the previous version: ${String(error)}`)
    }
  }
}

/**
 * ShipIt counts its starts across updates and gives up on the fourth, so an update killed three times spent
 * the user's next click on reopening the old version. The count bounds launchd's respawns of one install; a
 * newly verified update the user asked for starts at zero.
 */
export const resetShipItAttempts = (host: MacBundleHost): Promise<void> =>
  deleteShipItNote(host, 'SQRLShipItInstallationAttempts')
