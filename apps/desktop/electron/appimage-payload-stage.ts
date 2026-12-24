/**
 * Unpack a downloaded update while this version keeps running, so Restart to update only has to switch
 * to it. Best effort: the update's own first launch unpacks whatever is not ready.
 */
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createInterface } from 'node:readline'

import {
  collectStalePayloadCopies,
  gatewayUnitDirs,
  type PayloadCopyHost,
  payloadCopyPlan,
  preparePayloadCopy,
  releasePayloadCopy,
  servedFromFuse
} from './appimage-payload'
import type { InstallStamp } from './install-stamp'

const MOUNT_TIMEOUT_MS = 15_000

// The runtime keeps the mount until it is told to stop. Reading stdin ties that to this process: its end
// of the pipe closes on unmount and also when it dies. Without its own stdout the shell leaves the
// runtime as the only writer, so a failed mount ends the stream instead of leaving it silent.
const MOUNT_SCRIPT = '"$0" --appimage-mount & mount=$!; exec >&-; read -r _; kill "$mount"; wait "$mount"'

async function mountAppImage(appimage: string): Promise<{ dir: string; unmount: () => Promise<void> }> {
  const child = spawn('nice', ['-n', '19', '/bin/sh', '-c', MOUNT_SCRIPT, appimage], {
    stdio: ['pipe', 'pipe', 'ignore']
  })

  // Ending the pipe of a runtime that is already gone must not surface as an uncaught error.
  child.stdin.on('error', () => undefined)

  const closed = new Promise<void>(resolve => {
    child.once('error', () => resolve())
    child.once('close', () => resolve())
  })

  const unmount = (): Promise<void> => {
    child.stdin.end()

    return closed
  }

  const giveUp = setTimeout(unmount, MOUNT_TIMEOUT_MS)
  const first = await createInterface({ input: child.stdout })[Symbol.asyncIterator]().next()
  clearTimeout(giveUp)

  if (first.done) {
    await unmount()
    throw new Error(`${appimage} could not be mounted`)
  }

  return { dir: first.value, unmount }
}

export interface PayloadStageHost extends Pick<PayloadCopyHost, 'log' | 'freeBytes'> {
  env?: NodeJS.ProcessEnv
  home?: string
  resourcesPath?: string
  readMountinfo?: () => Promise<string>
}

async function unpackUpdate(appimage: string, host: PayloadStageHost): Promise<void> {
  const { env = process.env, home = os.homedir(), log } = host
  const readMountinfo = host.readMountinfo ?? (() => fs.promises.readFile('/proc/self/mountinfo', 'utf8'))

  // Started without FUSE, the update will be too, and then it runs its payload in place.
  if (!servedFromFuse(host.resourcesPath ?? process.resourcesPath, await readMountinfo())) {
    return
  }

  const { dir, unmount } = await mountAppImage(appimage)

  try {
    const resourcesPath = path.join(dir, 'resources')
    const stamp = JSON.parse(
      await fs.promises.readFile(path.join(resourcesPath, 'install-stamp.json'), 'utf8')
    ) as InstallStamp

    const plan =
      stamp.payload === 'bundled'
        ? payloadCopyPlan(
            { env: { ...env, APPIMAGE: appimage }, home, resourcesPath, stamp, log },
            await readMountinfo()
          )
        : null

    if (!plan) {
      return
    }

    const copy: PayloadCopyHost = {
      plan,
      binDir: path.join(home, '.local', 'bin'),
      serviceUnitDirs: gatewayUnitDirs(env, home),
      log,
      freeBytes: host.freeBytes,
      staged: true,
      background: true
    }

    const build = await preparePayloadCopy(copy)

    if (build) {
      releasePayloadCopy(build)
      await collectStalePayloadCopies(copy, true)
    }
  } finally {
    await unmount()
  }
}

export async function stageDownloadedPayload(appimage: string, host: PayloadStageHost): Promise<void> {
  try {
    await unpackUpdate(appimage, host)
  } catch (error) {
    host.log(`[payload] could not unpack the update ahead of its restart: ${String(error)}`)
  }
}
