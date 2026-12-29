/**
 * Unpack a downloaded update while this version keeps running, so Restart to update only has to switch
 * to it. Best effort: the update's own first launch unpacks whatever is not ready.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createInterface } from 'node:readline'

import {
  collectStalePayloadCopies,
  gatewayUnitDirs,
  payloadCopiesRoot,
  type PayloadCopyHost,
  payloadCopyPlan,
  preparePayloadCopy,
  releasePayloadCopy,
  servedFromFuse
} from './appimage-payload'
import { spawnTiedRuntime } from './appimage-runtime'
import type { InstallStamp } from './install-stamp'

const MOUNT_TIMEOUT_MS = 15_000

async function mountAppImage(appimage: string): Promise<{ dir: string; unmount: () => Promise<void> }> {
  const child = spawnTiedRuntime(appimage, ['--appimage-mount'])
  child.stderr.resume()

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

  const shared = {
    binDir: path.join(home, '.local', 'bin'),
    serviceUnitDirs: gatewayUnitDirs(env, home),
    log,
    preserveCliLinked: true,
    background: true
  }

  // First, so an update this one replaces is gone even if this one cannot be unpacked.
  const root = payloadCopiesRoot(env, home)
  await fs.promises.mkdir(root, { recursive: true })
  await collectStalePayloadCopies({ ...shared, plan: { appimage, source: '', root, key: '' } }, false)

  // Started without FUSE, the update will be too, and then it runs its payload in place.
  if (!servedFromFuse(host.resourcesPath ?? process.resourcesPath, await readMountinfo())) {
    log('[payload] not unpacking the update ahead of its restart: Hermes was started without FUSE')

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

    const build = await preparePayloadCopy({ ...shared, plan, freeBytes: host.freeBytes, staged: true })

    if (build) {
      releasePayloadCopy(build)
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
