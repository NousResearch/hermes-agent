import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { compareBundleVersions } from './mac-applications-guard'
import { ephemeralMacBundleLocation } from './mac-bundle-location'
import { bundleStampVersion, readPayloadInstallStamp } from './stable-bundle-guard'

type ProvisionFs = Pick<
  typeof fs,
  'mkdirSync' | 'lstatSync' | 'readlinkSync' | 'statSync' | 'symlinkSync' | 'renameSync' | 'unlinkSync'
> &
  Partial<Pick<typeof fs, 'readFileSync'>>

function matchingBundleCliLinks(payloadRoot: string, binDir: string): string[] {
  let entries: fs.Dirent[]

  try {
    entries = fs.readdirSync(binDir, { withFileTypes: true })
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return []
    }

    throw error
  }

  const payloadBin: string = path.resolve(payloadRoot, 'bin')
  const links: string[] = []

  for (const entry of entries) {
    if (!entry.isSymbolicLink()) {
      continue
    }

    const link: string = path.join(binDir, entry.name)
    let destination: string

    try {
      destination = fs.readlinkSync(link)
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
        continue
      }

      throw error
    }

    if (
      path.isAbsolute(destination) &&
      path.dirname(destination) === payloadBin &&
      path.basename(destination) === entry.name
    ) {
      links.push(link)
    }
  }

  return links
}

/** True when any absolute, same-name managed symlink in `binDir` points into `payloadRoot/bin`. */
export function hasBundleCliLinks(payloadRoot: string, binDir: string): boolean {
  return matchingBundleCliLinks(payloadRoot, binDir).length > 0
}

/** Remove only the absolute, same-name links this bundle's provisioner creates. */
export function removeBundleCliLinks(payloadRoot: string, binDir: string): void {
  for (const link of matchingBundleCliLinks(payloadRoot, binDir)) {
    fs.unlinkSync(link)
  }
}

function resolves(io: ProvisionFs, link: string): boolean {
  try {
    io.statSync(link)

    return true
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code

    if (code !== 'ENOENT' && code !== 'ENOTDIR') {
      throw error
    }

    return false
  }
}

/**
 * A live link into another build beside the source's own (<store>/<build>/agent-payload) is superseded
 * unless both builds carry comparable stamps proving `source` is strictly older (upgrade-only guard).
 */
function supersededBuild(
  destination: string,
  source: string,
  io: ProvisionFs,
  log: (message: string) => void
): boolean {
  const build = (command: string): string => path.dirname(path.dirname(path.dirname(command)))

  if (build(destination) === build(source) || path.dirname(build(destination)) !== path.dirname(build(source))) {
    return false
  }

  const readText = (file: string, encoding: BufferEncoding): string =>
    (io.readFileSync ?? fs.readFileSync)(file, encoding)
  const existingStamp = readPayloadInstallStamp(path.dirname(path.dirname(destination)), readText)
  const sourceStamp = readPayloadInstallStamp(path.dirname(path.dirname(source)), readText)
  const existingVer = bundleStampVersion(existingStamp)
  const sourceVer = bundleStampVersion(sourceStamp)

  if (existingVer && sourceVer) {
    const cmp = compareBundleVersions(sourceVer, existingVer)

    if (cmp !== null && cmp < 0) {
      log(
        `[payload] refusing to downgrade CLI link (${sourceVer} < installed ${existingVer}); keeping ${destination}`
      )

      return false
    }
  }

  return true
}

/**
 * Whether to link the bundled CLI into ~/.local/bin. Judged on the payload the links point into, never on
 * the Applications move prompt: on macOS a translocated or read-only payload is skipped, since its links
 * dangle once macOS drops the copy or the volume ejects. Linux links as before; Windows never links.
 */
export function shouldProvisionBundledCliLinks(
  payloadRoot: string,
  log: (message: string) => void,
  platform: NodeJS.Platform = process.platform,
  access?: (file: string, mode: number) => void
): boolean {
  if (platform === 'win32') {
    return false
  }

  const location = platform === 'darwin' ? ephemeralMacBundleLocation(payloadRoot, access) : null

  if (location) {
    log(`[install] skipping ~/.local/bin CLI symlink provisioning while running from ${location}`)
  }

  return !location
}

function isOwnedBundledLinkTarget(destination: string, name: string): boolean {
  const bin = path.dirname(destination)

  return (
    path.isAbsolute(destination) &&
    path.basename(destination) === name &&
    path.basename(bin) === 'bin' &&
    path.basename(path.dirname(bin)) === 'agent-payload'
  )
}

/**
 * True when `provisionCliLinks` would replace an existing bundled CLI symlink pointing at a
 * different build (either a superseded live link or a dangling bundled link), or when
 * inspection fails with an error other than `ENOENT` (fail closed so callers still gate).
 */
export function wouldReplaceBundledCliLink(
  commands: Readonly<Record<string, string>>,
  binDir: string,
  io: ProvisionFs = fs
): boolean {
  for (const source of Object.values(commands)) {
    const name: string = path.basename(source)
    const target = path.join(binDir, name)

    try {
      const existing = io.lstatSync(target, { throwIfNoEntry: false })

      if (!existing?.isSymbolicLink()) {
        continue
      }

      const destination = io.readlinkSync(target)

      if (!isOwnedBundledLinkTarget(destination, name) || destination === source) {
        continue
      }

      if (!resolves(io, target) || supersededBuild(destination, source, io, () => undefined)) {
        return true
      }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
        continue
      }

      return true
    }
  }

  return false
}

export function provisionCliLinks(
  commands: Readonly<Record<string, string>>,
  binDir: string,
  log: (message: string) => void,
  io: ProvisionFs = fs
): void {
  try {
    io.mkdirSync(binDir, { recursive: true })
  } catch (error) {
    log(`[payload] CLI PATH provision skipped: ${String(error)}`)

    return
  }

  let linked = 0

  for (const source of Object.values(commands)) {
    // The map keys are backend entrypoint identities, not public shell names.
    const name: string = path.basename(source)
    const target = path.join(binDir, name)

    try {
      const existing = io.lstatSync(target, { throwIfNoEntry: false })

      if (!existing) {
        io.symlinkSync(source, target)
        linked += 1

        continue
      }

      if (!existing.isSymbolicLink()) {
        continue
      }

      const destination = io.readlinkSync(target)

      // Only bundled CLI links have this absolute destination shape.
      if (
        !isOwnedBundledLinkTarget(destination, name) ||
        (resolves(io, target) && !supersededBuild(destination, source, io, log))
      ) {
        continue
      }

      // Rename a staged link, never the payload command itself.
      const staged = `${target}.hermes-provision-${randomUUID()}`

      io.symlinkSync(source, staged)

      try {
        io.renameSync(staged, target)
      } catch (error) {
        try {
          io.unlinkSync(staged)
        } catch (cleanupError) {
          if ((cleanupError as NodeJS.ErrnoException).code !== 'ENOENT') {
            throw new AggregateError(
              [error, cleanupError],
              `${String(error)}; temporary link cleanup failed: ${String(cleanupError)}`
            )
          }
        }

        throw error
      }

      linked += 1
    } catch (error) {
      log(`[payload] CLI PATH provision skipped for ${target}: ${String(error)}`)
    }
  }

  if (linked > 0) {
    log(`[payload] linked ${linked} CLI trampoline(s) into ${binDir}`)
  }
}
