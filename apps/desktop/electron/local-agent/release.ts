/** Where the agent for a release is published (scripts/releases/local_agent.py). */
import fs from 'node:fs'
import path from 'node:path'

import { load } from 'js-yaml'
import { gt as semverGt, parse as semverParse } from 'semver'

import feedContract from '../../update-feed.cjs'
import { isCanaryTag, releaseTagVersion } from '../feature-flags'
import { isNewerSameBaseCanary } from '../updater/canary-version'
import { channelPublicBase } from '../updater/channel-protocol'
import { DEFAULT_CHANNEL_PUBLIC_BASE } from '../updater/channel-release-tag'

import type { LocalAgentError } from './types'

export class LocalAgentFailure extends Error {
  constructor(
    readonly code: LocalAgentError,
    message: string
  ) {
    super(message)
  }
}

export interface AgentRelease {
  tag: string
  version: string
  commit: string
  url: string
  size: number
  sha256: string
  unpackedSize: number
}

export interface AgentTarget {
  platform: string
  arch: string
}

const LOOKUP_TIMEOUT_MS = 15_000

/** The feed this app was built with. Windows registers its feed with the system, so a build may not name it. */
function bakedFeed(resourcesPath: string, platform: string): string {
  if (platform === 'win32') {
    const descriptor = path.join(resourcesPath, 'Update.appinstaller')
    const text = fs.existsSync(descriptor) ? fs.readFileSync(descriptor, 'utf8') : ''

    return /<AppInstaller\b[^>]*\sUri="([^"]+)"/.exec(text)?.[1] ?? `${DEFAULT_CHANNEL_PUBLIC_BASE}/releases/win32/`
  }

  const config = load(fs.readFileSync(path.join(resourcesPath, 'app-update.yml'), 'utf8')) as { url?: unknown }

  return typeof config?.url === 'string' ? config.url : ''
}

/** The release origin behind the feed this app updates from, or null when the build has none. */
export function releaseOrigin(
  override: string,
  resourcesPath: string,
  platform: string = process.platform
): null | string {
  try {
    if (override) {
      return channelPublicBase(override)
    }

    const url = bakedFeed(resourcesPath, platform)
    const at = url.indexOf(`/releases/${platform}/`)

    return at > 0 ? channelPublicBase(url.slice(0, at)) : null
  } catch {
    return null
  }
}

/** The release of a canary or stable version; null for any other build. */
export function tagForVersion(version: string): null | string {
  const match = /^(\d+\.\d+\.\d+)(?:\+canary\.(\d{8}T\d{6}Z))?$/.exec(version)
  const tag = match ? `${match[2] ? `canary.${match[2]}-` : ''}v${match[1]}` : ''

  return releaseTagVersion(tag) === version ? tag : null
}

export function isNewerRelease(candidate: string, than: string): boolean {
  const [next, current] = [semverParse(candidate), semverParse(than)]

  return Boolean(next && current && (semverGt(next, current) || isNewerSameBaseCanary(current, next)))
}

const isText = (value: unknown, shape: RegExp): value is string => typeof value === 'string' && shape.test(value)

/** A stable release's files stay under the attempt that built them, `rc.N-<tag>`. */
const holdsRelease = (archive: unknown, tag: string) =>
  archive === tag || (isText(archive, /^rc\.[1-9]\d*-/) && archive.slice(archive.indexOf('-') + 1) === tag)

const isSize = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) > 0

export function parseAgentRelease(
  raw: unknown,
  tag: string,
  { platform, arch }: AgentTarget,
  origin: string
): AgentRelease {
  const value = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const { commit, file, sha256, size, unpackedSize, version } = value
  const archive = value.archive ?? tag

  if (
    value.schema !== 1 ||
    value.tag !== tag ||
    (value.platform ?? 'linux') !== platform ||
    value.arch !== arch ||
    !holdsRelease(archive, tag) ||
    version !== releaseTagVersion(tag) ||
    !isText(file, /^[\w.+-]+\.tar\.zst$/) ||
    !isText(commit, /^[a-f0-9]{40}$/) ||
    !isText(sha256, /^[a-f0-9]{64}$/) ||
    !isSize(size) ||
    !isSize(unpackedSize)
  ) {
    throw new LocalAgentFailure('verify', `The agent manifest of ${tag} is not valid`)
  }

  const url = `${origin}/releases/tag/${archive}/${file}`

  return { tag, version: version as string, commit, url, size, sha256, unpackedSize }
}

async function fetchText(url: string): Promise<null | string> {
  let response: Response

  try {
    response = await fetch(url, { redirect: 'error', signal: AbortSignal.timeout(LOOKUP_TIMEOUT_MS) })

    if (response.status === 404) {
      await response.body?.cancel()

      return null
    }

    if (response.ok) {
      return await response.text()
    }
  } catch (error) {
    throw new LocalAgentFailure('network', `Could not reach ${url}: ${String(error)}`)
  }

  throw new LocalAgentFailure('network', `${url} answered ${response.status}`)
}

function parsed(text: string, parse: (text: string) => unknown): Record<string, unknown> | null {
  try {
    return parse(text) as Record<string, unknown> | null
  } catch {
    return null
  }
}

export async function fetchAgentRelease(
  origin: string,
  tag: string,
  target: AgentTarget
): Promise<AgentRelease | null> {
  const text = await fetchText(`${origin}/releases/tag/${tag}/hermes-agent-${target.platform}-${target.arch}.json`)

  return text === null ? null : parseAgentRelease(parsed(text, JSON.parse), tag, target, origin)
}

/** The release full Desktop's users on `tag`'s channel get now. Linux is admitted on its own, and only its feed says so. */
export async function currentReleaseTag(origin: string, tag: string, target: AgentTarget): Promise<null | string> {
  const channel = isCanaryTag(tag) ? 'canary' : 'stable'
  const feed = feedContract.linuxFeed(channel, target.arch)
  const linux = target.platform === 'linux'
  const pointer = linux ? `${feed.directory}/${feed.fileName}` : `releases/${channel}/release-candidates.json`
  const text = await fetchText(`${origin}/${pointer}`)
  const found = text === null ? null : parsed(text, linux ? load : JSON.parse)
  const current = linux ? tagForVersion(String(found?.version)) : found?.tag

  return typeof current === 'string' && releaseTagVersion(current) && isCanaryTag(current) === isCanaryTag(tag)
    ? current
    : null
}

/** The agent of this app's own release, else the current one: old canaries are deleted, and Light can
 *  be published before the full build of the same release. */
export async function findAgentRelease(origin: string, tag: string, target: AgentTarget): Promise<AgentRelease | null> {
  const own = await fetchAgentRelease(origin, tag, target)

  if (own) {
    return own
  }

  const current = await currentReleaseTag(origin, tag, target)

  return current && current !== tag ? fetchAgentRelease(origin, current, target) : null
}
