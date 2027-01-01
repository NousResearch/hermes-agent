/** Where the agent for a release is published (scripts/releases/local_agent.py). */
import fs from 'node:fs'
import path from 'node:path'

import { load } from 'js-yaml'
import { gt as semverGt, parse as semverParse } from 'semver'

import feedContract from '../../update-feed.cjs'
import { isCanaryTag, releaseTagVersion } from '../feature-flags'
import { isNewerSameBaseCanary } from '../updater/canary-version'
import { channelPublicBase } from '../updater/channel-protocol'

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

const LOOKUP_TIMEOUT_MS = 15_000

/** The release origin behind the feed this app updates from, or null when the build has none. */
export function releaseOrigin(override: string, resourcesPath: string): null | string {
  try {
    if (override) {
      return channelPublicBase(override)
    }

    const config = load(fs.readFileSync(path.join(resourcesPath, 'app-update.yml'), 'utf8')) as { url?: unknown }
    const url = typeof config?.url === 'string' ? config.url : ''
    const at = url.indexOf('/releases/linux/')

    return at > 0 ? channelPublicBase(url.slice(0, at)) : null
  } catch {
    return null
  }
}

export function canaryTagForVersion(version: string): null | string {
  const match = /^(\d+\.\d+\.\d+)\+canary\.(\d{8}T\d{6}Z)$/.exec(version)
  const tag = match ? `canary.${match[2]}-v${match[1]}` : ''

  return isCanaryTag(tag) ? tag : null
}

export function isNewerRelease(candidate: string, than: string): boolean {
  const [next, current] = [semverParse(candidate), semverParse(than)]

  return Boolean(next && current && (semverGt(next, current) || isNewerSameBaseCanary(current, next)))
}

const isSize = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) > 0

export function parseAgentRelease(raw: unknown, tag: string, arch: string, directory: string): AgentRelease {
  const value = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const { commit, file, sha256, size, unpackedSize, version } = value

  if (
    value.schema !== 1 ||
    value.tag !== tag ||
    value.arch !== arch ||
    version !== releaseTagVersion(tag) ||
    typeof file !== 'string' ||
    !/^[\w.+-]+\.tar\.zst$/.test(file) ||
    typeof commit !== 'string' ||
    !/^[a-f0-9]{40}$/.test(commit) ||
    typeof sha256 !== 'string' ||
    !/^[a-f0-9]{64}$/.test(sha256) ||
    !isSize(size) ||
    !isSize(unpackedSize)
  ) {
    throw new LocalAgentFailure('verify', `The agent manifest of ${tag} is not valid`)
  }

  return { tag, version: version as string, commit, url: `${directory}/${file}`, size, sha256, unpackedSize }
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

export async function fetchAgentRelease(origin: string, tag: string, arch: string): Promise<AgentRelease | null> {
  const directory = `${origin}/releases/tag/${tag}`
  const text = await fetchText(`${directory}/hermes-agent-linux-${arch}.json`)

  if (text === null) {
    return null
  }

  let raw: unknown

  try {
    raw = JSON.parse(text)
  } catch {
    raw = null
  }

  return parseAgentRelease(raw, tag, arch, directory)
}

/** The agent of this app's own release, else the current one: old canaries are deleted, and Light can
 *  be published before the full build of the same day. */
export async function findAgentRelease(origin: string, tag: string, arch: string): Promise<AgentRelease | null> {
  const own = await fetchAgentRelease(origin, tag, arch)

  if (own) {
    return own
  }

  const feed = feedContract.linuxFeed('canary', arch)
  const text = await fetchText(`${origin}/${feed.directory}/${feed.fileName}`)
  let version: unknown = null

  try {
    version = text === null ? null : (load(text) as { version?: unknown } | null)?.version
  } catch {
    return null
  }

  const latest = typeof version === 'string' ? canaryTagForVersion(version) : null

  return latest && latest !== tag ? fetchAgentRelease(origin, latest, arch) : null
}
