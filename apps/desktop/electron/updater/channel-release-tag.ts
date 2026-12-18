import { readChannelObject } from './channel'
import {
  type ActiveChannel,
  channelPublicBase,
  type ChannelRequest,
  decodeChannelManifest,
  decodeChannelRecord,
  validateChannelName
} from './channel-protocol'

export const DEFAULT_CHANNEL_PUBLIC_BASE = 'https://hermes-assets.nousresearch.com'

export interface ResolveChannelReleaseTagInput {
  channel: string
  windowsVersion?: string | null
  publicBase?: string
  fetch?: typeof fetch
  timeoutMs?: number
}

const WINDOWS_QUAD_RE = /^\d+\.\d+\.\d+\.\d+$/
const DEFAULT_TIMEOUT_MS = 8_000

/**
 * Compare two 4-part Windows version quads using BigInt segments so leading zeros cannot cause
 * spurious mismatches or overflow.
 */
export function windowsVersionMatches(actual: string, expected: string | null | undefined): boolean {
  if (!expected || !WINDOWS_QUAD_RE.test(actual) || !WINDOWS_QUAD_RE.test(expected)) {
    return false
  }

  const actualParts = actual.split('.').map(BigInt)
  const expectedParts = expected.split('.').map(BigInt)

  for (let index = 0; index < 4; index += 1) {
    if (actualParts[index] !== expectedParts[index]) {
      return false
    }
  }

  return true
}

function normalizePublicBase(publicBase?: string): string {
  const raw = (publicBase || DEFAULT_CHANNEL_PUBLIC_BASE)
    .trim()
    .replace(/\/+$/, '')
    .replace(/\/releases$/, '')

  return channelPublicBase(raw)
}

function matchesHeadBinding(request: ChannelRequest, record: ActiveChannel): boolean {
  const { head } = record

  return (
    head !== null &&
    request.buildId === head.buildId &&
    request.sequence === head.sequence &&
    request.channel === record.name &&
    request.repository.toLowerCase() === record.repository.toLowerCase()
  )
}

function selectReleaseTag(
  request: ChannelRequest,
  record: ActiveChannel,
  input: ResolveChannelReleaseTagInput
): string | null {
  const { releaseTag } = request

  if (!matchesHeadBinding(request, record) || typeof releaseTag !== 'string' || releaseTag.length === 0) {
    return null
  }

  if (input.windowsVersion != null && !windowsVersionMatches(input.windowsVersion, request.windowsVersion)) {
    return null
  }

  return releaseTag
}

/**
 * Resolve the published GitHub release tag for an active channel head (informational only).
 * Fails open to `null` so lookup errors never throw or affect update availability.
 */
export async function resolveChannelReleaseTag(input: ResolveChannelReleaseTagInput): Promise<string | null> {
  try {
    validateChannelName(input.channel)
    const base = normalizePublicBase(input.publicBase)
    const timeoutMs = input.timeoutMs ?? DEFAULT_TIMEOUT_MS
    const recordBody = await readChannelObject(
      base,
      `releases/channels/${input.channel}.json`,
      input.fetch,
      undefined,
      timeoutMs
    )
    const record = decodeChannelRecord(recordBody)

    if (record.name !== input.channel || record.state !== 'active' || !record.head) {
      return null
    }

    const manifestBody = await readChannelObject(
      base,
      record.head.manifestKey,
      input.fetch,
      record.head.sha256,
      timeoutMs
    )
    const manifest = decodeChannelManifest(manifestBody)

    return selectReleaseTag(manifest.request, record, input)
  } catch {
    return null
  }
}
