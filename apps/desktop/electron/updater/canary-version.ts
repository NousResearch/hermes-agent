import { SemVer, eq as semverEq, gt as semverGt, parse as semverParse } from 'semver'

const CANARY_STAMP_RE = /^\d{8}T\d{6}Z$/

/** Extract the UTC stamp from canonical `+canary.<YYYYMMDDTHHMMSSZ>` build metadata, or null. */
export function canaryBuildStamp(version: string | SemVer): string | null {
  const parsed: SemVer | null = typeof version === 'string' ? semverParse(version) : version

  if (!parsed || parsed.build.length !== 2 || parsed.build[0] !== 'canary') {
    return null
  }

  return CANARY_STAMP_RE.test(parsed.build[1]) ? parsed.build[1] : null
}

/**
 * SemVer treats build metadata as precedence-neutral, so electron-updater's `semver.eq(latest, current)`
 * rejects every same-base canary update (`0.23.5+canary.T1` -> `0.23.5+canary.T2`). Returns true only
 * when both versions share the exact same SemVer precedence and carry strictly ordered canary stamps.
 */
export function isNewerSameBaseCanary(currentVersion: string | SemVer, latestVersion: string | SemVer): boolean {
  const current: SemVer | null = typeof currentVersion === 'string' ? semverParse(currentVersion) : currentVersion
  const latest: SemVer | null = typeof latestVersion === 'string' ? semverParse(latestVersion) : latestVersion

  if (!current || !latest || !semverEq(latest, current)) {
    return false
  }

  const currentStamp: string | null = canaryBuildStamp(current)
  const latestStamp: string | null = canaryBuildStamp(latest)

  return currentStamp !== null && latestStamp !== null && latestStamp > currentStamp
}

/**
 * Temporary lower bound for electron-updater's `currentVersion` while checking a strictly newer
 * same-base canary so rollout, compatibility, and `allowDowngrade = false` gates stay active.
 */
export function sameBaseCanaryFloorVersion(
  currentVersion: string | SemVer,
  latestVersion: string | SemVer
): SemVer | null {
  if (!isNewerSameBaseCanary(currentVersion, latestVersion)) {
    return null
  }

  const latest: SemVer | null = typeof latestVersion === 'string' ? semverParse(latestVersion) : latestVersion

  if (!latest) {
    return null
  }

  return semverGt(latest, '0.0.0') ? new SemVer('0.0.0') : new SemVer('0.0.0-0')
}
