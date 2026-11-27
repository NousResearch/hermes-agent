/**
 * Pure derivation of how the app names an update target: the label
 * (`v0.4.2`, `backend v0.4.2 (+12)`, `v0.4.2 · update`), its tooltip, and
 * whether an update is waiting.
 *
 * The statusbar and the command palette both name the same two targets, so the
 * wording lives here once — a palette row and its statusbar item can't drift
 * into describing the same install differently.
 */

import type { UpdateTarget } from '@/lib/update-copy'
import { shortVersion } from '@/lib/version-label'

export interface VersionStatusCopy {
  backendLabel: (version: string) => string
  backendVersion: (version: string) => string
  branch: (branch: string) => string
  clientLabel: (version: string) => string
  commit: (sha: string) => string
  commitsBehind: (count: number, branch: string) => string
  desktopVersion: (version: string) => string
  /** Stable channel: a newer release exists ("v0.21.0 is available"). */
  releaseAvailable: (tag: string) => string
  restart: string
  unknown: string
  update: string
  updateInProgress: string
}

export interface VersionStatusInput {
  /** True while an apply is in flight (including the restart hand-off). */
  applying: boolean
  /** Latest line from the apply stream — leads the tooltip while applying. */
  applyMessage?: string
  behind?: number
  branch?: string
  /**
   * The update channel of the target. 'main' (the default) speaks in
   * commits behind a branch. 'stable' speaks in releases: the label hint
   * is the update word, never a commit count, and the tooltip names the
   * newer release tag. The channel changes the vocabulary only — the
   * apply mechanism is the caller's concern.
   */
  channel?: 'stable' | 'main'
  copy: VersionStatusCopy
  /** Stable channel: the newest release tag, when the check found one. */
  latestTag?: null | string
  /** Remote mode: the client is one of two versions on screen, so it says so. */
  remote: boolean
  /** Tooltip sentence for a move back to an older release; replaces the update line. */
  rollback?: string
  /** The apply reached the restart stage — labels `restart`, not `update`. */
  restarting: boolean
  /** Client only: short commit sha of the running build. */
  sha?: null | string
  target: UpdateTarget
  /** An update the commit count can't express (shallow clones, pip installs). */
  updateAvailable?: boolean
  version?: null | string
}

export interface VersionStatusResult {
  /** An update is waiting: callers tint the row with it. */
  hasUpdate: boolean
  label: string
  tooltip?: string
  /** Nothing identifies this target yet — callers hide the row. */
  unknown: boolean
}

interface PendingLinesInput {
  available: boolean
  behind: number
  branch?: string
  copy: VersionStatusCopy
  latestTag: null | string
  rollback?: string
  stable: boolean
}

/** The tooltip lines naming what is waiting: a rollback, a newer release, or commits behind. */
function pendingLines({ available, behind, branch, copy, latestTag, rollback, stable }: PendingLinesInput): string[] {
  if (rollback) {
    return available ? [rollback] : []
  }

  const lines: string[] = []

  if (available && stable && latestTag) {
    lines.push(copy.releaseAvailable(latestTag))
  }

  if (!stable && behind === -2) {
    lines.push('branch diverged from origin/main (not a fast-forward)')
  } else if (!stable && behind > 0) {
    lines.push(copy.commitsBehind(behind, branch || '...'))
  }

  if (available && behind !== -2 && (stable ? !latestTag : behind <= 0)) {
    lines.push(copy.update)
  }

  return lines
}

function updateIsWaiting(behind: number, updateAvailable: boolean | undefined): boolean {
  return behind > 0 || !!updateAvailable || behind === -2
}

function versionHint(
  busy: boolean,
  stable: boolean,
  behind: number,
  available: boolean,
  updateWord: string
): string {
  if (busy) {
    return ''
  }

  if (!stable && behind > 0) {
    return ` (+${behind})`
  }

  if (!stable && behind === -2) {
    return ' (diverged)'
  }

  return available ? ` (${updateWord})` : ''
}

export function resolveVersionStatus({
  applyMessage,
  applying,
  behind = 0,
  branch,
  channel = 'main',
  copy,
  latestTag = null,
  remote,
  restarting,
  rollback,
  sha = null,
  target,
  updateAvailable,
  version: rawVersion = null
}: VersionStatusInput): VersionStatusResult {
  // The label names the distance past the release; the commit stays in the
  // tooltip and the expanded version details.
  const version: null | string = rawVersion && rawVersion !== 'unknown' ? shortVersion(rawVersion) : null
  const client = target === 'client'
  const busy = applying || restarting
  // updateAvailable covers every "behind but uncountable" shape: shallow
  // installer clones (behind === null upstream, coalesced to 0 by callers),
  // SSH-official presence-only checks, and pip installs. It applies to BOTH
  // targets — the client statusbar item is how a shallow desktop install
  // learns it's stale at all.
  const stable = channel === 'stable'
  const available = updateIsWaiting(behind, updateAvailable)
  const hint = versionHint(busy, stable, behind, available, copy.update)

  // A client with no version still identifies itself by sha; a backend can't.
  const named = version ?? (client ? sha : null) ?? copy.unknown

  const base = !client
    ? copy.backendLabel(named)
    : remote
      ? copy.clientLabel(named)
      : (version && `v${version}`) || named

  const tooltip = [
    busy && (applyMessage || copy.updateInProgress),
    ...(busy
      ? []
      : pendingLines({ available, behind, branch: client ? branch : 'main', copy, latestTag, rollback, stable })),
    version && (client ? copy.desktopVersion(version) : copy.backendVersion(version)),
    client && sha && copy.commit(sha),
    // The branch line is main-channel vocabulary; a stable checkout sits on
    // a tag, and naming a branch would contradict the release line.
    client && !stable && branch && copy.branch(branch)
  ]
    .filter(Boolean)
    .join(' · ')

  return {
    hasUpdate: !busy && available,
    label: busy ? `${base} · ${restarting ? copy.restart : copy.update}` : `${base}${hint}`,
    tooltip: tooltip || undefined,
    unknown: !version && !(client && sha)
  }
}
