export interface BootstrapMarkerLike {
  pinnedCommit?: unknown
  schemaVersion?: unknown
}

export interface ActiveRuntimeState {
  hasValidMarker: boolean
  shouldUseActiveRuntime: boolean
  usabilityReason: 'usable' | 'unusable'
  /** The canonical-root install stamp (written by the bootstrap), when the
   *  active runtime was desktop-installed. Populated by the caller
   *  (main.ts activeRuntimeState); undefined when never set. */
  canonicalInstallStamp?: { source?: unknown; commit?: unknown; branch?: unknown } | null
}

export function hasValidBootstrapMarker(
  marker: BootstrapMarkerLike | null | undefined,
  schemaVersion: number
): boolean {
  if (!marker || typeof marker !== 'object') {
    return false
  }

  if (marker.schemaVersion !== schemaVersion) {
    return false
  }

  // A pinned commit is a git object id: hex only, 7–64 chars. A bare length check
  // let whitespace, "unknown" or a captured `fatal:` line through and then treated
  // a bogus bootstrap as valid provenance.
  if (typeof marker.pinnedCommit !== 'string' || !/^[0-9a-f]{7,64}$/i.test(marker.pinnedCommit)) {
    return false
  }

  return true
}

// The active install at ~/.hermes/hermes-agent can be real and runnable even if
// Desktop never wrote its first-run bootstrap marker (for example when Hermes
// was installed by the CLI first, or when a past desktop build forgot the
// marker). Runtime usability is authoritative for "can we launch local Hermes
// right now?"; the marker is only provenance about how that install was
// created. A missing/stale marker must never force a healthy local install into
// the first-run bootstrap UI.
export function classifyActiveRuntime(
  marker: BootstrapMarkerLike | null | undefined,
  schemaVersion: number,
  runtimeUsable: boolean
): ActiveRuntimeState {
  const hasValidMarker = hasValidBootstrapMarker(marker, schemaVersion)

  if (!runtimeUsable) {
    return {
      hasValidMarker,
      shouldUseActiveRuntime: false,
      usabilityReason: 'unusable'
    }
  }

  return {
    hasValidMarker,
    shouldUseActiveRuntime: true,
    usabilityReason: 'usable'
  }
}
