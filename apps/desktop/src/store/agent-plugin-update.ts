import type { PluginsManageParams, PluginsManageResult } from '@hermes/shared'

/** One security-scan finding on an update the scan blocked. */
export interface AgentPluginScanFinding {
  severity: string
  category: string
  file: string
  line: number
  description: string
}

/** Outcome of `updateAgentPlugin`: `applied` when the update landed, `unchanged`
 *  when already current, `consent` when a new catalog pin widens the plugin
 *  (retry with `acceptCapabilities`), `scan` when the security scan blocked the
 *  new code (a `caution` verdict can be retried with `force`). The backend
 *  changed nothing for `consent` and `scan`. */
export type AgentPluginUpdateOutcome = AgentPluginUpdateReplyOutcome | { kind: 'failed' }

/** What a `plugins.manage update` reply says, short of a failure. */
export type AgentPluginUpdateReplyOutcome =
  | { kind: 'applied' | 'unchanged' }
  | AgentPluginConsent
  | { kind: 'scan'; verdict: string; findings: AgentPluginScanFinding[] }

export interface AgentPluginConsent {
  kind: 'consent'
  sha: string
  delta?: Record<string, string[]>
  deltaLines: string[]
}

export interface AgentPluginUpdateOptions {
  inspectedSha?: string
  approvedDelta?: Record<string, string[]>
  /** Apply a catalog re-pin the user confirmed after a `consent` outcome. */
  acceptCapabilities?: boolean
  /** Apply an update whose scan returned caution, after the user saw the findings. */
  force?: boolean
}

/** Never turn the capability flag into blanket permission to install packages. */
export function approvedUpdate(review: AgentPluginConsent): AgentPluginUpdateOptions {
  if (review.delta?.python_dependencies?.length) {
    return { acceptCapabilities: true, inspectedSha: review.sha, approvedDelta: review.delta }
  }

  return { acceptCapabilities: true }
}

/** `plugins.manage update` params for one plugin, with the overrides the user approved. */
export function agentPluginUpdateParams(name: string, options: AgentPluginUpdateOptions = {}): PluginsManageParams {
  const params: PluginsManageParams = { action: 'update', name }

  if (options.acceptCapabilities) {
    params.accept_capabilities = true

    if (options.approvedDelta && options.inspectedSha) {
      params.inspected_sha = options.inspectedSha
      params.approved_delta = options.approvedDelta
    }
  }

  if (options.force) {
    params.force = true
  }

  return params
}

/** Read an update reply: the override the backend asks for, or whether the update landed.
 *  `null` when the backend refused without one (the caller reports the failure). Shared by
 *  the single-profile update below and the fleet-wide one (`store/plugin-fleet-updates`). */
export function readAgentPluginUpdateReply(
  result: PluginsManageResult | null | undefined
): AgentPluginUpdateReplyOutcome | null {
  if (result?.consent_required) {
    const deltaLines = result.delta_lines ?? []
    const deps = result.delta?.python_dependencies

    // The structured approval must not cover anything missing from the visible review.
    if (deps?.length && (!result.sha || !deltaLines.some(line => line.endsWith(`: ${deps.join(', ')}`)))) {
      return null
    }

    return {
      kind: 'consent',
      sha: result.sha ?? '',
      delta: result.delta ?? undefined,
      deltaLines
    }
  }

  if (result?.scan_blocked) {
    return { kind: 'scan', verdict: result.scan_verdict ?? 'dangerous', findings: result.scan_findings ?? [] }
  }

  if (!result?.ok) {
    return null
  }

  return { kind: result.unchanged ? 'unchanged' : 'applied' }
}
