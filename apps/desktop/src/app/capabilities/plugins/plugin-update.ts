import type { PluginUpdateReview } from '@hermes/shared'

import type { Translations } from '@/i18n/types'
import {
  type AgentPluginRow,
  type AgentPluginScanFinding,
  type AgentPluginUpdateOptions,
  type AgentPluginUpdateOutcome,
  type GatewayRequest,
  updateAgentPlugin
} from '@/store/agent-plugins'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'

type PluginsCopy = Translations['skills']['plugins']

/** What the Update button moves to: the catalog's version label or short pin, else a git install's target. */
export const updateTargetLabel = (agent: Pick<AgentPluginRow, 'catalog_sha' | 'catalog_version' | 'update_target'>) =>
  agent.catalog_version ?? agent.catalog_sha?.slice(0, 8) ?? shortTarget(agent.update_target)

/** A full commit shortens to 8 characters; a feed version stays as it is. */
const shortTarget = (target?: string) =>
  target && /^[0-9a-f]{40}$/i.test(target) ? target.slice(0, 8) : (target ?? '')

const SEVERITY_ORDER = ['critical', 'high', 'medium', 'low']

const severityRank = (severity: string) => {
  const rank = SEVERITY_ORDER.indexOf(severity)

  return rank === -1 ? SEVERITY_ORDER.length : rank
}

/** The findings a caution scan blocked an update on, one line each, worst first; capped so the dialog stays readable. */
export function scanFindingLines(findings: AgentPluginScanFinding[], more: (n: number) => string, cap = 8): string[] {
  const sorted = [...findings].sort((a, b) => severityRank(a.severity) - severityRank(b.severity))

  const lines = sorted
    .slice(0, cap)
    .map(f => `${f.severity.toUpperCase()}  ${f.file}:${f.line}  ${f.description || f.category}`)

  return sorted.length > cap ? [...lines, more(sorted.length - cap)] : lines
}

/** Everything one update asks for, a line each: the surface a catalog pin adds, the Python packages it
 *  installs, and that it turns the plugin on. */
export function updateReviewLines(name: string, review: PluginUpdateReview, p: PluginsCopy): string[] {
  const packages = review.python_dependencies ?? []

  return [
    ...(review.delta_lines ?? []),
    ...(packages.length ? [p.updateReviewPackages(packages.join(', '))] : []),
    ...(review.packaging_only ? [p.updateReviewPackaging] : []),
    ...(review.activation_required ? [p.updateReviewTurnsOn(name)] : [])
  ]
}

type ConsentOutcome = Extract<AgentPluginUpdateOutcome, { kind: 'consent' }>
type ScanOutcome = Extract<AgentPluginUpdateOutcome, { kind: 'scan' }>

/** Ask about a consent outcome; on a yes, the options for the retry. */
async function confirmReview(
  name: string,
  { deltaLines, review, sha }: ConsentOutcome,
  options: AgentPluginUpdateOptions,
  p: PluginsCopy
): Promise<AgentPluginUpdateOptions | null> {
  const shortSha = sha.slice(0, 8)
  const prior = options.approval

  // The backend asks again only when an earlier yes no longer fits. One given to a scan of this same
  // commit (it names no packages) still does.
  const voided = prior && review && (prior.revision !== review.revision || prior.python_dependencies !== undefined)

  const body = review
    ? [
        ...(voided ? [p.updateReviewChanged] : []),
        p.updateReviewBody(name, shortSha),
        ...updateReviewLines(name, review, p)
      ]
    : [p.updateConsentBody(name, shortSha), ...deltaLines]

  const ok = await confirm({
    confirmLabel: p.updateConsentConfirm,
    description: body.join('\n'),
    title: p.updateConsentTitle(name)
  })

  if (!ok) {
    return null
  }

  if (!review) {
    return { ...options, acceptCapabilities: true }
  }

  const { delta_lines: _shown, ...approval } = review

  // An accepted scan was for the commit it read, never for another one.
  return { approval, force: options.force && options.approval?.revision === review.revision }
}

/** Ask about a caution scan; on a yes, the options for the retry, held to the scanned commit when known. */
async function confirmScan(
  name: string,
  { findings, sha }: ScanOutcome,
  options: AgentPluginUpdateOptions,
  p: PluginsCopy
): Promise<AgentPluginUpdateOptions | null> {
  const ok = await confirm({
    confirmLabel: p.updateScanConfirm,
    description: [p.updateScanBody(name, findings.length), ...scanFindingLines(findings, p.updateScanMore)].join('\n'),
    destructive: true,
    title: p.updateScanTitle(name)
  })

  if (!ok) {
    return null
  }

  return sha ? { approval: { revision: sha }, force: true } : { ...options, force: true }
}

/** Update one plugin, asking the user before each override the backend asks for: one review of what the
 *  update adds, installs or turns on, or new code the security scan flagged as caution. A yes covers the
 *  commit it was given for; a source that moved is asked about again. A dangerous verdict is reported and
 *  never offered. Resolves with the final outcome. */
export async function runPluginUpdate(
  request: GatewayRequest,
  row: Pick<AgentPluginRow, 'catalog_name' | 'key' | 'name'>,
  scope: null | string,
  p: PluginsCopy
): Promise<AgentPluginUpdateOutcome> {
  const { name } = row
  // The canonical key names THIS plugin to the backend (two installs can share a manifest name);
  // the name is for the user.
  const id = row.key ?? name
  const gitInstall = !row.catalog_name
  let options: AgentPluginUpdateOptions = {}

  for (;;) {
    const outcome = await updateAgentPlugin(request, id, p.updateFailed(name), scope, options)
    let retry: AgentPluginUpdateOptions | null | undefined

    if (outcome.kind === 'consent' && (outcome.review || !options.acceptCapabilities)) {
      retry = await confirmReview(name, outcome, options, p)
    } else if (
      outcome.kind === 'scan' &&
      outcome.verdict === 'caution' &&
      (!options.force || (outcome.sha && outcome.sha !== options.approval?.revision))
    ) {
      retry = await confirmScan(name, outcome, options, p)
    }

    if (retry) {
      options = retry

      continue
    }

    if (retry === null) {
      return outcome
    }

    if (outcome.kind === 'scan') {
      notifyError(new Error(p.updateScanBlocked(name)), p.updateFailed(name))
    } else if (outcome.kind === 'consent') {
      notifyError(new Error(outcome.deltaLines.join('\n')), p.updateFailed(name))
    } else if (outcome.kind === 'applied') {
      notify({ kind: 'success', message: gitInstall ? p.updatedGit(name) : p.updated(name) })
    }

    return outcome
  }
}
