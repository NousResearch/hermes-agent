import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import type { ApprovalBoundaryCopy, ApprovalRunsOnCopy } from '@/i18n/types_approval'
import type { ApprovalBoundary, ApprovalFactSource } from '@/store/prompts'

// The backend name (`ApprovalRequestParams.runs_on`) → the line's wording. `local` is the agent's
// own machine and draws nothing, as before; a name not listed here is a plugin backend.
const LABELS: Record<string, (copy: ApprovalRunsOnCopy) => string> = {
  device: copy => copy.device,
  ssh: copy => copy.ssh,
  docker: copy => copy.docker,
  modal: copy => copy.sandbox,
  managed_modal: copy => copy.sandbox,
  daytona: copy => copy.sandbox,
  vercel_sandbox: copy => copy.sandbox
}

export interface ApprovalRunsOnLine {
  /** The command acts on the user's own computer, outside wherever the agent runs. */
  device: boolean
  hint: string
  label: string
}

/** What a command card says about the machine its command runs on, or null for the agent's own
 *  machine (`local`) and for a backend that did not say. */
export function approvalRunsOnLine(runsOn: string | undefined, copy: ApprovalRunsOnCopy): ApprovalRunsOnLine | null {
  if (!runsOn || runsOn === 'local') {
    return null
  }

  const label = Object.hasOwn(LABELS, runsOn) ? LABELS[runsOn](copy) : copy.other(runsOn)
  const device = runsOn === 'device'

  return { device, hint: device ? copy.deviceHint : copy.agentHint, label }
}

export interface ApprovalBoundaryFact {
  key: 'host' | 'availability' | 'files' | 'network'
  label: string
  source?: ApprovalFactSource
  value: string
}

/** A listed scope's Files value: the paths (and how many more, saying when those are only the
 *  backend's own read-only mounts), none for an explicitly empty list, and not reported when the
 *  list was missing or unreadable. */
function listedFiles(
  { moreCount, moreReadOnlyCount, paths }: ApprovalBoundary['mounts'],
  copy: ApprovalBoundaryCopy
): string {
  if (!paths) {
    return copy.files.unknown
  }

  if (!paths.length) {
    return copy.filesNone
  }

  const more = [
    ...(moreCount ? [copy.filesMore(moreCount)] : []),
    ...(moreReadOnlyCount ? [copy.filesMoreReadOnly(moreReadOnlyCount)] : [])
  ]

  return [paths.join(', '), ...more].join(', ')
}

/** The boundary facts as the card lists them, each with how the backend knows it. */
export function approvalBoundaryFacts(boundary: ApprovalBoundary, copy: ApprovalBoundaryCopy): ApprovalBoundaryFact[] {
  const { mounts, network } = boundary

  const files = mounts.scope === 'listed' ? listedFiles(mounts, copy) : copy.files[mounts.scope]

  return [
    { key: 'host', label: copy.hostLabel, value: boundary.host === 'device' ? copy.device : copy.toolHost },
    {
      key: 'availability',
      label: copy.availabilityLabel,
      value: copy.availability[boundary.availability]
    },
    {
      key: 'files',
      label: copy.filesLabel,
      source: mounts.source,
      value: mounts.hostAccess ? `${files} · ${copy.hostAccess}` : files
    },
    { key: 'network', label: copy.networkLabel, source: network.source, value: copy.network[network.policy] }
  ]
}

/** The command card's "where it runs" line: the user's computer is never drawn like the agent's machine. */
export function ApprovalRunsOn({ boundary, runsOn }: { boundary?: ApprovalBoundary; runsOn?: string }) {
  const { t } = useI18n()
  const line = approvalRunsOnLine(runsOn, t.assistant.approval.runsOn)
  const copy = t.assistant.approval.boundary

  if (!line) {
    return null
  }

  const lineEl = (
    <p
      className="m-0 flex min-w-0 items-start gap-1.5 px-2.5 pt-1.5 text-xs leading-relaxed"
      data-runs-on={runsOn}
      data-slot="tool-approval-runs-on"
    >
      <Codicon
        className={line.device ? 'mt-0.5 text-(--ui-text-primary)' : 'mt-0.5 text-(--ui-text-secondary)'}
        name={line.device ? 'device-desktop' : 'remote'}
        size="0.875rem"
      />
      <span className="min-w-0 break-words">
        <span className={line.device ? 'font-semibold text-(--ui-text-primary)' : 'text-(--ui-text-primary)'}>
          {line.label}
        </span>
        <span className="text-(--ui-text-secondary)">
          {' · '}
          {line.hint}
        </span>
      </span>
    </p>
  )

  if (!boundary) {
    return lineEl
  }

  const unavailable = boundary.availability === 'unavailable'

  return (
    <>
      {lineEl}
      {unavailable && (
        <p
          className="m-0 mx-2.5 mt-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2 py-1 text-xs font-semibold text-destructive"
          data-slot="tool-approval-unavailable"
          role="alert"
        >
          {copy.unavailableNotice}
        </p>
      )}
      <dl
        className="m-0 grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 px-2.5 pt-1 text-[0.6875rem] leading-relaxed"
        data-availability={boundary.availability}
        data-host={boundary.host}
        data-slot="tool-approval-boundary"
      >
        {approvalBoundaryFacts(boundary, copy).map(fact => (
          <div className="contents" data-fact={fact.key} key={fact.key}>
            <dt className="text-(--ui-text-tertiary)">{fact.label}</dt>
            <dd className="m-0 min-w-0 break-words text-(--ui-text-primary)">
              {fact.value}
              {fact.source && (
                <span className="text-(--ui-text-tertiary)" data-source={fact.source}>
                  {' · '}
                  {copy.source[fact.source]}
                </span>
              )}
            </dd>
          </div>
        ))}
      </dl>
    </>
  )
}
