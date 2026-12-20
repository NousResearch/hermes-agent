import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import type { ApprovalRunsOnCopy } from '@/i18n/types_approval'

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

/** The command card's "where it runs" line: the user's computer is never drawn like the agent's machine. */
export function ApprovalRunsOn({ runsOn }: { runsOn?: string }) {
  const { t } = useI18n()
  const line = approvalRunsOnLine(runsOn, t.assistant.approval.runsOn)

  if (!line) {
    return null
  }

  return (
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
}
