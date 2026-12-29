import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import { Input } from '@/components/ui/input'
import type { DesktopCloudAgent, DesktopCloudOrg } from '@/global'
import type { BackupTransferTranslations } from '@/i18n/types_backup_transfer'
import type { TransferPhase } from '@/lib/agent-transfer'
import type { NameProblem } from '@/lib/agent-transfer-profiles'
import { Check, Cloud, ExternalLink, Loader2, Plus } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { EmptyState, Pill } from './primitives'

type Copy = BackupTransferTranslations

const ROW =
  'flex items-center gap-3 rounded-lg border border-(--ui-stroke-tertiary) px-4 py-3 text-start text-sm focus-visible:outline-2 focus-visible:outline-(--ui-accent) focus-visible:outline-offset-2'
export const agentReady = (agent: DesktopCloudAgent) =>
  Boolean(agent.dashboardUrl) && agent.dashboardGatewayState !== 'down'

interface AgentRowProps {
  agent: DesktopCloudAgent
  copy: Copy
  onPick: () => void
  preselected: boolean
}

function AgentRow({ agent, copy, onPick, preselected }: AgentRowProps) {
  const redesign = usePortalShell()
  const ready = agentReady(agent)

  if (redesign) {
    return (
      <button
        aria-pressed={preselected}
        className="global-settings-link-row portal-row-bleed-hover settings-home-row"
        disabled={!ready}
        onClick={onPick}
        type="button"
      >
        <Cloud aria-hidden className="settings-home-row-icon" />
        <span className="global-settings-link-row-text">
          <span className="global-settings-link-row-title">{agent.name}</span>
        </span>
        {!agent.dashboardUrl && <Pill>{copy.provisioning}</Pill>}
        {agent.dashboardUrl && agent.dashboardGatewayState === 'down' && <Pill tone="warn">{copy.down}</Pill>}
        {ready && <Codicon aria-hidden name="chevron-right" />}
      </button>
    )
  }

  return (
    <button
      aria-pressed={preselected}
      className={cn(
        ROW,
        'transition-colors hover:bg-(--chrome-action-hover) disabled:cursor-not-allowed disabled:opacity-50',
        preselected && 'border-(--ui-accent)'
      )}
      disabled={!ready}
      onClick={onPick}
      type="button"
    >
      <Cloud className="size-4 shrink-0 text-muted-foreground" />
      <span className="flex-1 truncate font-medium">{agent.name}</span>
      {!agent.dashboardUrl && <Pill>{copy.provisioning}</Pill>}
      {agent.dashboardUrl && agent.dashboardGatewayState === 'down' && <Pill tone="warn">{copy.down}</Pill>}
    </button>
  )
}

/** Creating a cloud agent from here waits on NousResearch/hermes-portal#2160; until then the row
 *  opens the portal, where one click does it. */
function NewAgentRow({ copy, onOpenPortal }: { copy: Copy; onOpenPortal: () => void }) {
  const redesign = usePortalShell()

  if (redesign) {
    return (
      <button
        className="global-settings-link-row portal-row-bleed-hover settings-home-row"
        onClick={onOpenPortal}
        type="button"
      >
        <Plus aria-hidden className="settings-home-row-icon" />
        <span className="global-settings-link-row-text">
          <span className="global-settings-link-row-title">{copy.newAgentTitle}</span>
          <span className="global-settings-link-row-description">{copy.newAgentHelp}</span>
        </span>
        <ExternalLink aria-hidden className="settings-home-row-trailing" />
      </button>
    )
  }

  return (
    <button
      className={cn(ROW, 'border-dashed transition-colors hover:bg-(--chrome-action-hover)')}
      onClick={onOpenPortal}
      type="button"
    >
      <Plus className="size-4 shrink-0 text-muted-foreground" />
      <span className="min-w-0 flex-1">
        <span className="block font-medium">{copy.newAgentTitle}</span>
        <span className="block text-xs text-muted-foreground">{copy.newAgentHelp}</span>
      </span>
    </button>
  )
}

export interface AgentListProps {
  agents: DesktopCloudAgent[] | null
  copy: Copy
  hint: string
  onOpenPortal: () => void
  onPick: (agent: DesktopCloudAgent) => void
}

export function AgentList({ agents, copy, hint, onOpenPortal, onPick }: AgentListProps) {
  const redesign = usePortalShell()

  if (agents === null) {
    return (
      <div className={cn(redesign && 'flex items-center py-3')}>
        <Loader2 className="my-2 size-4 animate-spin text-muted-foreground" />
      </div>
    )
  }

  if (agents.length === 0) {
    if (redesign) {
      return (
        <EmptyState
          action={
            <Button onClick={onOpenPortal} variant="secondary">
              {copy.openPortal}
            </Button>
          }
          description={copy.noAgentsHelp}
          title={copy.noAgentsTitle}
        />
      )
    }

    return (
      <div className="flex flex-col items-start gap-2 py-2">
        <p className="text-sm font-medium">{copy.noAgentsTitle}</p>
        <p className="text-xs text-muted-foreground">{copy.noAgentsHelp}</p>
        <Button onClick={onOpenPortal} variant="secondary">
          {copy.openPortal}
        </Button>
      </div>
    )
  }

  if (redesign) {
    return (
      <>
        <h4 className="global-settings-card-body pb-1 pt-3 text-xs font-medium text-muted-foreground">
          {copy.chooseAgent}
        </h4>
        {agents.map(agent => (
          <AgentRow
            agent={agent}
            copy={copy}
            key={agent.id}
            onPick={() => onPick(agent)}
            preselected={Boolean(hint) && agent.name === hint}
          />
        ))}
        <NewAgentRow copy={copy} onOpenPortal={onOpenPortal} />
      </>
    )
  }

  return (
    <div className="grid gap-2">
      <h4 className="text-xs font-medium text-muted-foreground">{copy.chooseAgent}</h4>
      {agents.map(agent => (
        <AgentRow
          agent={agent}
          copy={copy}
          key={agent.id}
          onPick={() => onPick(agent)}
          preselected={Boolean(hint) && agent.name === hint}
        />
      ))}
      <NewAgentRow copy={copy} onOpenPortal={onOpenPortal} />
    </div>
  )
}

export function OrgPicker({
  copy,
  onPick,
  orgs
}: {
  copy: Copy
  onPick: (org: string) => void
  orgs: DesktopCloudOrg[]
}) {
  const redesign = usePortalShell()

  return (
    <div className={cn('grid gap-3', redesign && 'global-settings-card-body py-2')}>
      <p className={cn(redesign ? 'text-sm text-(--ui-text-secondary)' : 'text-xs text-muted-foreground')}>
        {copy.pickOrg}
      </p>
      <div className="flex flex-wrap gap-2">
        {orgs.map(org => (
          <Button key={org.id} onClick={() => onPick(org.slug ?? org.id)} variant="secondary">
            {org.name}
          </Button>
        ))}
      </div>
    </div>
  )
}

/** Why move to Hermes Cloud: shown above the transfer, whatever step it is on. */
export function PitchCard({ copy }: { copy: Copy }) {
  const redesign = usePortalShell()

  return (
    <section
      aria-label={copy.pitchTitle}
      className={cn(
        'flex flex-col gap-2',
        redesign ? 'global-settings-card-body py-2' : 'mb-3 rounded-lg border border-(--ui-stroke-tertiary) p-4'
      )}
    >
      <h3 className="text-sm font-medium">{copy.pitchTitle}</h3>
      <ul className="grid gap-1.5 text-sm text-muted-foreground">
        {copy.pitchPoints.map(point => (
          <li className="flex items-start gap-2" key={point}>
            <Check aria-hidden className="mt-0.5 size-4 shrink-0 text-primary" />
            <span>{point}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export interface AgentPickRow {
  /** Ticked to copy. */
  chosen: boolean
  label: string
  /** This computer's id for the agent. */
  local: string
  /** Its name on the cloud machine. */
  name: string
  problem: NameProblem
  /** The cloud machine already has the agent's own name: the rename field shows. */
  renamed: boolean
}

export interface AgentsPanelProps {
  busy?: string
  cloud: string
  copy: Copy
  onCancel: () => void
  onChange: (local: string, change: { chosen?: boolean; name?: string }) => void
  onCopy: () => void
  /** Null while the agents here and the names there load. */
  rows: AgentPickRow[] | null
}

/** Step 2: this computer's agents, all ticked; one whose name the cloud machine uses gets a rename
 *  field. Copy stays off until every chosen name is free there and unique here. */
export function AgentsPanel({ busy, cloud, copy, onCancel, onChange, onCopy, rows }: AgentsPanelProps) {
  const redesign = usePortalShell()
  const chosen = rows?.filter(row => row.chosen) ?? []
  const ready = chosen.length > 0 && chosen.every(row => !row.problem)

  const hint = (row: AgentPickRow) =>
    row.problem === 'taken'
      ? copy.collision(cloud, row.name)
      : row.problem === 'invalid'
        ? copy.invalidName
        : row.problem === 'duplicate'
          ? copy.duplicateName
          : row.renamed
            ? copy.collision(cloud, row.local)
            : ''

  return (
    <div
      className={cn(
        'flex flex-col gap-4',
        redesign ? 'global-settings-card-body py-2' : 'rounded-lg border border-(--ui-stroke-tertiary) p-4'
      )}
    >
      <h3 className="text-sm font-medium">{copy.agentsTitle}</h3>
      {rows === null ? (
        <Loader2 className="size-4 animate-spin text-muted-foreground" />
      ) : (
        <ul className="grid gap-3">
          {rows.map(row => (
            <li className="grid gap-1.5" key={row.local}>
              <label className="flex cursor-pointer items-center gap-2 text-sm font-medium">
                <Checkbox
                  checked={row.chosen}
                  onCheckedChange={value => onChange(row.local, { chosen: value === true })}
                />
                {row.label}
              </label>
              {row.chosen && (row.renamed || row.problem) && (
                <div className="grid gap-1 ps-6">
                  <Input
                    aria-invalid={Boolean(row.problem)}
                    aria-label={copy.renameLabel(row.label)}
                    className="max-w-xs"
                    onChange={event => onChange(row.local, { name: event.target.value })}
                    value={row.name}
                  />
                  <p className={cn('text-xs', row.problem ? 'text-destructive' : 'text-muted-foreground')}>
                    {hint(row)}
                  </p>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
      <p className="text-xs text-muted-foreground">{copy.botNote(cloud)}</p>
      {busy && (
        <p className="text-sm" role="status">
          {busy}
        </p>
      )}
      <div className="flex justify-end gap-2">
        <Button onClick={onCancel} variant="text">
          {copy.cancel}
        </Button>
        <Button disabled={!ready || Boolean(busy)} onClick={onCopy}>
          {copy.copyAgents(chosen.length, cloud)}
        </Button>
      </div>
    </div>
  )
}

const STEP_ORDER: TransferPhase[] = ['backup', 'upload', 'restore']

export interface ProgressStepsProps {
  agent: string
  copy: Copy
  fraction?: number
  line?: string
  onCancel?: () => void
  phase: TransferPhase
}

export function ProgressSteps({ agent, copy, fraction, line, onCancel, phase }: ProgressStepsProps) {
  const redesign = usePortalShell()
  const current = STEP_ORDER.indexOf(phase)

  const labels: Record<string, string> = {
    backup: copy.stepBackup,
    restore: copy.stepRestore(agent),
    upload: copy.stepUpload
  }

  return (
    <div
      aria-live="polite"
      className={cn(
        'flex flex-col gap-3',
        redesign ? 'global-settings-card-body py-2' : 'rounded-lg border border-(--ui-stroke-tertiary) p-4'
      )}
    >
      <ol className="grid gap-2 text-sm">
        {STEP_ORDER.map((step, index) => (
          <li className={cn('flex items-center gap-2', index > current && 'text-muted-foreground')} key={step}>
            {index < current ? (
              <Check className="size-4 text-primary" />
            ) : index === current ? (
              <Loader2 className="size-4 animate-spin" />
            ) : (
              <span className="inline-block size-4 text-center text-xs">{index + 1}</span>
            )}
            <span>{labels[step]}</span>
            {index === current && step === 'upload' && fraction !== undefined && (
              <span className="tabular-nums text-muted-foreground">{Math.round(fraction * 100)}%</span>
            )}
          </li>
        ))}
      </ol>
      {line && <p className="truncate font-mono text-xs text-muted-foreground">{line}</p>}
      {onCancel && (
        <div className="flex justify-end">
          <Button onClick={onCancel} variant="text">
            {copy.cancel}
          </Button>
        </div>
      )}
    </div>
  )
}

export interface OutcomeProps {
  actions: { disabled?: boolean; label: string; onClick: () => void; primary?: boolean }[]
  body: string
  busy?: string
  title: string
  tone?: 'error'
}

/** Done, Undone and error screens: a title, one line and their buttons. */
export function Outcome({ actions, body, busy, title, tone }: OutcomeProps) {
  const redesign = usePortalShell()

  return (
    <div
      className={cn(
        'flex flex-col gap-3',
        redesign ? 'global-settings-card-body py-2' : 'rounded-lg border border-(--ui-stroke-tertiary) p-4'
      )}
    >
      <h3 className="text-sm font-medium">{title}</h3>
      <p className={cn('text-sm whitespace-pre-wrap', tone === 'error' ? 'text-destructive' : 'text-muted-foreground')}>
        {body}
      </p>
      {busy && (
        <p className="text-sm" role="status">
          {busy}
        </p>
      )}
      <div className="flex justify-end gap-2">
        {actions.map(action => (
          <Button
            disabled={action.disabled}
            key={action.label}
            onClick={action.onClick}
            variant={action.primary ? 'default' : 'secondary'}
          >
            {action.label}
          </Button>
        ))}
      </div>
    </div>
  )
}
