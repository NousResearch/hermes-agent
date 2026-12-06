import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Loader } from '@/components/ui/loader'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { CheckCircle2, Cloud, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { requestRoute } from '@/store/recovery-requests'

import type {
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachineEligibility,
  CloudMachinesBridge,
  CloudMachineSize
} from '../../../electron/cloud-machines-types'

import { type CloudMachinesCopy, useCloudMachinesCopy } from './cloud-machines-copy'
import {
  accountTeamName,
  actionErrorCode,
  actionErrorMessage,
  formatUsd,
  machineReady,
  suggestedMachineName
} from './cloud-machines-state'

/** Hermes Cloud's own rhythm for a new machine (the mobile app's): every 5 s, 120 times. */
export const CREATE_POLL_INTERVAL_MS = 5000
export const CREATE_POLL_ATTEMPTS = 120

type Phase =
  | { kind: 'blocked'; eligibility: CloudMachineEligibility }
  | { kind: 'failed'; machine: CloudMachine }
  | { kind: 'form'; eligibility: CloudMachineEligibility }
  | { kind: 'loading' }
  | { kind: 'optionsFailed' }
  | { kind: 'provisioning'; machine: CloudMachine }
  | { kind: 'ready'; machine: CloudMachine }
  | { kind: 'slow'; machine: CloudMachine }

interface CreateMachineDialogProps {
  bridge: CloudMachinesBridge
  entry: CloudAccountSnapshot
  open: boolean
  onClose: () => void
}

/** The dialog's title and description per phase (form-like phases share the create heading). */
function phaseHeading(phase: Phase, copy: CloudMachinesCopy, team: string): { description: string; title: string } {
  const create = copy.create

  switch (phase.kind) {
    case 'provisioning':
      return { description: create.provisioningDesc, title: create.provisioningTitle(phase.machine.name) }
    case 'slow':
      return { description: create.slowDesc, title: create.slowTitle }
    case 'ready':
      return { description: create.readyDesc, title: create.readyTitle }
    case 'failed':
      return { description: create.machineFailed, title: create.failedTitle }
    default:
      return { description: create.desc(team), title: create.title }
  }
}

/** The portal's default size (else the first available one) and default model, preselected. */
function defaultChoices({ options }: CloudMachineEligibility): { model?: string; size?: string } {
  const sizes = options?.sizes ?? []
  const models = options?.models ?? []

  return {
    size: (sizes.find(s => s.isDefault && s.available) ?? sizes.find(s => s.available))?.value,
    model: (models.find(m => m.isDefault) ?? models[0])?.value
  }
}

/**
 * Create a Hermes Cloud machine for one account: eligibility first (sizes, models, prices, what
 * blocks it), then the create, then the machine's own status until it is RUNNING with a dashboard.
 * Closing never cancels the create; the main process lists and saves the machine when it is ready.
 */
export function CreateMachineDialog({ bridge, entry, open, onClose }: CreateMachineDialogProps) {
  const copy = useCloudMachinesCopy()
  const { locale } = useI18n()
  const accountId = entry.account.id
  const [phase, setPhase] = useState<Phase>({ kind: 'loading' })
  const [name, setName] = useState(() => suggestedMachineName(entry.machines, copy))
  const [size, setSize] = useState<string | undefined>()
  const [model, setModel] = useState<string | undefined>()
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const [errorCode, setErrorCode] = useState<null | string>(null)
  const pollTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  // Set once the dialog unmounts: a poll already in flight must not schedule another.
  const closed = useRef(false)

  const loadOptions = useCallback(() => {
    setPhase({ kind: 'loading' })
    bridge
      .eligibility(accountId)
      .then(eligibility => {
        const choices = defaultChoices(eligibility)

        setSize(choices.size)
        setModel(choices.model)
        setPhase({ eligibility, kind: eligibility.canCreate && eligibility.options ? 'form' : 'blocked' })
      })
      .catch(() => setPhase({ kind: 'optionsFailed' }))
  }, [accountId, bridge])

  useEffect(() => {
    loadOptions()
  }, [loadOptions])

  useEffect(
    () => () => {
      closed.current = true

      if (pollTimer.current) {
        clearTimeout(pollTimer.current)
      }
    },
    []
  )

  const poll = (machine: CloudMachine, attempt: number) => {
    if (attempt >= CREATE_POLL_ATTEMPTS) {
      setPhase({ kind: 'slow', machine })

      return
    }

    pollTimer.current = setTimeout(() => {
      bridge
        .getMachine(accountId, machine.id)
        .then(next => settle(next, attempt + 1))
        // A missed read is not a failure: the machine is still starting, so ask again.
        .catch(() => settle(machine, attempt + 1))
    }, CREATE_POLL_INTERVAL_MS)
  }

  const settle = (machine: CloudMachine, attempt: number) => {
    if (closed.current) {
      return
    }

    if (machineReady(machine)) {
      setPhase({ kind: 'ready', machine })
    } else if (['ERROR', 'FAILED'].includes(machine.status.toUpperCase())) {
      setPhase({ kind: 'failed', machine })
    } else {
      setPhase({ kind: 'provisioning', machine })
      poll(machine, attempt)
    }
  }

  const submit = async () => {
    setSubmitting(true)
    setError(null)
    setErrorCode(null)
    // A click means the dialog is mounted; StrictMode's simulated unmount already ran the cleanup.
    closed.current = false

    try {
      settle(await bridge.createMachine({ accountId, model, name: name.trim(), size }), 0)
    } catch (err) {
      setError(actionErrorMessage(err, copy, locale))
      setErrorCode(actionErrorCode(err))
    } finally {
      setSubmitting(false)
    }
  }

  const heading = phaseHeading(phase, copy, accountTeamName(entry.account))

  return (
    <Dialog onOpenChange={next => !next && onClose()} open={open}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle icon={Cloud}>{heading.title}</DialogTitle>
          <DialogDescription>{heading.description}</DialogDescription>
        </DialogHeader>

        {phase.kind === 'loading' && (
          <div className="flex justify-center py-6">
            <Loader className="size-6 text-(--ui-text-tertiary)" label={copy.loading} type="rose-curve" />
          </div>
        )}

        {phase.kind === 'optionsFailed' && <p className="text-sm text-destructive">{copy.create.optionsFailed}</p>}

        {phase.kind === 'blocked' && <BlockedNotice copy={copy} eligibility={phase.eligibility} locale={locale} />}

        {phase.kind === 'form' && phase.eligibility.options && (
          <div className="grid gap-4">
            <label className="grid gap-1.5 text-sm font-medium">
              {copy.create.name}
              <Input disabled={submitting} onChange={event => setName(event.target.value)} value={name} />
            </label>
            <div className="grid gap-1.5">
              <div className="text-sm font-medium" id="cloud-machine-size">
                {copy.create.size}
              </div>
              <div aria-labelledby="cloud-machine-size" className="grid gap-2" role="radiogroup">
                {phase.eligibility.options.sizes.map(option => (
                  <SizeOption
                    copy={copy}
                    disabled={submitting}
                    key={option.value}
                    locale={locale}
                    onSelect={() => setSize(option.value)}
                    option={option}
                    selected={size === option.value}
                  />
                ))}
              </div>
            </div>
            {phase.eligibility.options.models.length > 0 && (
              <div className="grid gap-1.5">
                <div className="text-sm font-medium">{copy.create.model}</div>
                <Select disabled={submitting} onValueChange={setModel} value={model}>
                  <SelectTrigger aria-label={copy.create.model}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {phase.eligibility.options.models.map(option => (
                      <SelectItem key={option.value} value={option.value}>
                        {option.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
            {error && (
              <p className="text-sm text-destructive" role="alert">
                {error}
              </p>
            )}
          </div>
        )}

        {(phase.kind === 'provisioning' || phase.kind === 'slow') && (
          <div className="flex justify-center py-6">
            <Loader
              className="size-6 text-(--ui-text-tertiary)"
              label={copy.create.provisioningDesc}
              type="lemniscate-bloom"
            />
          </div>
        )}

        {phase.kind === 'ready' && (
          <div className="flex items-center gap-2 py-2 text-sm">
            <CheckCircle2 aria-hidden className="size-4 text-primary" />
            {phase.machine.name}
          </div>
        )}

        <DialogFooter>
          <DialogActions
            copy={copy}
            name={name}
            needsCredits={errorCode === 'insufficient_balance'}
            onBilling={() => {
              requestRoute('/settings?tab=billing')
              onClose()
            }}
            onClose={onClose}
            onKeepWaiting={
              phase.kind === 'slow'
                ? () => {
                    setPhase({ kind: 'provisioning', machine: phase.machine })
                    poll(phase.machine, 0)
                  }
                : undefined
            }
            onRetry={loadOptions}
            onSubmit={() => void submit()}
            phase={phase}
            size={size}
            submitting={submitting}
          />
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

function DialogActions({
  copy,
  name,
  needsCredits,
  onBilling,
  onClose,
  onKeepWaiting,
  onRetry,
  onSubmit,
  phase,
  size,
  submitting
}: {
  copy: CloudMachinesCopy
  name: string
  /** A create the portal refused for balance: offer Add credits next to Create. */
  needsCredits: boolean
  onBilling: () => void
  onClose: () => void
  onKeepWaiting?: () => void
  onRetry: () => void
  onSubmit: () => void
  phase: Phase
  size?: string
  submitting: boolean
}) {
  if (phase.kind === 'ready') {
    return <Button onClick={onClose}>{copy.create.done}</Button>
  }

  if (phase.kind === 'provisioning' || phase.kind === 'slow' || phase.kind === 'failed') {
    return (
      <>
        <Button onClick={onClose} variant={onKeepWaiting ? 'outline' : 'default'}>
          {copy.create.close}
        </Button>
        {onKeepWaiting && <Button onClick={onKeepWaiting}>{copy.create.keepWaiting}</Button>}
      </>
    )
  }

  const blockedByBalance =
    needsCredits || (phase.kind === 'blocked' && phase.eligibility.blockedReason === 'insufficient_balance')

  return (
    <>
      <Button onClick={onClose} variant="outline">
        {copy.create.cancel}
      </Button>
      {phase.kind === 'optionsFailed' && <Button onClick={onRetry}>{copy.retry}</Button>}
      {blockedByBalance && <Button onClick={onBilling}>{copy.create.addCredits}</Button>}
      {phase.kind === 'form' && (
        <Button disabled={submitting || !name.trim() || !size} onClick={onSubmit}>
          {submitting ? <Loader2 className="animate-spin" /> : null}
          {submitting ? copy.create.submitting : copy.create.submit}
        </Button>
      )}
    </>
  )
}

function BlockedNotice({
  copy,
  eligibility,
  locale
}: {
  copy: CloudMachinesCopy
  eligibility: CloudMachineEligibility
  locale: string
}) {
  const [title, desc] =
    eligibility.blockedReason === 'insufficient_balance'
      ? [
          copy.create.balanceTitle,
          copy.create.balanceDesc(
            eligibility.minBalanceUsd == null ? null : formatUsd(eligibility.minBalanceUsd, locale)
          )
        ]
      : eligibility.blockedReason === 'rollout_capacity' || eligibility.capacityReached || eligibility.waitlisted
        ? [copy.create.capacityTitle, eligibility.waitlisted ? copy.create.waitlistDesc : copy.create.capacityDesc]
        : [copy.create.blocked, null]

  return (
    <div className="grid gap-1" role="status">
      <div className="text-sm font-medium">{title}</div>
      {desc && <p className="text-sm text-muted-foreground">{desc}</p>}
    </div>
  )
}

function SizeOption({
  copy,
  disabled,
  locale,
  onSelect,
  option,
  selected
}: {
  copy: CloudMachinesCopy
  disabled: boolean
  locale: string
  onSelect: () => void
  option: CloudMachineSize
  selected: boolean
}) {
  const unavailable = !option.available

  const reason =
    option.unavailableReason === 'insufficient_balance'
      ? copy.create.needsCredits
      : option.unavailableReason === 'rollout_capacity'
        ? copy.create.noCapacity
        : null

  return (
    <button
      aria-checked={selected}
      className={cn(
        'grid gap-0.5 rounded-md border px-3 py-2 text-start text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-40',
        selected ? 'border-primary bg-primary/10' : 'border-border hover:bg-(--ui-bg-tertiary)'
      )}
      data-size={option.value}
      disabled={disabled || unavailable}
      onClick={onSelect}
      role="radio"
      type="button"
    >
      <span className="flex flex-wrap items-center gap-2 font-medium">
        {option.label}
        {option.includedInPlan && <span className="text-xs text-primary">{copy.create.included}</span>}
        {reason && <span className="text-xs text-muted-foreground">{reason}</span>}
      </span>
      <span className="text-xs text-muted-foreground">
        {copy.create.specs(option.vcpu, option.ramGb, option.diskGb)}
      </span>
      <span className="text-xs text-muted-foreground">
        {copy.create.price(
          formatUsd(option.priceUsdPerDay.running, locale),
          formatUsd(option.priceUsdPerDay.stopped, locale)
        )}
      </span>
    </button>
  )
}
