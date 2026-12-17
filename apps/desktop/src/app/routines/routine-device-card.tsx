import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useState } from 'react'

import { reachesOtherMachine } from '@/api/client'
import { Checkbox } from '@/components/ui/checkbox'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { type CronJob, updateCronJob } from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertCircle } from '@/lib/icons'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $keepAwakeMode } from '@/store/keep-awake'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { $userDevice, loadUserDevice, userDeviceBridge } from '@/store/user-device'

import { useAgentUserDevice } from '../agent-settings/user-device-setting'
import { PageCard } from '../redesign/page-section'

import { CHAT_COMPUTER, probeFreshness, type RoutineDevice, routineDevice, unattendedGaps } from './routine-device'
import { useRoutineDeviceCopy } from './routine-device-copy'
import { useAgentLabel } from './routine-parts'
import { capitalized, formatMoment } from './routine-schedule'
import type { RoutineSource } from './routine-source'

type TrayStatus = { available: boolean; enabled: boolean }

/** Minimize to tray, read from main and kept current (null outside Electron). */
function useTrayStatus(): null | TrayStatus {
  const [status, setStatus] = useState<null | TrayStatus>(null)

  useEffect(() => {
    const bridge = window.hermesDesktop?.minimizeToTray

    if (!bridge) {
      return
    }

    let live = true
    void bridge.get().then(
      next => live && setStatus(next),
      () => undefined
    )
    const stop = bridge.onChanged(next => setStatus(next))

    return () => {
      live = false
      stop()
    }
  }, [])

  return status
}

/** Everything Routines needs to say where a routine runs and whether this computer can be the one it needs. */
export function useRoutineDeviceContext(job: CronJob, source: RoutineSource) {
  const copy = useRoutineDeviceCopy()
  const agentLabel = useAgentLabel()
  const state = useStore($userDevice)
  const primary = useStore($connection)
  const registry = useStore($connectionsRegistry)
  const keepAwake = useStore($keepAwakeMode)
  const tray = useTrayStatus()
  const bridge = Boolean(userDeviceBridge())
  const connectionId = source.connectionId ?? ''
  const agent = useAgentUserDevice({ connectionId, profile: job.profile || 'default' })
  const thisDeviceId = state?.descriptor.device_id ?? null
  const remote = connectionId ? true : Boolean(primary && reachesOtherMachine(primary))
  // The routine's own source, else the machine this window is switched onto: name it, never "the agent's machine".
  const hostId = connectionId || primary?.connectionId || ''
  const machineLabel = hostId ? registry?.connections.find(entry => entry.id === hostId)?.label : undefined

  useEffect(() => {
    if (bridge) {
      void loadUserDevice()
    }
  }, [bridge])

  const device = routineDevice(job, thisDeviceId)

  const gapsFor = (target: null | RoutineDevice) =>
    unattendedGaps({
      agentOn: agent ? agent.on : null,
      bridge,
      staysAwake: keepAwake === 'always',
      staysOpen: Boolean(tray?.enabled && tray.available),
      thisComputer: target ? target.thisComputer : true
    })

  const gapText = (gap: ReturnType<typeof gapsFor>[number]) =>
    gap === 'agentOff' ? copy.agentOff(agentLabel(job.profile || 'default')) : copy.gaps[gap]

  return {
    /** This window can make the routine need THIS computer: Electron, an agent on another machine. */
    canRequire: bridge && remote && Boolean(thisDeviceId),
    device,
    gapText,
    gapsFor,
    host: remote ? machineLabel || copy.hostAgentMachine : copy.hostThisComputer,
    thisDeviceId
  }
}

type DeviceContext = ReturnType<typeof useRoutineDeviceContext>

/** The warnings shown before a change that would leave the routine depending on an unattended computer. */
function GapList({ context, gaps }: { context: DeviceContext; gaps: ReturnType<DeviceContext['gapsFor']> }) {
  return (
    <ul className="routines-device-gaps" data-slot="routine-device-gaps">
      {gaps.map(gap => (
        <li key={gap}>
          <AlertCircle className="size-3.5 shrink-0" />
          {context.gapText(gap)}
        </li>
      ))}
    </ul>
  )
}

/** Confirm before enabling: names every reason this computer may be away when the routine fires. */
export function UnattendedConfirm({
  confirmLabel,
  context,
  gaps,
  onClose,
  onConfirm,
  open
}: {
  confirmLabel: string
  context: DeviceContext
  gaps: ReturnType<DeviceContext['gapsFor']>
  onClose: () => void
  onConfirm: () => Promise<void> | void
  open: boolean
}) {
  const copy = useRoutineDeviceCopy()

  return (
    <ConfirmDialog
      confirmLabel={confirmLabel}
      description={copy.warnBody}
      onClose={onClose}
      onConfirm={onConfirm}
      open={open}
      title={copy.warnTitle}
    >
      <GapList context={context} gaps={gaps} />
    </ConfirmDialog>
  )
}

function useProbeLine(device: RoutineDevice): { primary: string; secondary?: string } {
  const { locale } = useI18n()
  const copy = useRoutineDeviceCopy()
  const { probe } = device
  const freshness = probeFreshness(probe)
  const at = (iso: string) => capitalized(formatMoment(iso, locale), locale)

  if (freshness === 'never' || !probe?.checked_at) {
    return { primary: copy.neverChecked }
  }

  const when = at(probe.checked_at)
  const seen = probe.last_seen_at ? copy.lastSeen(formatMoment(probe.last_seen_at, locale)) : copy.neverSeen
  const answer = probe.connected ? copy.connectedAt(when) : copy.missingAt(when)

  return {
    primary: freshness === 'stale' ? copy.staleAt(answer) : answer,
    secondary: probe.connected ? undefined : seen
  }
}

function Fact({ children, label }: { children: ReactNode; label: string }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

function NeedsValue({ device }: { device: null | RoutineDevice }) {
  const copy = useRoutineDeviceCopy()

  if (!device) {
    return copy.needsNothing
  }

  if (device.thisComputer) {
    return copy.needsThisComputer
  }

  return device.required === CHAT_COMPUTER ? copy.needsChatComputer : device.probe?.hostname || device.required
}

function ProbeValue({ device }: { device: RoutineDevice }) {
  const line = useProbeLine(device)

  return (
    <>
      <span data-slot="routine-device-probe">{line.primary}</span>
      {line.secondary && <span className="routines-device-seen">{line.secondary}</span>}
    </>
  )
}

/**
 * Routines ▸ a routine ▸ "Where it runs": the machine it runs on, the computer it needs, and the last
 * pre-fire check of that computer with its age, each on its own line. In the Desktop app, for an agent
 * on another machine, "Needs this computer" sets or clears the dependency; turning it on first lists
 * whatever here would leave the computer disconnected while unattended (Off for that agent, closing
 * the app, sleep) and asks to confirm.
 */
export function RoutineDeviceCard({ job, source }: { job: CronJob; source: RoutineSource }) {
  const copy = useRoutineDeviceCopy()
  const context = useRoutineDeviceContext(job, source)
  const { canRequire, device, thisDeviceId } = context
  const [confirming, setConfirming] = useState(false)
  const [saving, setSaving] = useState(false)
  const gaps = device ? context.gapsFor(device) : []
  const pendingGaps = context.gapsFor({ probe: null, required: thisDeviceId ?? '', thisComputer: true })

  const save = async (requires: string) => {
    setSaving(true)

    try {
      await source.mutate(() => updateCronJob(job.id, { requires_device: requires }, source.scopeFor(job)))
    } catch (error) {
      notifyError(error, copy.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  const onToggle = (on: boolean) => {
    if (!on) {
      void save('')
    } else if (pendingGaps.length) {
      setConfirming(true)
    } else {
      void save(thisDeviceId ?? '')
    }
  }

  // A dependency on another computer (or the chat's) is shown, never rewritten from here.
  const editable = canRequire && (!device || device.thisComputer)

  return (
    <PageCard as="section" className="routines-device" data-slot="routine-device">
      <h2>{copy.heading}</h2>
      <dl className="routines-summary-facts">
        <Fact label={copy.runsOn}>{context.host}</Fact>
        <Fact label={copy.needs}>
          <NeedsValue device={device} />
        </Fact>
        {device && (
          <Fact label={copy.lastCheck}>
            <ProbeValue device={device} />
          </Fact>
        )}
      </dl>
      {device && gaps.length > 0 && <GapList context={context} gaps={gaps} />}
      {editable && (
        <label className="routines-device-require">
          <Checkbox
            checked={Boolean(device)}
            data-slot="routine-device-require"
            disabled={saving}
            onCheckedChange={next => onToggle(next === true)}
          />
          <span>
            {copy.requireThis}
            <small>{copy.requireHint}</small>
          </span>
        </label>
      )}
      <UnattendedConfirm
        confirmLabel={copy.requireAnyway}
        context={context}
        gaps={pendingGaps}
        onClose={() => setConfirming(false)}
        onConfirm={() => save(thisDeviceId ?? '')}
        open={confirming}
      />
    </PageCard>
  )
}
