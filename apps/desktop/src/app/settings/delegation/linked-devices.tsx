import { useStore } from '@nanostores/react'
import { skipToken, useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import {
  type DeviceAction,
  type DeviceGrant,
  type DeviceScope,
  type DeviceState,
  type LinkStatus,
  listDevices,
  readInvitation,
  updateDevice
} from '@/api/linked-devices'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { SettingsCard, SettingsGroup } from '../settings-card'

import { DeviceRequests } from './device-requests'
import { PairingForm, type PairingMode } from './pairing-form'

const useLabels = () => useI18n().t.settings.model.subagents.routing.devices

type Run = (action: DeviceAction) => void
type Status = LinkStatus | 'checking'

function replyError(device: DeviceGrant, other: string) {
  const reply = readInvitation(other)

  if (
    !reply ||
    reply.name !== device.name ||
    reply.peer !== device.peer ||
    reply.project !== device.project ||
    reply.terminal !== device.terminal
  ) {
    return 'mismatch'
  }

  return reply.expires * 1000 <= Date.now() ? 'expired' : null
}

function CodeExchange({ device, run }: { device: DeviceGrant; run: Run }) {
  const labels = useLabels()
  const { code, expires, linked } = device
  const [other, setOther] = useState('')
  const error = other.trim() && replyError(device, other.trim())
  const [expired, setExpired] = useState(() => expires * 1000 <= Date.now())

  useEffect(() => {
    const timer = window.setTimeout(() => setExpired(true), expires * 1000 - Date.now())

    return () => window.clearTimeout(timer)
  }, [expires])

  if (expired) {
    return <p role="status">{linked ? labels.saved : labels.expired}</p>
  }

  return (
    <div className="grid min-w-0 gap-2">
      <p className="text-muted-foreground">
        {linked ? labels.sendReply : labels.exchange} {new Date(expires * 1000).toLocaleTimeString()}
      </p>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <Input aria-label={labels.mine} className="min-w-0 flex-1 font-mono" dir="ltr" readOnly value={code} />
        <CopyButton
          buttonSize="sm"
          buttonVariant="outline"
          label={linked ? labels.copyReply : labels.copyInvitation}
          showLabel
          text={code}
        />
      </div>
      {!linked && (
        <>
          <label className="grid min-w-0 gap-1">
            {labels.other}
            <Input dir="ltr" name="reply" onChange={e => setOther(e.target.value)} placeholder="H1.…" value={other} />
          </label>
          {error && (
            <p className="text-destructive" role="alert">
              {labels[error]}
            </p>
          )}
          <Button
            className="justify-self-start"
            disabled={!other.trim() || !!error}
            onClick={() => run({ action: 'link', body: { code, other: other.trim() } })}
            size="sm"
            type="button"
          >
            {labels.confirm}
          </Button>
        </>
      )}
    </div>
  )
}

function DeviceRow({
  device,
  run,
  status,
  blocked
}: {
  device: DeviceGrant
  run: Run
  status?: Status
  blocked: boolean
}) {
  const labels = useLabels()
  const { t } = useI18n()
  const { code, linked } = device
  const sharing = !linked || (device.expires * 1000 > Date.now() && status !== 'ready' && status !== 'busy')
  return (
    <div className="grid min-w-0 gap-2 py-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0 [overflow-wrap:anywhere]">
          <p className="font-medium">
            {device.name} ↔ {device.peer} · {device.project}
          </p>
          <p className="text-muted-foreground">
            {device.root} · {device.url}
          </p>
          <p>
            {labels.files}
            {device.terminal && ` · ${labels.terminal}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {linked && !blocked && (
            <Button onClick={() => run({ action: 'check', body: { code } })} size="xs" type="button" variant="outline">
              {labels.check}
            </Button>
          )}
          <Button onClick={() => run({ action: 'remove', body: { code } })} size="xs" type="button" variant="ghost">
            {linked ? labels.unlink : t.common.cancel}
          </Button>
        </div>
      </div>
      {sharing && !blocked && <CodeExchange device={device} run={run} />}
      {linked && !blocked && (status || !sharing) && (
        <p className="text-muted-foreground" role="status">
          {labels[status ?? 'saved']}
        </p>
      )}
    </div>
  )
}

interface ManualProps {
  scope: DeviceScope
  state: DeviceState
  reload: () => Promise<unknown>
}

function ManualPairing({ scope, state, reload }: ManualProps) {
  const labels = useLabels()
  const { t } = useI18n()
  const portal = usePortalShell()
  const [mode, setMode] = useState<PairingMode>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [statuses, setStatuses] = useState<Record<string, Status>>({})
  const verify = async (code: string) => {
    setStatuses(current => ({ ...current, [code]: 'checking' }))
    try {
      const reply = await updateDevice(scope, { action: 'check', body: { code } })
      setStatuses(current => ({ ...current, [code]: reply.status }))
    } catch (err) {
      setStatuses(current => ({ ...current, [code]: 'offline' }))
      throw err
    }
  }
  const run = async (action: DeviceAction) => {
    setBusy(true)
    setError('')
    try {
      if (action.action === 'check') {
        await verify(action.body.code)

        return
      }
      await updateDevice(scope, action)
      setMode(undefined)
      await reload()
      if (action.action === 'link') {
        await verify(action.body.code)
      }
    } catch (err) {
      const reasons = ['checkout', 'address', 'names', 'conflict', 'mismatch', 'expired'] as const
      const reason = reasons.find(key => String(err).includes(key))
      setError(labels[reason ?? 'failed'])
    } finally {
      setBusy(false)
    }
  }
  const form = (
    <SettingsGroup description={labels.manualHint} title={labels.manual}>
      <SettingsCard classicClassName="mb-6">
        <fieldset className="grid min-w-0 gap-2 py-3" disabled={busy} onChange={() => setError('')}>
          {!portal && (
            <>
              <h3 className="text-sm font-medium">{labels.manual}</h3>
              <p className="text-xs text-muted-foreground">{labels.manualHint}</p>
            </>
          )}
          {state.devices.map(device => (
            <DeviceRow
              blocked={state.blocked}
              device={device}
              key={device.code}
              run={run}
              status={statuses[device.code]}
            />
          ))}
          {state.blocked ? (
            <p className="text-xs">{labels.blocked}</p>
          ) : mode ? (
            <PairingForm
              cancel={() => {
                setMode(undefined)
                setError('')
              }}
              mode={mode}
              run={run}
              scope={scope}
              state={state}
            />
          ) : (
            state.devices.every(device => device.linked) && (
              <div className="flex flex-wrap gap-2">
                <Button onClick={() => setMode('invite')} size="sm" type="button">
                  {labels.add}
                </Button>
                <Button onClick={() => setMode('join')} size="sm" type="button" variant="outline">
                  {labels.join}
                </Button>
              </div>
            )
          )}
          {error && (
            <p className="text-xs text-destructive" role="alert">
              {error}
            </p>
          )}
        </fieldset>
      </SettingsCard>
    </SettingsGroup>
  )

  return portal ? (
    form
  ) : (
    <details className="mt-4">
      <summary className="cursor-pointer text-sm font-medium">{t.settings.sections.advanced}</summary>
      {form}
    </details>
  )
}

// Both slots belong to one owner and share one poll, including when Advanced is collapsed.
export function useLinkedDevices(scope: DeviceScope | null) {
  const labels = useLabels()
  const { t } = useI18n()
  const query = useQuery(
    {
      queryKey: ['linked-devices', scope],
      refetchInterval: ({ state }) => (state.data?.requests && !state.data.blocked ? 4000 : false),
      queryFn: scope ? () => listDevices(scope) : skipToken,
      retry: false,
      staleTime: 0,
      gcTime: 0
    },
    queryClient
  )
  const state = query.data
  if (!state && query.isError && !/\b40[45]\b/.test(String(query.error))) {
    const links = (
      <div className="flex flex-wrap items-center gap-2 py-3 text-xs" role="status">
        <p>
          {labels.title} · {t.settings.model.subagents.routing.loadFailed}
        </p>
        <Button
          disabled={query.isFetching}
          onClick={() => void query.refetch()}
          size="xs"
          type="button"
          variant="secondary"
        >
          {t.common.retry}
        </Button>
      </div>
    )
    return { links, manual: null }
  }
  if (!scope || !state?.devices) {
    return { links: null, manual: null }
  }
  const owner = JSON.stringify(scope)
  const links =
    state.requests && (!state.blocked || state.requests.length) ? (
      <DeviceRequests key={owner} refetch={query.refetch} scope={scope} stale={query.isError} state={state} />
    ) : null
  const manual =
    !state.blocked || state.devices.length ? (
      <ManualPairing
        key={`manual:${owner}`}
        reload={() => query.refetch({ throwOnError: true })}
        scope={scope}
        state={state}
      />
    ) : null
  return { links, manual }
}

export function useMachineLinks(enabled: boolean) {
  const connection = useStore($connection)
  const profile = useStore($activeGatewayProfile)
  const scope =
    enabled && connection && window.hermesDesktop?.connections
      ? {
          connectionId: connection.connectionId || (connection.mode === 'local' ? 'local' : null),
          profile: profile || 'default'
        }
      : null
  return useLinkedDevices(scope)
}
