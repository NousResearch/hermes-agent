import { useMutation, useQuery } from '@tanstack/react-query'
import { useEffect, useId, useState } from 'react'

import {
  type DeviceRequest,
  type DeviceScope,
  type MachineState,
  type RequestAction,
  updateDevice
} from '@/api/linked-devices'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { selectDesktopPaths } from '@/lib/desktop-fs'
import { queryClient } from '@/lib/query-client'
import { usePortalShell } from '@/store/shell-variant'

import { ToggleRow } from '../primitives'
import { SettingsCard, SettingsGroup } from '../settings-card'

import { Permissions } from './pairing-form'

const useLabels = () => useI18n().t.settings.model.subagents.routing.devices

interface MachineProps {
  scope: DeviceScope
  state: MachineState
  refetch: () => Promise<unknown>
}

interface FormProps {
  state: MachineState
  run: (action: RequestAction) => void
}

function errorLabel(error: unknown, labels: ReturnType<typeof useLabels>) {
  const reasons = {
    checkout: labels.checkout,
    names: labels.names,
    address: labels.address,
    managed: labels.blocked,
    offline: labels.requestOffline,
    conflict: labels.requestConflict,
    mismatch: labels.requestMismatch,
    expired: labels.requestExpired
  }

  return Object.entries(reasons).find(([key]) => String(error).includes(key))?.[1] ?? labels.failed
}

function RootField({ roots, root, onChange }: { roots: string[]; root: string; onChange: (root: string) => void }) {
  const { t } = useI18n()
  const labels = useLabels()
  const list = useId()
  const [failed, setFailed] = useState(false)
  const [editing, setEditing] = useState(!root)
  const pick = async () => {
    setFailed(false)
    try {
      const [path] = await selectDesktopPaths({
        defaultPath: root.trim() || undefined,
        directories: true,
        multiple: false
      })
      if (path) {
        onChange(path)
      }
    } catch {
      setFailed(true)
    }
  }
  if (!editing) {
    return (
      <div className="flex min-w-0 items-center justify-between gap-2">
        <div className="min-w-0">
          <p>{labels.root}</p>
          <bdi className="text-muted-foreground [overflow-wrap:anywhere]" dir="ltr">
            {root}
          </bdi>
        </div>
        <Button onClick={() => setEditing(true)} size="sm" type="button" variant="outline">
          {t.common.change}
        </Button>
      </div>
    )
  }
  return (
    <div className="grid min-w-0 gap-1">
      <label htmlFor={list + '-root'}>{labels.root}</label>
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <Input
          className="min-w-0 flex-1 basis-56"
          dir="ltr"
          id={list + '-root'}
          list={list}
          maxLength={4096}
          name="root"
          onChange={event => {
            setFailed(false)
            onChange(event.target.value)
          }}
          value={root}
        />
        <datalist id={list}>
          {roots.map(path => (
            <option key={path} value={path} />
          ))}
        </datalist>
        <Button onClick={() => void pick()} type="button" variant="outline">
          {t.rightSidebar.remotePickerSelect}
        </Button>
      </div>
      <p className="text-muted-foreground">{labels.gitHint}</p>
      {failed && (
        <p className="text-destructive" role="alert">
          {labels.checkout}
        </p>
      )}
    </div>
  )
}

type ConsentProps = FormProps &
  ({ request: DeviceRequest; connectionId?: never } | { connectionId: string; request?: never })

function Consent({ state, request, connectionId, run }: ConsentProps) {
  const labels = useLabels()
  const projects = state.projects.filter(
    project => project.revision && (!request || project.revision === request.revision)
  )
  const [root, setRoot] = useState(
    () => projects.find(project => project.root === state.suggestion?.root)?.root ?? projects[0]?.root ?? ''
  )
  const [terminal, setTerminal] = useState(false)
  const path = root.trim()
  const mismatch =
    request && state.projects.some(project => project.root === path && project.revision !== request.revision)
  const submit = () => {
    if (request) {
      run({ action: 'approve', body: { id: request.id, root: path, terminal: request.terminal && terminal } })
    } else {
      run({ action: 'request', body: { connectionId, root: path, terminal } })
    }
  }
  return (
    <>
      <RootField
        onChange={next => {
          setRoot(next)
          setTerminal(false)
        }}
        root={root}
        roots={projects.map(project => project.root)}
      />
      {mismatch && (
        <p className="text-destructive" role="alert">
          {labels.requestMismatch}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <span>{labels.files}</span>
        {(!request || request.terminal) && (
          <Permissions checked={terminal} onChange={setTerminal} required={!!request} />
        )}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button disabled={!path || mismatch || (request?.terminal && !terminal)} onClick={submit} type="button">
          {request ? labels.approve : labels.request}
        </Button>
        {request && (
          <Button onClick={() => run({ action: 'dismiss', body: { id: request.id } })} type="button" variant="outline">
            {labels.decline}
          </Button>
        )}
      </div>
    </>
  )
}

function NewRequest({ state, run }: FormProps) {
  const labels = useLabels()
  const [selected, setSelected] = useState('')
  const used = new Set(
    state.requests
      .filter(row => row.direction === 'outgoing' && (row.status === 'pending' || row.status === 'linked'))
      .map(row => row.connectionId)
  )
  const available = state.connections.filter(row => !used.has(row.id))
  const target = available.find(row => row.id === selected) ?? available[0]

  if (!target) {
    return state.connections.length || state.requests.length ? null : (
      <p className="py-3 text-sm text-muted-foreground">{labels.noConnections}</p>
    )
  }
  return (
    <div className="grid min-w-0 gap-3 py-3 text-sm" data-slot="device-request">
      <div className="grid min-w-0 gap-1">
        <span>{labels.chooseMachine}</span>
        <Select onValueChange={setSelected} value={target.id}>
          <SelectTrigger
            aria-label={labels.chooseMachine}
            className="min-w-0 w-full [&_[data-slot=select-value]]:truncate"
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent className="max-w-(--radix-select-content-available-width)">
            {available.map(row => (
              <SelectItem key={row.id} value={row.id}>
                <span className="in-data-[slot=select-item]:whitespace-normal [overflow-wrap:anywhere]">
                  {row.name}
                </span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <Consent connectionId={target.id} key={target.id} run={run} state={state} />
    </div>
  )
}

interface RequestProps extends FormProps, MachineProps {
  request: DeviceRequest
}

function useVerification({ request, scope, state, refetch }: RequestProps) {
  const labels = useLabels()
  const { id, direction, status } = request
  const enabled = direction === 'outgoing' && !state.blocked
  const pending = status === 'pending'
  const verify = useQuery(
    {
      queryKey: ['verify-device', scope, id],
      queryFn: () => updateDevice(scope, { action: 'refresh', body: { id } }),
      enabled: enabled && pending,
      refetchInterval: 4000,
      retry: false,
      gcTime: 0
    },
    queryClient
  )
  const result = verify.data?.status
  useEffect(() => {
    if (pending && result && result !== 'pending') {
      void refetch()
    }
  }, [result, pending, refetch])
  const copy = { ...labels, expired: labels.requestExpired, offline: labels.requestOffline }
  const outcome = result && result !== 'pending' ? result : status
  const text = verify.isError ? errorLabel(verify.error, labels) : copy[outcome]
  return {
    text: status === 'denied' || status === 'expired' ? copy[status] : text,
    check: enabled && status === 'linked' ? verify.refetch : null,
    busy: verify.isFetching
  }
}

function RequestRow(props: RequestProps) {
  const { request, state, run } = props
  const { t } = useI18n()
  const labels = useLabels()
  const { id, peer, direction, status, expires } = request
  const outgoing = direction === 'outgoing'
  const pending = status === 'pending'
  const { text, check, busy } = useVerification(props)
  const approve = !outgoing && pending && !state.blocked
  const dismiss = status === 'linked' ? labels.unlink : pending ? t.common.cancel : t.common.remove
  return (
    <div
      className="grid min-w-0 gap-2 py-3 text-sm [overflow-wrap:anywhere]"
      data-direction={direction}
      data-slot="device-link"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <p className="font-medium" dir="ltr">
            {outgoing ? state.machine : peer} → {outgoing ? peer : state.machine} · {request.project}
            {request.revision && <code title={request.revision}> · {request.revision.slice(0, 10)}</code>}
          </p>
          <p className="text-muted-foreground" role="status">
            {approve ? labels.incoming(peer) : text}
            {pending && expires > 0 && ` · ${labels.expiresAt(new Date(expires * 1000).toLocaleTimeString())}`}
          </p>
        </div>
        {!approve && (
          <div className="flex flex-wrap gap-2">
            {check && (
              <Button disabled={busy} onClick={() => void check()} size="sm" type="button" variant="outline">
                {labels.check}
              </Button>
            )}
            <Button onClick={() => run({ action: 'dismiss', body: { id } })} size="sm" type="button" variant="ghost">
              {dismiss}
            </Button>
          </div>
        )}
      </div>
      {approve ? (
        <Consent request={request} run={run} state={state} />
      ) : (
        <p className="text-muted-foreground">
          {request.root && <bdi dir="ltr">{request.root} · </bdi>}
          {labels.files}
          {request.terminal && ` · ${labels.terminal}`}
        </p>
      )}
    </div>
  )
}

export function DeviceRequests({ scope, state, refetch, stale }: MachineProps & { stale: boolean }) {
  const labels = useLabels()
  const portal = usePortalShell()
  const mutation = useMutation(
    {
      mutationFn: (action: RequestAction) => updateDevice(scope, action),
      onSuccess: async () => {
        await refetch()
      },
      retry: false
    },
    queryClient
  )
  const run = mutation.mutate
  const receivingOnly =
    !state.connections.length && !state.devices.length && state.requests.some(row => row.direction === 'incoming')
  const title = (
    <span className="[overflow-wrap:anywhere]">
      {labels.title} · <bdi>{state.machine}</bdi> · <bdi>{scope.profile}</bdi>
    </span>
  )
  return (
    <SettingsGroup description={labels.intro} title={title}>
      <SettingsCard classicClassName="mt-6" data-slot="linked-devices">
        {!portal && (
          <div className="grid gap-1">
            <h3 className="text-sm font-medium">{title}</h3>
            <p className="text-sm text-muted-foreground">{labels.intro}</p>
          </div>
        )}
        <fieldset
          className="grid min-w-0 divide-y divide-border/50"
          disabled={mutation.isPending}
          onChange={() => {
            if (mutation.isError || mutation.isSuccess) {
              mutation.reset()
            }
          }}
        >
          {state.requests.map(request => (
            <RequestRow key={request.id} refetch={refetch} request={request} run={run} scope={scope} state={state} />
          ))}
          {state.blocked ? <p className="py-3 text-sm">{labels.blocked}</p> : <NewRequest run={run} state={state} />}
          {mutation.data && 'offline' in mutation.data && mutation.data.offline && (
            <p className="py-2 text-sm" role="status">
              {labels.removedOffline}
            </p>
          )}
          {(mutation.isError || stale) && (
            <p className="py-2 text-sm text-destructive" role="alert">
              {mutation.isError ? errorLabel(mutation.error, labels) : labels.failed}
            </p>
          )}
        </fieldset>
        {!state.blocked && (!receivingOnly || state.balance) && (
          <ToggleRow
            checked={state.balance}
            description={labels.balanceHint}
            disabled={mutation.isPending}
            label={labels.balance}
            onChange={enabled => run({ action: 'balance', body: { enabled } })}
          />
        )}
      </SettingsCard>
    </SettingsGroup>
  )
}
