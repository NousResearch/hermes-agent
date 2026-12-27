import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { PageLoader } from '@/components/page-loader'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import {
  type CronJob,
  deleteWebhook,
  enableWebhooks,
  getWebhooks,
  setWebhookEnabled,
  type WebhookRoute,
  type WebhooksResponse
} from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertTriangle, Globe, Plus, RefreshCw } from '@/lib/icons'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { runGatewayRestart } from '@/store/system-actions'

import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { usePageFrameCopy } from '../overlays/page-frame-copy'
import {
  Panel,
  PanelAddButton,
  PanelBlock,
  PanelBody,
  PanelDetail,
  PanelEmpty,
  PanelHeader,
  PanelList,
  PanelListRow,
  PanelMeta,
  PanelPill,
  PanelSectionLabel
} from '../overlays/panel'
import { routineTitle } from '../routines/routine-model'

import { CopyValueRow } from './copy-value-row'
import { CreateWebhookDialog, type ProfileRoutines, useProfileRoutines } from './create-webhook-dialog'
import { WEBHOOKS_QUERY_ROOT } from './webhook-queries'

interface WebhooksViewProps {
  onClose: () => void
}

interface ProfileOwnedWebhooksViewProps extends WebhooksViewProps {
  backendProfile: string
}

export function WebhooksView({ onClose }: WebhooksViewProps) {
  const backendProfile = normalizeProfileKey(useStore($activeGatewayProfile))

  // Profile-owned draft/dialog/secret state must disappear at the same
  // boundary as its backend owner: the key unmounts the old operation scope
  // synchronously on switch, including while the profile rail stays in All
  // profiles mode (#71352). AGENTS.md: a live profile swap is a re-home —
  // the previous context must not leak into the next one.
  return <ProfileOwnedWebhooksView backendProfile={backendProfile} key={backendProfile} onClose={onClose} />
}

function ProfileOwnedWebhooksView({ backendProfile, onClose }: ProfileOwnedWebhooksViewProps) {
  const { t } = useI18n()
  const w = t.webhooks
  const frame = usePageFrameCopy()
  const queryClient = useQueryClient()
  const queryKey = useMemo(() => [...WEBHOOKS_QUERY_ROOT, backendProfile] as const, [backendProfile])
  const ownerActive = useRef(true)

  // StrictMode rehearses this effect as mount → cleanup → mount; setting the
  // flag in setup (not only clearing it in cleanup) keeps ordinary completions
  // working after the rehearsal. The guard drops late completions from an
  // already-unmounted profile owner.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle ownership flag, not an atom mirror
  useEffect(() => {
    ownerActive.current = true

    return () => {
      ownerActive.current = false
    }
  }, [])

  const [query, setQuery] = useState('')
  const [enabling, setEnabling] = useState(false)
  const [restartNeeded, setRestartNeeded] = useState(false)
  const [restartError, setRestartError] = useState<null | string>(null)
  const [restarting, setRestarting] = useState(false)
  // Master/detail: the subscription whose config fills the right pane.
  const [selectedName, setSelectedName] = useState<null | string>(null)

  const [createOpen, setCreateOpen] = useState(false)

  const [pendingDelete, setPendingDelete] = useState<null | string>(null)

  const {
    data,
    error,
    isPending: loading,
    refetch
  } = useQuery({
    queryKey,
    queryFn: () => getWebhooks(backendProfile)
  })

  // React Query v5 dropped useQuery onError; surface a load failure toast once
  // per error object instead.
  useEffect(() => {
    if (error) {
      notifyError(error, w.loadFailed)
    }
  }, [error, w.loadFailed])

  const enabled = data?.enabled ?? false
  const subscriptions = useMemo(() => data?.subscriptions ?? [], [data])
  // Names for routes that run a routine; read only when one does.
  const routines = useProfileRoutines(
    backendProfile,
    subscriptions.some(sub => sub.cron_job)
  )

  // Pull fresh backend truth into the cache. `silent` swallows the error toast
  // for post-mutation reconciles (the mutation already reported success/failure).
  const reload = useCallback(
    async (silent = false) => {
      try {
        // Every webhook list (this page and each routine's Incoming webhooks) re-reads after a write.
        await queryClient.invalidateQueries({ queryKey: WEBHOOKS_QUERY_ROOT })
      } catch (err) {
        if (!silent && ownerActive.current) {
          notifyError(err, w.loadFailed)
        }
      }
    },
    [queryClient, w.loadFailed]
  )

  useRefreshHotkey(() => void refetch())

  const restartGatewayNow = useCallback(async () => {
    setRestarting(true)

    // runGatewayRestart never rejects (it toasts its own failure); the boolean
    // is the only signal that the receiver actually came back.
    const ok = await runGatewayRestart(backendProfile)

    if (!ownerActive.current) {
      return
    }

    if (ok) {
      setRestartNeeded(false)
      setRestartError(null)
      // Give the receiver a moment to bind before re-reading state.
      window.setTimeout(() => {
        if (ownerActive.current) {
          void reload(true)
        }
      }, 4000)
    } else {
      setRestartNeeded(true)
      setRestartError(w.restartFailed(''))
    }

    setRestarting(false)
  }, [backendProfile, reload, w])

  const handleEnable = useCallback(async () => {
    setEnabling(true)
    setRestartNeeded(false)
    setRestartError(null)

    try {
      const result = await enableWebhooks(backendProfile)
      await reload(true)

      if (!ownerActive.current) {
        return
      }

      if (result.restart_started) {
        notify({ kind: 'success', message: w.enabledRestarting })
        window.setTimeout(() => {
          if (ownerActive.current) {
            void reload(true)
          }
        }, 4000)
      } else {
        const detail = result.restart_error ? `: ${result.restart_error}` : '.'
        setRestartNeeded(true)
        setRestartError(w.restartFailed(detail))
        notify({ kind: 'error', message: w.restartFailed(detail) })
      }
    } catch (err) {
      if (ownerActive.current) {
        notifyError(err, w.restartFailed(''))
      }
    } finally {
      if (ownerActive.current) {
        setEnabling(false)
      }
    }
  }, [backendProfile, reload, w])

  const isOwnerActive = useCallback(() => ownerActive.current, [])

  const handleToggle = useCallback(
    async (subName: string, nextEnabled: boolean) => {
      // Optimistic cache paint; the invalidate below lets backend truth win.
      queryClient.setQueryData<WebhooksResponse>(queryKey, current =>
        current
          ? {
              ...current,
              subscriptions: current.subscriptions.map(s => (s.name === subName ? { ...s, enabled: nextEnabled } : s))
            }
          : current
      )

      try {
        await setWebhookEnabled(subName, nextEnabled, backendProfile)

        if (!ownerActive.current) {
          return
        }

        notify({ kind: 'success', message: nextEnabled ? w.enabled(subName) : w.disabled(subName) })
        void reload(true)
      } catch (err) {
        if (!ownerActive.current) {
          return
        }

        await reload(true)
        notifyError(err, w.toggleFailed(subName, nextEnabled))
      }
    },
    [backendProfile, queryClient, queryKey, reload, w]
  )

  // ConfirmDialog owns the pending→done→close beat; throw to surface its inline
  // error and keep the dialog open. Success toast matches the cron delete idiom
  // (title + name).
  const handleDelete = useCallback(async () => {
    if (!pendingDelete) {
      return
    }

    try {
      await deleteWebhook(pendingDelete, backendProfile)

      if (!ownerActive.current) {
        return
      }

      notify({ kind: 'success', title: w.deleted, message: pendingDelete })
      void reload(true)
    } catch (err) {
      if (!ownerActive.current) {
        return
      }

      notifyError(err, w.deleteFailed(pendingDelete))
      throw err
    }
  }, [backendProfile, pendingDelete, reload, w])

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase()

    if (!q) {
      return subscriptions
    }

    return subscriptions.filter(s =>
      [s.name, s.description, s.deliver, ...s.events].filter(Boolean).some(v => v.toLowerCase().includes(q))
    )
  }, [query, subscriptions])

  // Detail always reflects a concrete sub: the explicitly selected one, else the
  // first visible row, so the right pane is never empty while subs exist.
  const selectedSub = useMemo(
    () => visible.find(s => s.name === selectedName) ?? visible[0] ?? null,
    [visible, selectedName]
  )

  const banners = (
    <>
      {!enabled && (
        <Alert className="mb-4" variant="warning">
          <Globe />
          <AlertTitle>{w.disabledTitle}</AlertTitle>
          <AlertDescription>
            <p>{w.disabledBody}</p>
            <Button className="mt-1" disabled={enabling} onClick={() => void handleEnable()} size="sm">
              <Globe />
              {enabling ? w.enabling : w.enable}
            </Button>
          </AlertDescription>
        </Alert>
      )}

      {restartNeeded && (
        <Alert className="mb-4" variant="warning">
          <AlertTriangle />
          <AlertDescription>
            <p>{restartError ?? w.restartNeeded}</p>
            <Button
              className="mt-1"
              disabled={restarting}
              onClick={() => void restartGatewayNow()}
              size="sm"
              variant="secondary"
            >
              <RefreshCw />
              {restarting ? w.restartingGateway : w.restartGateway}
            </Button>
          </AlertDescription>
        </Alert>
      )}
    </>
  )

  return (
    <Panel onClose={onClose}>
      <PanelHeader
        hideInClassic={loading || !subscriptions.length}
        // The redesign names the page, not a count ("Subscriptions (0)"); the list shows what exists.
        simplifiedTitle={frame.webhooksTitle}
        subtitle={w.hint}
        title={w.subscriptions(subscriptions.length)}
      />
      {loading ? (
        <PageLoader label={w.loading} />
      ) : subscriptions.length === 0 ? (
        <>
          {banners}
          <PanelEmpty
            action={
              <Button disabled={!enabled || enabling} onClick={() => setCreateOpen(true)} size="sm">
                <Plus />
                {w.newSubscription}
              </Button>
            }
            description={w.empty}
            icon="globe"
          />
        </>
      ) : (
        <>
          {banners}
          <PanelBody>
            <PanelList
              onSearchChange={setQuery}
              searchLabel={w.search}
              searchPlaceholder={w.search}
              searchValue={query}
            >
              {visible.map(sub => (
                <PanelListRow
                  active={selectedSub?.name === sub.name}
                  dotClassName={sub.enabled ? 'bg-ds-success' : 'bg-muted-foreground/50'}
                  key={sub.name}
                  menuItems={[
                    {
                      icon: sub.enabled ? 'circle-slash' : 'check',
                      label: sub.enabled ? w.disableRow : w.enableRow,
                      onSelect: () => void handleToggle(sub.name, !sub.enabled)
                    },
                    { icon: 'trash', label: w.delete, onSelect: () => setPendingDelete(sub.name), tone: 'danger' }
                  ]}
                  onSelect={() => setSelectedName(sub.name)}
                  title={sub.name}
                />
              ))}
              {visible.length === 0 && <p className="px-2 py-4 text-center text-xs text-muted-foreground">{w.empty}</p>}
              <PanelAddButton label={w.newSubscription} onClick={() => setCreateOpen(true)} />
            </PanelList>

            {selectedSub ? (
              <WebhookDetail routines={routines} sub={selectedSub} />
            ) : (
              <PanelEmpty description={w.empty} icon="search" />
            )}
          </PanelBody>
        </>
      )}

      <CreateWebhookDialog
        backendProfile={backendProfile}
        isActive={isOwnerActive}
        onClose={() => setCreateOpen(false)}
        onCreated={() => void reload(true)}
        open={createOpen}
        routineRoutesSupported={data?.cron_job_routes === true}
      />

      <ConfirmDialog
        busyLabel={w.deleting}
        cancelLabel={t.common.cancel}
        confirmLabel={w.delete}
        description={
          pendingDelete ? (
            <>
              {w.deleteDescPrefix}
              <span className="font-medium text-foreground">{pendingDelete}</span>
              {w.deleteDescSuffix}
            </>
          ) : null
        }
        destructive
        onClose={() => setPendingDelete(null)}
        onConfirm={handleDelete}
        open={pendingDelete !== null}
        title={w.deleteTitle}
      />
    </Panel>
  )
}

/** The routine a route runs, as the detail row names it: only a successful read may call it missing. */
function routineTargetLabel(routines: ProfileRoutines, routineId: string, t: ReturnType<typeof useI18n>['t']): string {
  if (routines.isError) {
    return t.webhooks.routine.listFailed
  }

  if (!routines.data) {
    return t.common.loading
  }

  const routine = routines.data.find((job: CronJob) => job.id === routineId)

  return routine ? routineTitle(routine) : t.webhooks.routine.missingRoutine(routineId)
}

function WebhookDetail({ routines, sub }: { routines: ProfileRoutines; sub: WebhookRoute }) {
  const { t } = useI18n()
  const w = t.webhooks
  const routineId = sub.cron_job

  // A route that runs a routine has no delivery of its own: the routine's applies.
  const target = routineId
    ? { label: w.routine.runsRoutine, value: routineTargetLabel(routines, routineId, t) }
    : { label: w.fieldDeliver, value: w.deliverOptions[sub.deliver] ?? sub.deliver }

  return (
    <PanelDetail>
      <header className="space-y-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h3 className="text-[0.95rem] font-semibold tracking-tight text-foreground">{sub.name}</h3>
          {sub.deliver_only && <PanelPill tone="warn">{w.deliverOnly}</PanelPill>}
        </div>

        <PanelMeta
          rows={[
            target,
            {
              label: w.fieldEvents,
              value:
                sub.events.length === 0 ? (
                  w.all
                ) : (
                  <span className="flex flex-wrap gap-1">
                    {sub.events.map(evt => (
                      <PanelPill key={evt}>{evt}</PanelPill>
                    ))}
                  </span>
                )
            },
            ...(sub.skills.length > 0
              ? [
                  {
                    label: w.fieldSkills,
                    value: (
                      <span className="flex flex-wrap gap-1">
                        {sub.skills.map(skill => (
                          <PanelPill key={skill}>{skill}</PanelPill>
                        ))}
                      </span>
                    )
                  }
                ]
              : [])
          ]}
        />
        {routineId && routines.isError && (
          <Button onClick={() => void routines.refetch()} size="xs" variant="secondary">
            {t.common.retry}
          </Button>
        )}

        <CopyValueRow copyLabel={w.copy} value={sub.url} />
      </header>

      {sub.description ? (
        <div className="space-y-1.5">
          <PanelSectionLabel>{w.fieldDescription}</PanelSectionLabel>
          <p className="text-xs leading-relaxed text-foreground/80">{sub.description}</p>
        </div>
      ) : null}

      {sub.prompt ? (
        <div className="space-y-1.5">
          <PanelSectionLabel>{routineId ? w.routine.eventContext : w.fieldPrompt}</PanelSectionLabel>
          <PanelBlock>{sub.prompt}</PanelBlock>
        </div>
      ) : null}
    </PanelDetail>
  )
}
