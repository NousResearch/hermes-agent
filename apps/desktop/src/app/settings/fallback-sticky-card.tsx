import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { deactivateFsss, getFsssStatus, saveFsssConfig } from '@/hermes'
import { useI18n } from '@/i18n'
import { isSubmitEnter } from '@/lib/ime'
import { notify, notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import type { FsssConfigUpdate } from '@/types/fsss'

import { invalidateHermesConfig } from '../hooks/use-config-record'

import { ListRow, ListRowSkeleton, ToggleRow } from './primitives'
import { useSettingsRequestScope } from './profile-scope'
import { SettingsCard, SettingsCardSkeleton, SettingsGroup } from './settings-card'

// FSSS — Fallback Server Sticky Session. The card's read/write surface is the
// `/api/fallback/sticky` endpoints over the `agent/fsss.py` state machine. The
// settings page's autosave writes a sparse diff of the fields edited there, so
// the two write paths never overlap; a save here invalidates the shared config
// record so the page revalidates behind its back.

const POLL_WHILE_ARMED_MS = 30_000

// Mirror of `agent/fsss.py::format_remaining` so the badge, the armed row and
// the backend's CLI notices spell the countdown identically ("5h 23m",
// "48m 02s", "50s").
function formatRemaining(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60

  if (hours) {
    return `${hours}h ${String(minutes).padStart(2, '0')}m`
  }

  if (minutes) {
    return `${minutes}m ${String(secs).padStart(2, '0')}s`
  }

  return `${secs}s`
}

/**
 * The "Fallback sticky session" card in Settings → Model, beside the fallback
 * chain: opt the feature in, tune the trigger/window, watch the armed window
 * count down, and clear it early. Values live in `fallback.sticky_session`
 * (`agent/fsss.py`); the armed state is machine-global.
 */
export function FallbackStickyCard() {
  const { t } = useI18n()
  const m = t.settings.model
  const redesign = usePortalShell()
  // Same scope shape as the fallback-chain field beside this card: the Model
  // page never provides a SettingsOwner, so requests ride the ambient route.
  const scope = useSettingsRequestScope(undefined)
  const queryClient = useQueryClient()
  const statusKey = scope ? ['fsss-status', scope.connectionId, scope.profile] : ['fsss-status']

  const statusQuery = useQuery({
    queryKey: statusKey,
    queryFn: () => getFsssStatus(scope),
    // The countdown only moves while a window is armed; poll then, not always.
    refetchInterval: query => (query.state.data?.active ? POLL_WHILE_ARMED_MS : false)
  })

  const status = statusQuery.data

  const saveMutation = useMutation({
    mutationFn: (update: FsssConfigUpdate) => saveFsssConfig(update, scope),
    onSuccess: data => {
      queryClient.setQueryData(statusKey, data)
      // The PUT rewrote fallback.sticky_session in config.yaml behind the
      // settings page's back; let its cached record revalidate.
      void invalidateHermesConfig(scope)
    },
    onError: error => {
      notifyError(error, m.fsssSaveFailed)
    }
  })

  const deactivateMutation = useMutation({
    mutationFn: () => deactivateFsss(scope),
    onSuccess: data => {
      queryClient.setQueryData(statusKey, data)
      notify({ kind: 'success', message: m.fsssDeactivated })
      void invalidateHermesConfig(scope)
    },
    onError: error => {
      notifyError(error, m.fsssDeactivateFailed)
    }
  })

  // Drafts stay null while untouched so the inputs follow the server value
  // (polls, other surfaces); a typed draft only commits on blur/Enter.
  const [triggerDraft, setTriggerDraft] = useState<null | string>(null)
  const [durationDraft, setDurationDraft] = useState<null | string>(null)

  const commitTrigger = () => {
    const draft = triggerDraft

    setTriggerDraft(null)

    if (draft === null || !status) {
      return
    }

    // Clamp like the neighbouring numeric rows (AutoArchive): a whole number
    // of failures, at least 1. An unparsable draft falls back to the floor.
    const applied = Math.max(1, Math.round(Number(draft) || 1))

    if (applied === status.trigger_failures) {
      return
    }

    saveMutation.mutate({ trigger_failures: applied })
  }

  const commitDuration = () => {
    const draft = durationDraft

    setDurationDraft(null)

    if (draft === null || !status) {
      return
    }

    const applied = Math.max(0.1, Number(draft) || 0.1)

    if (applied === status.duration_hours) {
      return
    }

    saveMutation.mutate({ duration_hours: applied })
  }

  if (statusQuery.isPending) {
    return (
      <SettingsGroup description={m.fsssDescription} id="setting-field-fallback.sticky_session" title={m.fsssTitle}>
        {redesign ? (
          <SettingsCardSkeleton rows={3} />
        ) : (
          <div className="grid gap-1">
            <ListRowSkeleton />
            <ListRowSkeleton />
            <ListRowSkeleton />
          </div>
        )}
      </SettingsGroup>
    )
  }

  // No status and no cached data (endpoint missing, first load failed): the
  // card degrades away instead of blocking the rest of the Model page.
  if (!status) {
    return null
  }

  const badge = status.active
    ? m.fsssArmedBadge(formatRemaining(status.remaining_seconds))
    : status.enabled
      ? m.fsssStateOn
      : m.fsssStateOff

  const unitClassName = 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'

  return (
    <SettingsGroup
      description={m.fsssDescription}
      id="setting-field-fallback.sticky_session"
      meta={badge}
      title={m.fsssTitle}
    >
      <SettingsCard classicClassName="grid gap-1" className="fsss-sticky-card">
        <ToggleRow
          checked={status.enabled}
          id="setting-field-fallback.sticky_session.enabled"
          label={m.fsssEnabled}
          onChange={on => saveMutation.mutate({ enabled: on })}
        />
        <ListRow
          action={
            <div className="flex items-center gap-2">
              <Input
                aria-label={m.fsssTriggerLabel}
                className="w-20"
                min={1}
                onBlur={commitTrigger}
                onChange={event => setTriggerDraft(event.target.value)}
                onKeyDown={event => {
                  if (isSubmitEnter(event)) {
                    event.currentTarget.blur()
                  }
                }}
                type="number"
                value={triggerDraft ?? String(status.trigger_failures)}
              />
              <span className={unitClassName}>{m.fsssTriggerUnit}</span>
            </div>
          }
          description={
            status.enabled && !status.active && status.consecutive_failures > 0
              ? m.fsssStreak(status.consecutive_failures, status.trigger_failures)
              : undefined
          }
          id="setting-field-fallback.sticky_session.trigger_failures"
          title={m.fsssTriggerLabel}
        />
        <ListRow
          action={
            <div className="flex items-center gap-2">
              <Input
                aria-label={m.fsssDurationLabel}
                className="w-20"
                min={0.1}
                onBlur={commitDuration}
                onChange={event => setDurationDraft(event.target.value)}
                onKeyDown={event => {
                  if (isSubmitEnter(event)) {
                    event.currentTarget.blur()
                  }
                }}
                step={0.1}
                type="number"
                value={durationDraft ?? String(status.duration_hours)}
              />
              <span className={unitClassName}>{m.fsssDurationUnit}</span>
            </div>
          }
          id="setting-field-fallback.sticky_session.duration_hours"
          title={m.fsssDurationLabel}
        />
        {status.active && (
          <ListRow
            action={
              <Button
                disabled={deactivateMutation.isPending}
                onClick={() => deactivateMutation.mutate()}
                size="sm"
                variant="outline"
              >
                {m.fsssDeactivate}
              </Button>
            }
            description={
              status.sticky_route
                ? m.fsssArmedRoute(status.sticky_route.provider, status.sticky_route.model)
                : undefined
            }
            hint={formatRemaining(status.remaining_seconds)}
            title={m.fsssArmedTitle}
          />
        )}
      </SettingsCard>
    </SettingsGroup>
  )
}