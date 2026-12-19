import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  getActionStatus,
  getComputerUseStatus,
  grantComputerUsePermissions,
  type ProfileScope,
  setComputerUseAppAccess,
  setComputerUseReadOnlySession
} from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertTriangle, Check, ExternalLink, Loader2, RefreshCw, X } from '@/lib/icons'
import { upsertDesktopActionTask } from '@/store/activity'
import { notify, notifyError } from '@/store/notifications'
import type { ComputerUseAppAccess, ComputerUseStatus } from '@/types/hermes'

import { Pill } from './primitives'

interface ComputerUsePanelProps {
  /** Re-read the parent toolset list after a permission/install change so the
   *  "Configured / Needs keys" pill stays in sync. */
  onConfiguredChange?: () => void
  profile?: ProfileScope
}

// Per-OS one-liner shown when there's no TCC grant flow (Windows/Linux). macOS
// drives the permission rows instead, so it has no entry here.
const PLATFORM_NOTE: Record<string, string> = {
  linux: 'Drives your desktop via the X11/XWayland accessibility stack — no permission prompt.',
  win32: 'First run may trigger a Windows SmartScreen prompt for the cua-driver UIAccess worker — allow it.'
}

function tone(granted: boolean | null) {
  return granted === true ? 'primary' : 'muted'
}

function GrantIcon({ granted }: { granted: boolean | null }) {
  const Icon = granted === true ? Check : granted === false ? X : AlertTriangle

  return <Icon className="size-3" />
}

function PermissionRow({ granted, label, hint }: { granted: boolean | null; label: string; hint: string }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-background/55 p-2.5">
      <div className="min-w-0">
        <span className="text-sm font-medium">{label}</span>
        <p className="mt-0.5 text-[0.7rem] text-muted-foreground">{hint}</p>
      </div>
      <Pill tone={tone(granted)}>
        <GrantIcon granted={granted} />
        {granted === true ? 'Granted' : granted === false ? 'Not granted' : 'Unknown'}
      </Pill>
    </div>
  )
}

/**
 * Explicit restricted profile mode (`computer_use.read_only_session`). Turning it
 * on applies to new chats; turning it off is a reviewed step that names what new
 * chats get back, and running chats keep the restriction until they end.
 */
function ReadOnlySessionRow({
  access,
  onChange,
  profile
}: {
  access: ComputerUseAppAccess
  onChange: (next: ComputerUseAppAccess) => void
  profile?: ProfileScope
}) {
  const { t } = useI18n()
  const copy = t.settings.computerUse.appAccess
  const [saving, setSaving] = useState(false)
  const [reviewing, setReviewing] = useState(false)
  const on = access.read_only_session === true

  const save = useCallback(
    async (enabled: boolean) => {
      setSaving(true)

      try {
        onChange((await setComputerUseReadOnlySession(enabled, profile)).app_access)
        setReviewing(false)
      } catch (err) {
        notifyError(err, copy.sessionSaveFailed)
      } finally {
        setSaving(false)
      }
    },
    [copy.sessionSaveFailed, onChange, profile]
  )

  return (
    <div className="grid gap-1.5 border-b border-border/50 pb-2" data-slot="computer-use-read-only-session">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <span className="flex items-center gap-2 text-sm font-medium">
            {copy.sessionTitle}
            {on && <Pill tone="primary">{copy.readOnly}</Pill>}
          </span>
          <p className="mt-0.5 text-[0.7rem] text-muted-foreground">{copy.sessionDescription}</p>
        </div>
        {!reviewing && (
          <Button
            disabled={saving}
            onClick={() => (on ? setReviewing(true) : void save(true))}
            size="sm"
            variant={on ? 'text' : 'secondary'}
          >
            {on ? copy.sessionTurnOff : copy.sessionTurnOn}
          </Button>
        )}
      </div>
      {on && (access.withheld_toolsets?.length ?? 0) > 0 && (
        <p className="text-[0.7rem] text-muted-foreground">
          {copy.sessionWithheld} {[...(access.withheld_toolsets ?? []), 'write_file', 'patch'].join(', ')}
        </p>
      )}
      {reviewing && (
        <div className="grid gap-2 rounded-md bg-muted/40 p-2" data-slot="computer-use-read-only-session-review">
          <p className="text-[0.7rem]">
            <AlertTriangle className="mr-1 inline size-3" />
            {copy.sessionReview}
          </p>
          <div className="flex flex-wrap gap-2">
            <Button disabled={saving} onClick={() => void save(false)} size="sm" variant="destructive">
              {copy.sessionConfirmOff}
            </Button>
            <Button disabled={saving} onClick={() => setReviewing(false)} size="sm" variant="text">
              {copy.sessionKeep}
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}

/**
 * Per-profile app access: apps the agent may capture but never drive. Enforced by
 * Hermes's computer_use dispatch, so it sits apart from the OS permission rows.
 * Adding a rule is only offered when no enabled toolset can control apps another
 * way (the backend reports those as `bypass_toolsets`).
 */
function AppAccessSection({
  access,
  onChange,
  profile
}: {
  access: ComputerUseAppAccess
  onChange: (next: ComputerUseAppAccess) => void
  profile?: ProfileScope
}) {
  const { t } = useI18n()
  const copy = t.settings.computerUse.appAccess
  const [draft, setDraft] = useState('')
  const [saving, setSaving] = useState(false)
  const enforceable = access.bypass_toolsets.length === 0

  const save = useCallback(
    async (app: string, mode: 'read' | 'interact') => {
      setSaving(true)

      try {
        const res = await setComputerUseAppAccess(app, mode, profile)
        onChange(res.app_access)

        if (mode === 'read') {
          setDraft('')
        }
      } catch (err) {
        notifyError(err, copy.saveFailed)
      } finally {
        setSaving(false)
      }
    },
    [copy.saveFailed, onChange, profile]
  )

  return (
    <div className="grid gap-2 rounded-lg bg-background/55 p-2.5" data-slot="computer-use-app-access">
      <ReadOnlySessionRow access={access} onChange={onChange} profile={profile} />
      <div className="min-w-0">
        <span className="text-sm font-medium">{copy.title}</span>
        <p className="mt-0.5 text-[0.7rem] text-muted-foreground">{copy.description}</p>
      </div>

      {access.read_only.length === 0 ? (
        <p className="text-[0.7rem] text-muted-foreground">{copy.empty}</p>
      ) : (
        <ul className="grid gap-1">
          {access.read_only.map(app => (
            <li className="flex flex-wrap items-center justify-between gap-2" data-app={app.toLowerCase()} key={app}>
              <span className="flex min-w-0 items-center gap-2 text-sm">
                <span className="truncate">{app}</span>
                <Pill tone="primary">{copy.readOnly}</Pill>
              </span>
              <Button disabled={saving} onClick={() => void save(app, 'interact')} size="sm" variant="text">
                {copy.allowInteraction}
              </Button>
            </li>
          ))}
        </ul>
      )}

      {access.unsupported.length > 0 && (
        <p className="text-[0.7rem] text-muted-foreground">
          <AlertTriangle className="mr-1 inline size-3" />
          {copy.unsupported}: {access.unsupported.join(', ')}
        </p>
      )}

      {enforceable ? (
        <form
          className="flex flex-wrap items-center gap-2"
          onSubmit={event => {
            event.preventDefault()

            if (draft.trim()) {
              void save(draft.trim(), 'read')
            }
          }}
        >
          <Input
            aria-label={copy.placeholder}
            className="h-8 max-w-60 text-sm"
            disabled={saving}
            onChange={event => setDraft(event.target.value)}
            placeholder={copy.placeholder}
            value={draft}
          />
          <Button disabled={saving || !draft.trim()} size="sm" type="submit">
            {copy.add}
          </Button>
        </form>
      ) : (
        <p className="text-[0.7rem] text-muted-foreground" data-slot="computer-use-app-access-bypass">
          <AlertTriangle className="mr-1 inline size-3" />
          {copy.bypass} {access.bypass_toolsets.join(', ')}
        </p>
      )}

      <p className="text-[0.68rem] text-muted-foreground/80">{copy.relaunch}</p>
    </div>
  )
}

/**
 * Cross-platform Computer Use preflight card.
 *
 * cua-driver runs on macOS, Windows, and Linux, but readiness differs: macOS
 * needs two TCC grants (Accessibility + Screen Recording) that attach to
 * cua-driver's own `com.trycua.driver` identity — not Hermes — and are
 * requested via `cua-driver permissions grant` (dialog attributed to
 * CuaDriver). Windows/Linux have no TCC toggles, so readiness is driver health
 * from `cua-driver doctor`. The backend folds both into one `ready` signal.
 *
 * Binary install/upgrade stays in the cua-driver provider's post-setup runner
 * below this card (the generic ToolsetConfigPanel).
 */
export function ComputerUsePanel({ onConfiguredChange, profile }: ComputerUsePanelProps) {
  const { t } = useI18n()
  const [status, setStatus] = useState<ComputerUseStatus | null>(null)
  const [loading, setLoading] = useState(true)
  const [granting, setGranting] = useState(false)
  const activeRef = useRef(false)

  const refresh = useCallback(async () => {
    try {
      setStatus(await getComputerUseStatus(profile))
    } catch (err) {
      notifyError(err, 'Could not read Computer Use status')
    } finally {
      setLoading(false)
    }
  }, [profile])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    activeRef.current = true
    void refresh()

    return () => void (activeRef.current = false)
  }, [refresh])

  const grant = useCallback(async () => {
    setGranting(true)

    try {
      const started = await grantComputerUsePermissions(profile)

      if (!started.ok) {
        notifyError(new Error('spawn failed'), 'Could not request permissions')

        return
      }

      notify({
        kind: 'info',
        title: 'Approve in System Settings',
        message: 'macOS will show a permission dialog attributed to CuaDriver. Approve it, then return here.'
      })

      // The driver waits for the user to flip the switch — poll until it exits.
      for (let attempt = 0; attempt < 150 && activeRef.current; attempt += 1) {
        await new Promise(resolve => window.setTimeout(resolve, 1500))

        if (!activeRef.current) {
          break
        }

        const polled = await getActionStatus(started.name, 200, profile)
        upsertDesktopActionTask(polled)

        if (!polled.running) {
          break
        }
      }

      if (activeRef.current) {
        await refresh()
        onConfiguredChange?.()
      }
    } catch (err) {
      if (activeRef.current) {
        notifyError(err, 'Could not request permissions')
      }
    } finally {
      if (activeRef.current) {
        setGranting(false)
      }
    }
  }, [onConfiguredChange, profile, refresh])

  if (loading) {
    return (
      <div className="flex items-center gap-2 px-1 text-xs text-muted-foreground">
        <Loader2 className="size-3.5 animate-spin" />
        Checking Computer Use status…
      </div>
    )
  }

  if (!status) {
    return null
  }

  if (!status.platform_supported) {
    return (
      <p className="px-1 text-xs text-muted-foreground">
        Computer Use isn&apos;t supported on this platform ({status.platform}).
      </p>
    )
  }

  const appAccess = status.app_access && (
    <AppAccessSection
      access={status.app_access}
      onChange={next => setStatus(prev => (prev ? { ...prev, app_access: next } : prev))}
      profile={profile}
    />
  )

  if (!status.installed) {
    return (
      <div className="grid gap-2">
        <p className="px-1 text-xs text-muted-foreground">
          Install the cua-driver backend below to drive this machine.
          {status.can_grant && ' Then grant Accessibility and Screen Recording here.'}
        </p>
        {appAccess}
      </div>
    )
  }

  const failingChecks = status.checks.filter(c => c.status !== 'ok')

  return (
    <div className="grid gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="min-w-0">
          {status.can_grant ? (
            <p className="text-[0.72rem] text-muted-foreground">
              Grants attach to CuaDriver&apos;s own identity (com.trycua.driver), not Hermes — so the dialog is
              attributed to the process that drives your Mac.
            </p>
          ) : (
            <p className="text-[0.72rem] text-muted-foreground">{PLATFORM_NOTE[status.platform] ?? ''}</p>
          )}
          {status.version && <p className="text-[0.68rem] text-muted-foreground/80">{status.version}</p>}
        </div>
        <Button onClick={() => void refresh()} size="sm" variant="text">
          <RefreshCw className="size-3.5" />
          Recheck
        </Button>
      </div>

      {status.can_grant ? (
        <>
          <PermissionRow
            granted={status.accessibility}
            hint="Lets cua-driver post clicks, keystrokes, and read the accessibility tree."
            label={t.settings.computerUse.accessibility}
          />
          <PermissionRow
            granted={status.screen_recording}
            hint="Lets cua-driver capture screenshots of app windows."
            label={t.settings.computerUse.screenRecording}
          />
        </>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-background/55 p-2.5">
          <span className="text-sm font-medium">{t.settings.computerUse.driverHealth}</span>
          <Pill tone={tone(status.ready)}>
            <GrantIcon granted={status.ready} />
            {status.ready === true ? 'Ready' : status.ready === false ? 'Not ready' : 'Unknown'}
          </Pill>
        </div>
      )}

      {failingChecks.map(c => (
        <p className="px-1 text-[0.7rem] text-muted-foreground" key={c.label}>
          <AlertTriangle className="mr-1 inline size-3" />
          {c.label}: {c.message}
        </p>
      ))}

      {status.error && (
        <p className="px-1 text-[0.7rem] text-muted-foreground">
          <AlertTriangle className="mr-1 inline size-3" />
          {status.error}
        </p>
      )}

      {appAccess}

      {status.ready ? (
        <div className="flex items-center gap-1.5 px-1 text-xs text-muted-foreground">
          <Check className="size-3.5" />
          Computer Use is ready. Ask the agent to capture an app and click around.
        </div>
      ) : (
        status.can_grant && (
          <Button disabled={granting} onClick={() => void grant()} size="sm">
            {granting ? <Loader2 className="size-3.5 animate-spin" /> : <ExternalLink className="size-3.5" />}
            {granting ? 'Waiting for approval…' : 'Grant permissions'}
          </Button>
        )
      )}
    </div>
  )
}
