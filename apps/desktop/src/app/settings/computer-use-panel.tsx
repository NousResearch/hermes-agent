import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import {
  getActionStatus,
  getComputerUseStatus,
  grantComputerUsePermissions,
  type ProfileScope,
  saveHermesConfigRecord
} from '@/hermes'
import { useI18n } from '@/i18n'
import { AlertTriangle, Check, ExternalLink, Loader2, RefreshCw, X } from '@/lib/icons'
import { upsertDesktopActionTask } from '@/store/activity'
import { notify, notifyError } from '@/store/notifications'
import type { ComputerUseStatus, ComputerUseTarget } from '@/types/hermes'

import { Pill } from './primitives'

interface ComputerUsePanelProps {
  /** Re-read the parent toolset list after a permission/install change so the
   *  "Configured / Needs keys" pill stays in sync. */
  onConfiguredChange?: () => void
  /** Invalidate the sibling provider matrix after a target write succeeds. */
  onTargetChange?: () => void
  setupRevision?: number
  /** The exact Capabilities (connection, profile) scope this panel edits. */
  profile?: ProfileScope
}

// Per-OS one-liner shown when there's no TCC grant flow (Windows/Linux). macOS
// drives the permission rows instead, so it has no entry here.
const PLATFORM_NOTE: Record<string, string> = {
  linux: 'Drives your desktop via the X11/XWayland accessibility stack — no permission prompt.',
  win32: 'First run may trigger a Windows SmartScreen prompt for the cua-driver UIAccess worker — allow it.'
}

function platformLabel(platform: string): string {
  if (platform === 'windows' || platform === 'win32') {
    return 'Windows'
  }

  if (platform === 'linux') {
    return 'Linux'
  }

  if (platform === 'darwin' || platform === 'macos') {
    return 'macOS'
  }

  return platform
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
export function ComputerUsePanel({
  onConfiguredChange,
  onTargetChange,
  profile,
  setupRevision
}: ComputerUsePanelProps) {
  const { t } = useI18n()
  const [status, setStatus] = useState<ComputerUseStatus | null>(null)
  const [loading, setLoading] = useState(true)
  const [granting, setGranting] = useState(false)
  const [savingTarget, setSavingTarget] = useState(false)
  const activeRef = useRef(false)
  const requestGenerationRef = useRef(0)
  const scopeGenerationRef = useRef(0)

  const refresh = useCallback(async () => {
    const generation = ++requestGenerationRef.current

    try {
      const next = await getComputerUseStatus(profile)

      if (activeRef.current && generation === requestGenerationRef.current) {
        setStatus(next)
      }
    } catch (err) {
      if (activeRef.current && generation === requestGenerationRef.current) {
        notifyError(err, 'Could not read Computer Use status')
      }
    } finally {
      if (activeRef.current && generation === requestGenerationRef.current) {
        setLoading(false)
      }
    }
  }, [profile])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    scopeGenerationRef.current += 1
    activeRef.current = true
    setLoading(true)
    setStatus(null)
    setGranting(false)
    setSavingTarget(false)

    return () => {
      activeRef.current = false
      requestGenerationRef.current += 1
    }
  }, [refresh])

  useEffect(() => {
    void refresh()
  }, [refresh, setupRevision])

  const selectTarget = useCallback(
    async (target: ComputerUseTarget) => {
      if (target === (status?.target ?? 'auto')) {
        return
      }

      const scopeGeneration = scopeGenerationRef.current
      setSavingTarget(true)

      try {
        const saved = await saveHermesConfigRecord({ computer_use: { target } }, profile)

        if (!saved.ok) {
          throw new Error('Computer Use target was not saved')
        }

        if (!activeRef.current || scopeGeneration !== scopeGenerationRef.current) {
          return
        }

        onTargetChange?.()
        onConfiguredChange?.()
        await refresh()
      } catch (err) {
        if (activeRef.current && scopeGeneration === scopeGenerationRef.current) {
          notifyError(err, 'Could not save Computer Use target')
        }
      } finally {
        if (activeRef.current && scopeGeneration === scopeGenerationRef.current) {
          setSavingTarget(false)
        }
      }
    },
    [onConfiguredChange, onTargetChange, profile, refresh, status?.target]
  )

  const grant = useCallback(async () => {
    const scopeGeneration = scopeGenerationRef.current
    setGranting(true)

    try {
      const started = await grantComputerUsePermissions(profile)

      if (!activeRef.current || scopeGeneration !== scopeGenerationRef.current) {
        return
      }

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

        if (!activeRef.current || scopeGeneration !== scopeGenerationRef.current) {
          break
        }

        const polled = await getActionStatus(started.name, 200, profile)

        if (!activeRef.current || scopeGeneration !== scopeGenerationRef.current) {
          break
        }

        upsertDesktopActionTask(polled)

        if (!polled.running) {
          break
        }
      }

      if (activeRef.current && scopeGeneration === scopeGenerationRef.current) {
        await refresh()
        if (activeRef.current && scopeGeneration === scopeGenerationRef.current) onConfiguredChange?.()
      }
    } catch (err) {
      if (activeRef.current && scopeGeneration === scopeGenerationRef.current) {
        notifyError(err, 'Could not request permissions')
      }
    } finally {
      if (activeRef.current && scopeGeneration === scopeGenerationRef.current) {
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

  const selectedTarget = status.target ?? 'auto'
  const targetCopy = t.settings.computerUse

  const targetDescription: Record<ComputerUseTarget, string> = {
    auto: targetCopy.targetAutomaticDescription,
    windows: targetCopy.targetWindowsDescription,
    linux: targetCopy.targetLinuxDescription
  }

  const targetSelector = status.is_wsl === true && (
    <div className="grid gap-1 px-1">
      <span className="text-xs font-medium">{targetCopy.targetTitle}</span>
      <SegmentedControl
        disabled={savingTarget || granting}
        onChange={target => void selectTarget(target)}
        options={[
          { id: 'auto', label: targetCopy.targetAutomatic },
          { id: 'windows', label: targetCopy.targetWindows },
          { id: 'linux', label: targetCopy.targetLinux }
        ]}
        value={selectedTarget}
      />
      <p className="text-[0.7rem] text-muted-foreground">{targetDescription[selectedTarget]}</p>
    </div>
  )

  const driverDiagnostics = (status.driver_platform || status.driver_command || status.target_error) && (
    <div className="grid gap-0.5 px-1 text-[0.7rem] text-muted-foreground">
      {status.driver_platform && <p>{targetCopy.effectiveDriver(platformLabel(status.driver_platform))}</p>}
      {status.driver_command && (
        <p className="break-all">
          {targetCopy.driverCommand}: {status.driver_command}
        </p>
      )}
      {status.target_error && (
        <p>
          <AlertTriangle className="mr-1 inline size-3" />
          {status.target_error}
        </p>
      )}
    </div>
  )

  if (!status.platform_supported) {
    return (
      <div className="grid gap-2">
        {targetSelector}
        {driverDiagnostics}
        <p className="px-1 text-xs text-muted-foreground">
          Computer Use isn&apos;t supported on this platform ({status.platform}).
        </p>
      </div>
    )
  }

  if (!status.installed) {
    return (
      <div className="grid gap-2">
        {targetSelector}
        {driverDiagnostics}
        <p className="px-1 text-xs text-muted-foreground">
          Install the cua-driver backend below to drive this machine.
          {status.can_grant && ' Then grant Accessibility and Screen Recording here.'}
        </p>
      </div>
    )
  }

  const failingChecks = status.checks.filter(c => c.status !== 'ok')

  return (
    <div className="grid gap-2">
      {targetSelector}
      {driverDiagnostics}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="min-w-0">
          {status.can_grant ? (
            <p className="text-[0.72rem] text-muted-foreground">
              Grants attach to CuaDriver&apos;s own identity (com.trycua.driver), not Hermes — so the dialog is
              attributed to the process that drives your Mac.
            </p>
          ) : (
            <p className="text-[0.72rem] text-muted-foreground">{PLATFORM_NOTE[status.driver_platform === 'windows' ? 'win32' : status.platform] ?? ''}</p>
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

      {status.ready ? (
        <div className="flex items-center gap-1.5 px-1 text-xs text-muted-foreground">
          <Check className="size-3.5" />
          Computer Use is ready. Ask the agent to capture an app and click around.
        </div>
      ) : (
        status.can_grant && (
          <Button disabled={granting || savingTarget} onClick={() => void grant()} size="sm">
            {granting ? <Loader2 className="size-3.5 animate-spin" /> : <ExternalLink className="size-3.5" />}
            {granting ? 'Waiting for approval…' : 'Grant permissions'}
          </Button>
        )
      )}
    </div>
  )
}
