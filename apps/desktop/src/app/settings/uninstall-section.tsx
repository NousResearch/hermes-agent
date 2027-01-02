import { type ReactElement, useContext, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import type { DesktopUninstallMode, DesktopUninstallResult, DesktopUninstallSummary } from '@/global'
import { useI18n } from '@/i18n'
import { AlertTriangle, Loader2, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { SectionHeading, SettingsBreadcrumbContext } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'

interface ModeOption {
  mode: DesktopUninstallMode
  title: string
  description: string
  /** Shown in the confirm step so people know exactly what disappears. */
  consequence: string
  /** True when the option removes the Python agent (hidden if no agent). */
  needsAgent: boolean
}

function removalSteps(
  summary: DesktopUninstallSummary,
  copy: ReturnType<typeof useI18n>['t']['settings']['nativeRemoval']
) {
  const step = summary.native_removal

  if (!step || !Object.hasOwn(copy, step.kind)) {
    return summary.native_removal_instructions
  }

  switch (step.kind) {
    case 'mac':
      return copy.mac(step.bundle, step.folder)
    case 'appImage':
    case 'directory':
      return copy[step.kind](step.path)
    default:
      return copy[step.kind]
  }
}

export function UninstallSection(): ReactElement | null {
  const hasBreadcrumb = useContext(SettingsBreadcrumbContext)
  const redesign = usePortalShell()
  const { t } = useI18n()
  const u = t.settings.uninstallSection

  const options: ModeOption[] = [
    {
      mode: 'gui',
      title: u.options.gui.title,
      description: u.options.gui.description,
      consequence: u.options.gui.consequence,
      needsAgent: false
    },
    {
      mode: 'lite',
      title: u.options.lite.title,
      description: u.options.lite.description,
      consequence: u.options.lite.consequence,
      needsAgent: true
    },
    {
      mode: 'full',
      title: u.options.full.title,
      description: u.options.full.description,
      consequence: u.options.full.consequence,
      // full removes the agent (and user data), so it's an agent-removing option:
      // hide it on a lite client with no local agent, same as lite. A lite client
      // connecting to a remote backend has no local agent OR local user data the
      // GUI installed, so gui-only is the correct (and only) option there.
      needsAgent: true
    }
  ]

  const [summary, setSummary] = useState<DesktopUninstallSummary | null>(null)
  const [pending, setPending] = useState<DesktopUninstallMode | null>(null)
  const [running, setRunning] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  useEffect((): (() => void) | undefined => {
    let alive: boolean = true
    const bridge: Window['hermesDesktop']['uninstall'] | undefined = window.hermesDesktop?.uninstall

    if (!bridge) {
      return
    }

    void bridge
      .summary()
      .then((result: DesktopUninstallSummary): void => {
        if (alive) {
          setSummary(result)
        }
      })
      .catch((): void => {
        // A failed ownership probe must not offer a destructive fallback.
        if (alive) {
          setSummary(null)
        }
      })

    return (): void => {
      alive = false
    }
  }, [])

  const bridge: Window['hermesDesktop']['uninstall'] | undefined = window.hermesDesktop?.uninstall

  if (!bridge || !summary) {
    return null
  }

  if (!summary.code_removal_allowed) {
    // The OS or package manager owns removal; show how, never a destructive fallback.
    if (!summary.native_removal_instructions) {
      return null
    }

    return (
      <SettingsGroup title={u.uninstallHermes}>
        <SettingsCard classicClassName={cn('mx-auto w-full max-w-2xl', !hasBreadcrumb && 'mt-8')}>
          {!redesign && <SectionHeading icon={AlertTriangle} page title={u.uninstallHermes} />}
          <div
            className={cn(
              'flex flex-col gap-2',
              redesign ? 'global-settings-card-body' : 'rounded-xl border border-border/60 bg-background/40 px-4 py-3'
            )}
          >
            <p className="text-xs text-muted-foreground">{u.managedBody}</p>
            <p className="text-sm font-medium">{removalSteps(summary, t.settings.nativeRemoval)}</p>
            <p className="text-xs text-muted-foreground">{u.dataKept(summary.hermes_home)}</p>
            {summary.platform === 'win32' && (
              <div className="mt-1">
                <Button onClick={(): void => void bridge.openAppsSettings()} size="sm" variant="outline">
                  {u.openAppsSettings}
                </Button>
              </div>
            )}
          </div>
        </SettingsCard>
      </SettingsGroup>
    )
  }

  // An owned GUI can remain after its local agent has been removed.
  const agentInstalled: boolean = summary.agent_installed
  const visibleOptions: ModeOption[] = options.filter((opt: ModeOption): boolean => agentInstalled || !opt.needsAgent)

  const handleConfirm: () => Promise<void> = async (): Promise<void> => {
    if (!pending) {
      return
    }

    setRunning(true)
    setError(null)

    try {
      const result: DesktopUninstallResult = await bridge.run(pending)

      if (!result.ok) {
        setError(result.message || result.error || u.couldNotStart)
        setRunning(false)
        setPending(null)
      }
      // On success the app quits shortly; keep the spinner up until it does.
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setRunning(false)
      setPending(null)
    }
  }

  const pendingOption: ModeOption | null = options.find((opt: ModeOption): boolean => opt.mode === pending) ?? null

  return (
    <SettingsGroup title={t.settings.uninstallSection.dangerZone}>
      <SettingsCard classicClassName={cn('mx-auto w-full max-w-2xl', !hasBreadcrumb && 'mt-8')}>
        {!redesign && <SectionHeading icon={AlertTriangle} page title={t.settings.uninstallSection.dangerZone} />}
        <div className={cn(redesign ? 'global-settings-card-body' : 'rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3')}>
        {pendingOption ? (
          <div>
            <p className="text-sm font-medium text-destructive">{t.settings.uninstallSection.confirmUninstall}</p>
            <p className="mt-1 text-xs text-muted-foreground">{u.confirmBody(pendingOption.consequence)}</p>
            {summary?.running_app_path && (
              <p className="mt-1 font-mono text-[0.68rem] text-muted-foreground/60">
                {u.appLabel} {summary.running_app_path}
              </p>
            )}
            {error && <p className="mt-2 text-xs text-destructive">{error}</p>}
            <div className="mt-3 flex flex-wrap items-center justify-end gap-3">
              <Button disabled={running} onClick={(): void => setPending(null)} size="sm" variant="text">
                {t.common.cancel}
              </Button>
              <Button disabled={running} onClick={(): void => void handleConfirm()} size="sm" variant="destructive">
                {running && <Loader2 className="size-3 animate-spin" />}
                {running ? u.uninstalling : u.yesUninstall}
              </Button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            <p className="text-sm font-medium">{t.settings.uninstallSection.uninstallHermes}</p>
            <p className="text-xs text-muted-foreground">{u.chooseHowMuch}</p>
            <div className="mt-1 flex flex-col gap-2">
              {visibleOptions.map((opt: ModeOption): ReactElement => (
                <button
                  className={cn(
                    'flex items-start gap-3 rounded-lg border border-border/60 bg-background/40 px-3 py-2.5 text-left transition',
                    'hover:border-destructive/40 hover:bg-destructive/5'
                  )}
                  key={opt.mode}
                  onClick={(): void => {
                    setError(null)
                    setPending(opt.mode)
                  }}
                  type="button"
                >
                  <Trash2 className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
                  <span className="min-w-0">
                    <span className="block text-sm font-medium text-foreground">{opt.title}</span>
                    <span className="mt-0.5 block text-xs text-muted-foreground">{opt.description}</span>
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}
        </div>
      </SettingsCard>
    </SettingsGroup>
  )
}
