import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import type { PluginRecord } from '@/contrib/plugins-store'
import { useI18n } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import type { AgentPluginRow } from '@/store/agent-plugins'
import { notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'

/** An agent's installed package against the app's one copy of its desktop half, as display labels. */
export interface DesktopHalfMismatch {
  agent: string
  app: string
}

const shortSha = (sha: string) => sha.slice(0, 7)

/** Where the agent's package and the app's desktop copy differ: the `plugin.yaml` versions (the agent row
 *  and the copy's package marker), else the catalog commits when both name one. Null when they agree or
 *  either side cannot say, so the page never claims a difference it cannot see. */
export function desktopHalfMismatch(
  agent: AgentPluginRow | null | undefined,
  desktop: null | PluginRecord | undefined
): DesktopHalfMismatch | null {
  if (!agent?.has_desktop_half || !desktop?.packageName) {
    return null
  }

  if (agent.version && desktop.packageVersion && agent.version !== desktop.packageVersion) {
    return { agent: `v${agent.version}`, app: `v${desktop.packageVersion}` }
  }

  const agentSha = agent.installed_sha?.toLowerCase()
  const appSha = desktop.packageOrigin?.sha?.toLowerCase()

  return agentSha && appSha && agentSha !== appSha ? { agent: shortSha(agentSha), app: shortSha(appSha) } : null
}

interface DesktopHalfMismatchNoticeProps {
  agent: AgentPluginRow | null | undefined
  desktop: null | PluginRecord | undefined
  /** The agent's profile key, whose installed package "Use … in the app" copies; null is the window's agent. */
  profile: null | string
  /** The agent's display name. */
  agentLabel: string
  /** A native client can instead install the exact recorded Git tree. */
  remoteRepairAvailable?: boolean
}

/** The mismatch line and its one action. The action copies the agent's half over the app's through the
 *  same reconcile copy and marker, then reloads it: the app never switches copies by itself. A native
 *  window's remote backend keeps its packages on another machine, so it says so instead. */
export function DesktopHalfMismatchNotice({
  agent,
  agentLabel,
  desktop,
  profile,
  remoteRepairAvailable = false
}: DesktopHalfMismatchNoticeProps) {
  const { t } = useI18n()
  const p = t.skills.plugins
  // The Webapp's connection reads as remote, but its plugin folder and the agents' packages are on the
  // host that serves it, so the copy works there.
  const remote = useStore($connection)?.mode === 'remote' && !isBrowserHostedDesktop()
  const windowProfile = useStore($activeGatewayProfile)
  const [busy, setBusy] = useState(false)
  const mismatch = desktopHalfMismatch(agent, desktop)
  const adopt = window.hermesDesktop?.adoptDesktopHalf
  const adoptProfile = normalizeProfileKey(profile ?? windowProfile)
  // Asked only while there is a mismatch to act on.
  const refusal = useDesktopHalfRefusal(agent, mismatch ? desktop : null)
  // This agent's package is the one the app just refused: copying it would only be refused again.
  const refusedHere = refusal?.profile && normalizeProfileKey(refusal.profile) === adoptProfile ? refusal.reason : null

  if (!mismatch || !desktop?.packageName) {
    return null
  }

  const packageName = desktop.packageName

  const run = async () => {
    if (!adopt) {
      return
    }

    setBusy(true)

    try {
      await adopt({ name: packageName, profile: adoptProfile })
      // Loaded on use: the loader's module graph is the app's plugin host, not this row's.
      const { discoverRuntimePlugins } = await import('@/contrib/runtime-loader')
      await discoverRuntimePlugins()
      notify({ kind: 'success', message: p.desktopHalfInApp(desktop.name, mismatch.agent) })
    } catch (error) {
      notifyError(error, p.desktopHalfAdoptFailed(desktop.name))
    } finally {
      setBusy(false)
    }
  }

  return (
    <span
      className="mt-1 flex flex-wrap items-center gap-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)"
      data-testid={`desktop-half-mismatch-${packageName}`}
    >
      <span>{p.desktopHalfMismatch(agentLabel, mismatch.agent, mismatch.app)}</span>
      {remote || !adopt ? (
        remoteRepairAvailable ? null : (
          <Tip label={p.desktopHalfRemoteTip}>
            <span className="text-(--ui-text-tertiary)">{p.desktopHalfRemote}</span>
          </Tip>
        )
      ) : refusedHere ? (
        <Tip label={p.desktopHalfRefused(desktop.name, refusedHere)}>
          <span>
            <Button disabled size="xs" variant="outline">
              {p.useDesktopHalfInApp(mismatch.agent)}
            </Button>
          </span>
        </Tip>
      ) : (
        <Button disabled={busy} onClick={() => void run()} size="xs" variant="outline">
          {p.useDesktopHalfInApp(mismatch.agent)}
        </Button>
      )}
    </span>
  )
}

interface DesktopHalfRefusal {
  name: string
  profile?: string
  reason: string
}

let reportThisTick: null | Promise<DesktopHalfRefusal[]> = null

/** One reconcile for every notice that asks in the same commit: a Plugins page mounts a notice per
 *  package and the sheet two, and each pass is a full scan that queues behind the root's writer (adopts
 *  included). Only that commit shares it: a notice whose package moved later asks for a fresh pass. */
function refusedHalves(report: () => Promise<{ refused: DesktopHalfRefusal[] }>): Promise<DesktopHalfRefusal[]> {
  if (!reportThisTick) {
    reportThisTick = report().then(({ refused }) => refused)
    queueMicrotask(() => {
      reportThisTick = null
    })
  }

  return reportThisTick
}

/** The refusal the same reconcile an install runs names for this package, if any: asked when the sheet
 *  opens and again whenever either side moves (an update or rescan changes the agent's package or the
 *  app's copy), so a new refusal shows and a repaired package's goes while the sheet stays open. */
function useDesktopHalfRefusal(
  agent: AgentPluginRow | null | undefined,
  desktop: null | PluginRecord | undefined
): DesktopHalfRefusal | null {
  const packageName = desktop?.packageName
  const [refusal, setRefusal] = useState<DesktopHalfRefusal | null>(null)
  const sides = [agent?.version, agent?.installed_sha, desktop?.packageVersion, desktop?.packageOrigin?.sha].join('\n')

  useEffect(() => {
    const report = window.hermesDesktop?.reconcileDesktopPluginsReport

    setRefusal(null)

    if (!packageName || !report) {
      return
    }

    let live = true

    refusedHalves(report).then(
      refused => live && setRefusal(refused.find(entry => entry.name === packageName) ?? null),
      () => undefined
    )

    return () => {
      live = false
    }
  }, [packageName, sides])

  return refusal
}

/** Why the app's copy of a package did not take that package's update, for the detail sheet: a copy
 *  whose new half is refused stays as it is (ENGINEERING.md § Plugin scoping), so the refusal is the only
 *  sign the package moved on. */
export function DesktopHalfRefusalNotice({
  agent,
  desktop
}: {
  agent?: AgentPluginRow | null
  desktop: null | PluginRecord | undefined
}) {
  const { t } = useI18n()
  const refusal = useDesktopHalfRefusal(agent, desktop)

  if (!refusal || !desktop) {
    return null
  }

  return (
    <span
      className="mt-1 block text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)"
      data-testid={`desktop-half-refused-${desktop.packageName}`}
      role="status"
    >
      {t.skills.plugins.desktopHalfRefused(desktop.name, refusal.reason)}
    </span>
  )
}
