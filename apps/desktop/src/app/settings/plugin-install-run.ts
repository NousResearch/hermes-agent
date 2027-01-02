import { getMessagingPlatforms } from '@/api/messaging'
import { enableCatalogDesktopPlugin, enablePackageDesktopHalf } from '@/contrib/plugins-store'
import { discoverRuntimePlugins } from '@/contrib/runtime-loader'
import type { useI18n } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import {
  type AgentPluginInspection,
  type AgentPluginInstallResult,
  type AgentPluginLiveNow,
  type DesktopHalfInstallResult,
  type GatewayRequest,
  installAgentPlugin,
  installDesktopPluginHalf,
  loadAgentPlugins,
  type PluginCapabilityConsent
} from '@/store/agent-plugins'
import { type NotificationInput, notify } from '@/store/notifications'
import type { PluginInstallRequest } from '@/store/plugin-install-request'

import { openPluginCredentialSettings } from './plugin-credential-setup'

export type ProbeResult = Awaited<ReturnType<NonNullable<NonNullable<Window['hermesDesktop']>['probePluginRepo']>>> &
  Pick<AgentPluginInspection, 'capabilities'>

export type InstallModalCopy = ReturnType<typeof useI18n>['t']['settings']['plugins']['installModal']

export interface InstallComponents {
  agent: boolean
  desktop: boolean
}

const HINT_COMPONENTS = {
  agent: probe => ({ agent: probe.agent, desktop: false }),
  both: probe => ({ agent: probe.agent, desktop: probe.desktop }),
  desktop: probe => ({ agent: false, desktop: probe.desktop })
} satisfies Record<'agent' | 'both' | 'desktop', (probe: ProbeResult) => InstallComponents>

/** Whether this app can put a desktop half down. Native Desktop clones or copies one in Electron; the
 *  browser-hosted app has no disk of its own, so the host that serves it clones one there
 *  (`plugins.manage install_desktop`) and the Webapp's loader picks it up. */
export function desktopInstallSupported(): boolean {
  return Boolean(window.hermesDesktop?.installDesktopPlugin) || isBrowserHostedDesktop()
}

/** What an install puts down: every half the repository has, narrowed by a legacy deep link or by
 *  "install the agent half here" (whose desktop half is already loaded), and by what this app can install. */
export function installComponents(
  request: PluginInstallRequest,
  probe: ProbeResult,
  desktopSupported = desktopInstallSupported()
): InstallComponents {
  const wanted = HINT_COMPONENTS[request.legacyHint ?? 'both'](probe)

  return { agent: wanted.agent, desktop: wanted.desktop && desktopSupported }
}

/** A desktop half the request wants that this app cannot install: skipped and said so, never reported done. */
export function skipsDesktopHalf(request: PluginInstallRequest, probe: ProbeResult): boolean {
  return installComponents(request, probe, true).desktop && !installComponents(request, probe).desktop
}

/** A unified package installed into a local backend carries its own desktop half; the app copies that half
 *  out of the package folder. A browser tab's backend is the host that serves it, so the package lands on
 *  the disk the tab's plugins load from and that host copies the half the same way: one checkout, never a
 *  second clone racing its scan. Only native Desktop on a remote backend (whose plugins/ folder this
 *  machine cannot read) or a desktop-only repo needs a separate desktop clone. */
export function desktopHalfFromPackage(components: InstallComponents, remote: boolean): boolean {
  return components.agent && (!remote || isBrowserHostedDesktop())
}

export interface InstallPlan {
  request: PluginInstallRequest
  probe: ProbeResult
  profile: string
  enable: boolean
  force: boolean
  ref?: string
  remote: boolean
  /** The user chose "Install anyway" on a backend that cannot hold the agent half to the reviewed commit. */
  withoutReviewedCommit?: boolean
  capabilityConsent?: PluginCapabilityConsent
}

export function capabilityPinMismatch(probe: ProbeResult | null, pin: string): boolean {
  return Boolean(probe?.ok && pin && pin !== probe.sha)
}

export function pinInspectionFailure(
  probe: ProbeResult | null,
  pin: string,
  reason: string | null,
  copy: { pinInspectionFailed: (pin: string, reason: string) => string; pinInspectionMismatch: (pin: string) => string }
): string | null {
  if (reason) {
    return pin ? copy.pinInspectionFailed(pin, reason) : reason
  }

  return capabilityPinMismatch(probe, pin) ? copy.pinInspectionMismatch(pin) : null
}

export function capabilityReviewMatches(detected: ProbeResult, shown: ProbeResult | null): boolean {
  return (
    !detected.capabilities || (shown?.capabilities?.hash === detected.capabilities.hash && shown.sha === detected.sha)
  )
}

export function reviewedCapabilityConsent(probe: ProbeResult): PluginCapabilityConsent | undefined {
  if (!probe.capabilities || !probe.sha) {
    return undefined
  }

  return { sha: probe.sha, hash: probe.capabilities.hash }
}

export interface InstallDeps {
  copy: InstallModalCopy
  navigate: (to: string) => void
  /** A host offering inline credential setup can take over just this reminder. Its click goes straight to
   *  `navigate`, which must reach the owner the plugin was installed for: such a host may be gone by then
   *  (its `onMachine` false), and the open machine's messaging catalog is not that owner's. */
  onMissingEnv?: (notice: NotificationInput) => void
  /** Whether the machine the user clicked Install on is still the connected one: once they switch, no later
   *  step (the desktop half, the inventory refresh) reaches the new machine. */
  onMachine: () => boolean
  requestGateway: GatewayRequest
}

/** `deps` whose requester refuses every call once the user switched machines mid-install. */
function onMachineOnly(deps: InstallDeps): InstallDeps {
  const { copy, onMachine, requestGateway } = deps

  const guarded = <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number): Promise<T> =>
    onMachine() ? requestGateway<T>(method, params, timeoutMs) : Promise.reject(new Error(copy.desktopFailed))

  return { ...deps, requestGateway: Object.assign(guarded, { ownerKey: requestGateway.ownerKey }) }
}

/** Refresh the inventory of the machine the install ran on; another machine's inventory is not this install's. */
function refreshInventory(plan: InstallPlan, deps: InstallDeps): Promise<boolean | undefined> {
  return deps.onMachine() ? loadAgentPlugins(deps.requestGateway, plan.profile) : Promise.resolve(undefined)
}

/** `stale`: a half was refused because the source left the commit the dialog showed. Retrying would resend
 *  that commit and fail forever, so the dialog reads the source again and shows the new commit first.
 *  `partial`: the agent half installed at the reviewed commit, then the desktop half was refused because the
 *  source left it; only a replacement of both halves may follow. `needsConfirm`: the backend cannot hold the
 *  install to the reviewed commit and installed nothing; the user decides whether to install anyway. */
export type InstallOutcome =
  | { canForce?: boolean; error: string; status: 'failed' }
  | { error: string; status: 'partial' }
  | { error: string; status: 'stale' }
  | { status: 'done'; restartRequired?: true }
  | { status: 'needsConfirm' }
  | { status: 'uncertain' }

interface Report {
  errors: string[]
  successes: string[]
  /** A half was refused on the backend's or Electron's structured source-moved marker. */
  sourceMoved: boolean
  /** The desktop half was refused because a plugin of that name is installed: Force replaces it. */
  exists: boolean
}

/** What an agent-plugin install made usable, as toast fragments ("12 tools connected", ...). */
function installOutcome(m: InstallModalCopy, live: AgentPluginLiveNow, nextChat: boolean): string[] {
  const tools = live.mcpServers.reduce((n, server) => n + (server.connected ? server.tools.length : 0), 0)

  return [
    ...(tools > 0 ? [m.toolsConnected(tools)] : []),
    ...(live.skills.length > 0 ? [m.skillsReady(live.skills)] : []),
    ...(nextChat ? [m.nextChat] : [])
  ]
}

const keysPageFor = (key: string) => `/settings?tab=keys&key=${encodeURIComponent(key)}`

/** Where a missing key can be entered: a messaging platform's own sheet when the key belongs to one (Tools
 *  & Keys leaves messaging keys out of its list, so its deep link finds no card there), else that page's
 *  credential card. The catalog is read on click: an unreadable one keeps the keys page. */
async function missingKeyPage(key: string, profile: string): Promise<string> {
  const keysPage = keysPageFor(key)

  try {
    const { platforms } = await getMessagingPlatforms(profile)
    const platform = platforms.find(entry => entry.env_vars.some(variable => variable.key === key))

    return platform
      ? `/connections?tab=messaging&platform=${encodeURIComponent(platform.id)}&agentProfile=${encodeURIComponent(profile)}`
      : keysPage
  } catch {
    return keysPage
  }
}

function notifyAgentFollowUps(
  result: AgentPluginInstallResult,
  name: string,
  profile: string,
  deps: InstallDeps
): void {
  const missingEnv = result.missingEnv ?? []
  const firstVar = missingEnv[0]

  if (firstVar) {
    const remind = deps.onMissingEnv ?? notify
    remind({
      kind: 'warning',
      message: deps.copy.missingEnv(name, missingEnv.join(', ')),
      // Prefer a complete plugin schema, then the existing messaging/key route.
      action: {
        label: deps.copy.missingEnvAction,
        onClick: async () => {
          if (deps.onMissingEnv) {
            deps.navigate(keysPageFor(firstVar))

            return
          }

          if (!deps.onMachine()) {
            return
          }

          const route = window.location.hash
          await openPluginCredentialSettings(result.pluginName, missingEnv, profile, {
            ...deps,
            onMachine: () => deps.onMachine() && window.location.hash === route,
            fallbackRoute: missingKeyPage
          })
        }
      }
    })
  }

  for (const warning of result.warnings ?? []) {
    notify({ kind: 'warning', durationMs: 0, message: warning })
  }
}

/** The commit the dialog showed, which both halves are held to: a branch that moved, or a catalog entry
 *  re-pinned, since must not install a tree nobody reviewed. A catalog pick shows its reviewed pin
 *  (`request.sha`), unless the backend read the entry at that pin (`probe.catalogPin`: the browser-hosted
 *  app), whose commit a re-inspection re-reads. Electron's probe reads the pin's peeled commit, while the
 *  pin itself may name a tag object. */
export function reviewedCommit({ probe, request }: Pick<InstallPlan, 'probe' | 'request'>): string | undefined {
  return !request.catalogName || probe.catalogPin ? probe.sha : request.sha
}

async function installAgentHalf(plan: InstallPlan, deps: InstallDeps, report: Report) {
  const { request } = plan

  const result = await installAgentPlugin(deps.requestGateway, {
    identifier: request.repo,
    force: plan.force,
    enable: plan.enable,
    catalogName: request.catalogName,
    ref: plan.ref,
    inspectedSha: plan.withoutReviewedCommit ? undefined : reviewedCommit(plan),
    profile: plan.profile,
    capabilityConsent: plan.capabilityConsent
  })

  if (!result.ok) {
    report.errors.push(result.error || deps.copy.agentFailed)
    report.sourceMoved ||= Boolean(result.sourceMoved)

    return result
  }

  const name = result.pluginName ?? request.repo

  report.successes.push(
    [deps.copy.agentSuccess(name), ...installOutcome(deps.copy, result.live, result.nextChat)].join(' · ')
  )
  notifyAgentFollowUps(result, name, plan.profile, deps)

  return result
}

async function cloneDesktopHalf(
  plan: InstallPlan,
  copy: InstallModalCopy,
  report: Report,
  deps: InstallDeps
): Promise<void> {
  // Native Desktop clones it in Electron; a browser-hosted tab asks the host that serves it, and the
  // plugin lands in the folder this Webapp already loads. A tab installing a package's agent half never
  // clones the desktop half here: the host copies it out of that one checkout (`desktopHalfFromPackage`).
  const installFn = window.hermesDesktop?.installDesktopPlugin

  const result: DesktopHalfInstallResult = installFn
    ? await installFn({
        identifier: plan.request.repo,
        force: plan.force,
        sha: plan.ref ?? reviewedCommit(plan),
        catalogName: plan.request.catalogName
      })
    : await installDesktopPluginHalf(deps.requestGateway, {
        identifier: plan.request.repo,
        catalogName: plan.request.catalogName,
        force: plan.force,
        profile: plan.profile,
        // The pin the user typed, else the commit the dialog showed: the host installs exactly that tree
        // or refuses.
        ref: plan.ref ?? reviewedCommit(plan)
      })

  if (!result.ok) {
    // A backend older than this build has no place to put the half: say what this environment can do,
    // which is what an install without Electron always said.
    report.errors.push(result.unsupported ? copy.desktopUnavailable : result.error || copy.desktopFailed)
    // A pin the user typed that the source lacks is their pin to fix; a fresh inspection cannot change it.
    report.sourceMoved ||= !plan.ref && Boolean(result.sourceMoved)
    report.exists ||= Boolean(result.exists)

    return
  }

  report.successes.push(copy.desktopSuccess(result.pluginName ?? plan.request.repo))
  await discoverRuntimePlugins()

  // A standalone plugin that ships off by default would otherwise sit off behind a dialog that said it turns on.
  if (plan.enable && plan.request.catalogName) {
    await enableCatalogDesktopPlugin(plan.request.catalogName)
  }
}

/** Whether the app's desktop-plugins root holds `<name>/plugin.js` after a reconcile, read from the folder
 *  itself (Electron's fs bridge, or the host's /api/desktop-plugins on a browser tab). `touched` names
 *  folders the pass DELETED as well as copied (a force reinstall whose new tree dropped its desktop entry
 *  prunes the old copy), and one that found the copy current touches nothing. Only a bridge with no
 *  folder reader falls back to the pass's own list. */
async function desktopHalfLanded(name: string, touched: readonly string[]): Promise<boolean> {
  const desktop = window.hermesDesktop

  if (!desktop?.desktopPluginsRoot || !desktop.readDir) {
    return touched.some(folder => folder.split(/[\\/]/).pop() === name)
  }

  try {
    const root = await desktop.desktopPluginsRoot()
    const folder = (await desktop.readDir(root)).entries.find(entry => entry.isDirectory && entry.name === name)

    return Boolean(folder && (await desktop.readDir(folder.path)).entries.some(entry => entry.name === 'plugin.js'))
  } catch {
    return false
  }
}

/** Refresh unified packages' desktop halves. `refusal` is why the half of package `name` was not published
 *  (a symlink in its tree, too big, unreadable). */
async function reconcilePackageHalf(name: string): Promise<{ refusal?: string; touched: string[] }> {
  const desktop = window.hermesDesktop

  if (desktop?.reconcileDesktopPluginsReport) {
    const { published, refused } = await desktop.reconcileDesktopPluginsReport()

    return { refusal: refused.find(entry => entry.name === name)?.reason, touched: published }
  }

  return { touched: (await desktop?.reconcileDesktopPlugins?.()) ?? [] }
}

async function installDesktopHalf(
  plan: InstallPlan,
  components: InstallComponents,
  deps: InstallDeps,
  report: Report,
  agentResult?: AgentPluginInstallResult
): Promise<void> {
  if (desktopHalfFromPackage(components, plan.remote)) {
    // The desktop half ships inside the package folder: materialise it from there (one source of truth,
    // follows updates/uninstall) whether or not the agent install succeeded. A package already on disk
    // answers "already exists" without Force, and cloning would land desktop-plugins/<git-name>/ beside
    // the package copy (#100412).
    const name = agentResult?.pluginName ?? plan.probe.agentName ?? plan.request.repo
    const { refusal, touched } = await reconcilePackageHalf(name)

    if (refusal) {
      // The pass refused this package's tree (a symlink in it, too big): its reason is the dialog's failure.
      report.errors.push(refusal)
    } else if (await desktopHalfLanded(name, touched)) {
      report.successes.push(deps.copy.desktopSuccess(name))
    } else if (agentResult?.ok) {
      // The agent half is in, but the host copied no desktop half out of it: never report one installed.
      report.errors.push(deps.copy.desktopFailed)
    }

    if (touched.length > 0) {
      await discoverRuntimePlugins()
    }
  } else {
    await cloneDesktopHalf(plan, deps.copy, report, deps)
  }

  // The desktop half of a unified package lands opt-in; an install that enabled the agent half turns it on too.
  if (agentResult?.enabled && agentResult.pluginName) {
    await enablePackageDesktopHalf(agentResult.pluginName)
  }
}

/** An agent-half answer after which nothing else may install. A client timeout is `uncertain`: the backend
 *  may still be installing. A refusal because the source moved means nothing from that review installs, not
 *  the other half either. An older backend refusing the reviewed commit at admission installed nothing:
 *  the user decides. */
function agentStopsInstall(
  result: AgentPluginInstallResult,
  plan: InstallPlan,
  deps: InstallDeps,
  report: Report
): InstallOutcome | null {
  if (result.timedOut) {
    void refreshInventory(plan, deps)

    return { status: 'uncertain' }
  }

  if (result.sourceMoved) {
    return { status: 'stale', error: report.errors.join(' ') }
  }

  return result.inspectedShaUnsupported ? { status: 'needsConfirm' } : null
}

/** The outcome of an install that reported errors. The agent half in at the reviewed commit while the desktop
 *  half could not follow it is `partial`: a fresh review would lead the next Install to put the desktop half
 *  down at another commit beside it. */
function failedOutcome(plan: InstallPlan, deps: InstallDeps, report: Report, agentInstalled: boolean): InstallOutcome {
  if (agentInstalled && report.sourceMoved) {
    const sha = plan.withoutReviewedCommit ? '' : (reviewedCommit(plan)?.slice(0, 12) ?? '')

    return { status: 'partial', error: deps.copy.partialInstall(sha) }
  }

  const error = report.errors.join(' ')

  // Force reinstalls every half the dialog installs: offered only when no half went in that it would replace.
  return report.sourceMoved
    ? { status: 'stale', error }
    : { status: 'failed', error, canForce: report.exists && !agentInstalled }
}

/** Install every half `installComponents` picks, then refresh the inventory. A client timeout on the agent
 *  half is `uncertain`: the backend may still be installing, so nothing else starts. */
export async function runPluginInstall(plan: InstallPlan, unguarded: InstallDeps): Promise<InstallOutcome> {
  const deps = onMachineOnly(unguarded)
  const components = installComponents(plan.request, plan.probe)

  if (!components.agent && !components.desktop) {
    return { status: 'failed', error: deps.copy.nothingToInstall }
  }

  const report: Report = { errors: [], exists: false, successes: [], sourceMoved: false }
  const agentResult = components.agent ? await installAgentHalf(plan, deps, report) : undefined
  const stopped = agentResult && agentStopsInstall(agentResult, plan, deps, report)

  if (stopped) {
    return stopped
  }

  if (components.desktop) {
    await installDesktopHalf(plan, components, deps, report, agentResult)
  }

  await refreshInventory(plan, deps)

  for (const message of report.successes) {
    notify({ kind: 'success', message })
  }

  if (agentResult?.ok && skipsDesktopHalf(plan.request, plan.probe)) {
    notify({ kind: 'warning', durationMs: 0, message: deps.copy.desktopUnavailable })
  }

  if (report.errors.length > 0) {
    return failedOutcome(plan, deps, report, Boolean(agentResult?.ok))
  }

  // Open chats of the profile already have the plugin's MCP tools and skills; say which servers did not connect.
  if (agentResult?.ok && plan.enable) {
    for (const server of agentResult.live.mcpServers.filter(s => !s.connected)) {
      notify({ kind: 'warning', durationMs: 0, message: deps.copy.serverNotConnected(server.name, server.error || '') })
    }
  }

  return agentResult?.restartRequired ? { status: 'done', restartRequired: true } : { status: 'done' }
}
