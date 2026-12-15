import { JsonRpcGatewayError } from '@hermes/shared'

import { runtimeTranslations } from '@/i18n'
import { type PrerequisiteReplyFields, withPrerequisiteAnswers } from '@/store/agent-plugin-prerequisites'
import {
  type GatewayRequest,
  isSourceMovedRefusal,
  PLUGIN_INSTALL_REQUEST_TIMEOUT_MS,
  type PluginCapabilityConsent,
  withProfile
} from '@/store/agent-plugins'
import { notifyError } from '@/store/notifications'

/**
 * Installing an agent plugin through `plugins.manage install`: the result the install surfaces (Settings
 * install dialog, catalog card, chat catalog tool) render, and the approval of the plugins it requires
 * when the backend placed it but left it off until they are approved.
 */

export interface AgentPluginInstallResult {
  ok: boolean
  /** The client stopped waiting; the backend may still finish the install. */
  timedOut?: boolean
  /** Refused: the source moved off the reviewed commit (`isSourceMovedRefusal`). */
  sourceMoved?: boolean
  /** Refused at admission by a backend that predates `inspected_sha`: nothing was installed, and an install
   *  there cannot be held to the reviewed commit. Only the user may choose to install without it. */
  inspectedShaUnsupported?: boolean
  pluginName?: string
  warnings?: string[]
  missingEnv?: string[]
  /** Whether the install turned the plugin on (`enabled` in the backend result). */
  enabled?: boolean
  /** The `<namespace>:<skill>` names the model can now load (`activation.live_now.skills`). */
  skillIds?: string[]
  error?: string
  /** What became usable in open chats of the profile (`activation.live_now`). */
  live: AgentPluginLiveNow
  /** Python tools or prompt sections that wait for the next chat (`activation.deferred`). */
  nextChat: boolean
}

export interface AgentPluginLiveServer {
  name: string
  connected: boolean
  tools: string[]
  error?: string | null
}

export interface AgentPluginLiveNow {
  mcpServers: AgentPluginLiveServer[]
  skills: string[]
}

const NO_LIVE: AgentPluginLiveNow = { mcpServers: [], skills: [] }

interface InstallReply extends PrerequisiteReplyFields {
  ok?: boolean
  plugin_name?: string
  warnings?: string[]
  missing_env?: string[]
  enabled?: boolean
  activation?: {
    live_now?: {
      mcp_servers?: AgentPluginLiveServer[]
      skills?: { name: string }[]
    } | null
    deferred?: Record<string, string[]>
  } | null
  error?: string
}

/** The message `tui_gateway/contracts/registry.py::validate_params` opens its admission refusal with. */
const INSPECTED_SHA_ADMISSION_REFUSAL = 'invalid params for plugins.manage: inspected_sha: '

/** A backend predating `inspected_sha` (native Desktop on an older SSH/URL/Cloud runtime) refuses the
 *  whole install at admission (code 4000, handler never ran). Installing there without the field takes
 *  whatever the source holds at that moment, so the dialog asks the user first; nothing resends on its
 *  own. Only that refusal qualifies: the code AND a message that OPENS with the admission prefix. Any
 *  other error (a 5026 install failure echoing a git server's text included) is an ordinary failure.
 *  Delete once no supported backend predates the field. */
function backendPredatesInspectedSha(params: Record<string, unknown>, error: unknown): boolean {
  return (
    'inspected_sha' in params &&
    error instanceof JsonRpcGatewayError &&
    error.code === 4000 &&
    error.message.startsWith(INSPECTED_SHA_ADMISSION_REFUSAL)
  )
}

/** One mapping for every successful install reply: the install's own, or the toggle that turned it on
 *  together with the plugins it requires. */
function installResult(reply: InstallReply): AgentPluginInstallResult {
  const liveSkills = reply.activation?.live_now?.skills ?? []

  return {
    ok: true,
    pluginName: reply.plugin_name,
    warnings: reply.warnings,
    missingEnv: reply.missing_env,
    enabled: reply.enabled,
    skillIds: liveSkills.map(skill => skill.name),
    live: {
      mcpServers: reply.activation?.live_now?.mcp_servers ?? [],
      // `<namespace>:<skill>` is what the model loads; the toast shows the skill's own name.
      skills: liveSkills.map(skill => skill.name.split(':').pop() ?? skill.name)
    },
    nextChat: Object.keys(reply.activation?.deferred ?? {}).length > 0
  }
}

export async function installAgentPlugin(
  request: GatewayRequest,
  opts: {
    identifier: string
    force?: boolean
    enable?: boolean
    /** Curated-catalog install: the backend resolves repo + pinned SHA from
     *  its own plugin-catalog and records provenance in the sidecar. */
    catalogName?: string
    /** Pin a custom source to one full commit SHA (team-wide reproducible install). */
    ref?: string
    /** The commit the install dialog inspected: a custom source with no `ref` whose branch moved since is
     *  refused by the backend, never installed at the new tip. */
    inspectedSha?: string
    capabilityConsent?: PluginCapabilityConsent
    /** Target profile's HERMES_HOME (null/undefined = backend launch profile). */
    profile?: string | null
  }
): Promise<AgentPluginInstallResult> {
  const params = withProfile(
    {
      action: 'install',
      identifier: opts.identifier,
      force: Boolean(opts.force),
      enable: opts.enable ?? true,
      ...(opts.catalogName ? { catalog_name: opts.catalogName } : {}),
      ...(opts.ref ? { ref: opts.ref } : {}),
      ...(!opts.ref && opts.inspectedSha ? { inspected_sha: opts.inspectedSha } : {}),
      ...(opts.capabilityConsent ? { capability_consent: opts.capabilityConsent } : {})
    },
    opts.profile
  )

  try {
    const result = await request<InstallReply>('plugins.manage', params, PLUGIN_INSTALL_REQUEST_TIMEOUT_MS)

    if (!result?.ok) {
      return { ok: false, error: result?.error || 'Install failed', live: NO_LIVE, nextChat: false }
    }

    if (result.prerequisites_required && result.prerequisites && result.plugin_name) {
      // Placed but left off: it is turned on only together with the plugins it requires, once approved.
      return await enableAfterPrerequisites(request, result, opts.profile)
    }

    return installResult(result)
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e)

    return {
      ok: false,
      timedOut: /^request timed out after \d+s: plugins\.manage$/.test(message),
      sourceMoved: isSourceMovedRefusal(e),
      inspectedShaUnsupported: backendPredatesInspectedSha(params, e),
      error: message,
      live: NO_LIVE,
      nextChat: false
    }
  }
}

/** The install placed a plugin whose required plugins are off: ask, then turn them all on in one toggle,
 *  and report what that toggle loaded as the install's result. A no keeps it installed and off, and says so. */
async function enableAfterPrerequisites(
  request: GatewayRequest,
  installed: InstallReply,
  profile?: null | string
): Promise<AgentPluginInstallResult> {
  const key = installed.plugin_name ?? ''
  let first: InstallReply | undefined = installed

  const reply = await withPrerequisiteAnswers(key, 'enable', answers => {
    const shown = first

    first = undefined

    // The install's own reply is the first question; answers go to the toggle.
    return shown
      ? Promise.resolve(shown)
      : request<InstallReply>(
          'plugins.manage',
          withProfile({ action: 'toggle', key, enable: true, ...answers }, profile),
          PLUGIN_INSTALL_REQUEST_TIMEOUT_MS
        )
  })

  const placed = { ...installed, plugin_name: key }

  if (!reply?.ok) {
    notifyError(new Error(reply?.error ?? runtimeTranslations().skills.plugins.prerequisitesLeftOff(key)), key)

    return installResult({ ...placed, activation: null, enabled: false })
  }

  return installResult({ ...placed, activation: reply.activation, enabled: true })
}
