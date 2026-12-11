import { Suspense, useMemo, useRef, useState } from 'react'
import { Navigate, useLocation } from 'react-router'

import { lazyView } from '@/lib/lazy-view'
import { usePortalShell } from '@/store/shell-variant'

import { PageFrameFallback } from '../overlays/page-frame-fallback'
import { PROFILES_ROUTE } from '../routes'
import { SettingsView as ClassicSettingsView } from '../settings'
import { type ConfigSettingsDraft, ConfigSettingsDraftContext } from '../settings/config-draft'
import { SettingsOwnerContext } from '../settings/profile-scope'
import type { SettingsPageProps } from '../settings/types'

import { agentRouteOwner } from './overview-queries'
import { AgentInstructionsDraftContext, EMPTY_AGENT_INSTRUCTIONS_DRAFT } from './settings-general'

const AgentSettingsView = lazyView(async () => (await import('./index')).AgentSettingsView)

/** The rail warms this chunk too, so an agent page paints without a second Suspense wait. */
export const preloadAgentSettingsView = AgentSettingsView.preload

/** An explicit agent route opens the redesign's owner-pinned agent page. Classic has no agent page:
 *  an agent-only tab redirects to Profiles, every other Settings route stays exactly as it was. */
export function SettingsView(props: SettingsPageProps) {
  const redesigned = usePortalShell()
  const { search } = useLocation()
  const params = new URLSearchParams(search)
  const profile = params.get('agentProfile')
  const connectionId = params.get('connection') || undefined

  // `agent:*` tabs exist only on the agent page. Classic would coerce one to the default Model
  // settings while leaving `agentProfile` in the URL, inviting edits to the wrong agent.
  if (!redesigned && profile && (params.get('tab') ?? '').startsWith('agent:')) {
    return <Navigate replace to={PROFILES_ROUTE} />
  }

  if (!profile) {
    return <ClassicSettingsView {...props} />
  }

  if (!redesigned) {
    return <ClassicOwnerSettings {...props} connectionId={connectionId} profile={profile} />
  }

  return (
    <AgentSettingsRoute
      {...props}
      connectionId={connectionId}
      key={JSON.stringify([connectionId, profile])}
      profile={profile}
    />
  )
}

/** A link naming an agent (e.g. "Add Gemini key" from a Bot tile) must open that agent's pages in
 *  Classic too: pinning the owner makes every page read and write it, not the window's active agent. */
function ClassicOwnerSettings({ connectionId, profile, ...props }: AgentSettingsRouteProps) {
  const owner = useMemo(() => agentRouteOwner(connectionId, profile), [connectionId, profile])

  return (
    <SettingsOwnerContext.Provider value={owner}>
      <ClassicSettingsView {...props} />
    </SettingsOwnerContext.Provider>
  )
}

interface AgentSettingsRouteProps extends SettingsPageProps {
  connectionId?: string
  profile: string
}

function AgentSettingsRoute({ connectionId, profile, ...props }: AgentSettingsRouteProps) {
  // Pin the ambient owner on entry, not again when a gateway or presentation changes.
  const [owner] = useState(() => agentRouteOwner(connectionId, profile))

  const configDraft = useRef<ConfigSettingsDraft | null>(null)
  const instructionsDraft = useState(EMPTY_AGENT_INSTRUCTIONS_DRAFT)

  return (
    <ConfigSettingsDraftContext.Provider value={configDraft}>
      <AgentInstructionsDraftContext.Provider value={instructionsDraft}>
        <Suspense fallback={<PageFrameFallback frame="agent" onClose={props.onClose} />}>
          <AgentSettingsView {...props} owner={owner} />
        </Suspense>
      </AgentInstructionsDraftContext.Provider>
    </ConfigSettingsDraftContext.Provider>
  )
}
