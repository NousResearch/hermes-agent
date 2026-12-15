import { Suspense, useEffect, useRef, useState } from 'react'
import { Navigate, useLocation, useSearchParams } from 'react-router'

import { lazyView } from '@/lib/lazy-view'
import { setSettingsScope } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'

import { PageFrameFallback } from '../overlays/page-frame-fallback'
import { PROFILES_ROUTE } from '../routes'
import { SettingsView as ClassicSettingsView } from '../settings'
import { type ConfigSettingsDraft, ConfigSettingsDraftContext } from '../settings/config-draft'
import type { SettingsPageProps } from '../settings/types'

import { agentRouteOwner } from './overview-queries'
import { AgentInstructionsDraftContext, EMPTY_AGENT_INSTRUCTIONS_DRAFT } from './settings-general'

const AgentSettingsView = lazyView(async () => (await import('./index')).AgentSettingsView)

/** The rail warms this chunk too, so an agent page paints without a second Suspense wait. */
export const preloadAgentSettingsView = AgentSettingsView.preload

/** An explicit agent route opens the redesign's owner-pinned agent page. Classic has no agent page. */
export function SettingsView(props: SettingsPageProps) {
  const redesigned = usePortalShell()
  const { search } = useLocation()
  const params = new URLSearchParams(search)
  const profile = params.get('agentProfile')
  const connectionId = params.get('connection') || undefined

  const tab = params.get('tab')
  const keyLink = (tab === 'keys' || tab === 'providers') && params.has('key')
  const fishLink = tab === 'config:voice' && params.get('voiceAccess') === 'fish-live'

  if (!redesigned && profile && (keyLink || fishLink)) {
    // Classic can only edit this gateway's profiles. Never open a namesake on the wrong machine.
    return connectionId && connectionId !== agentRouteOwner(undefined, profile).connectionId ? (
      <Navigate replace to={PROFILES_ROUTE} />
    ) : (
      <ClassicSettingsHandoff profile={profile} />
    )
  }

  // `agent:*` tabs exist only on the agent page. Classic would coerce one to the default Model
  // settings while leaving `agentProfile` in the URL, inviting edits to the wrong agent.
  if (!redesigned && profile && tab?.startsWith('agent:')) {
    return <Navigate replace to={PROFILES_ROUTE} />
  }

  if (!profile || !redesigned) {
    return <ClassicSettingsView {...props} />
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

/** Adopt the deep link in Classic's “Applies to” selector before loading any credentials. */
function ClassicSettingsHandoff({ profile }: { profile: string }) {
  const [, setParams] = useSearchParams()

  useEffect(() => {
    setSettingsScope(profile)
    setParams(
      previous => {
        const next = new URLSearchParams(previous)
        next.delete('agentProfile')
        next.delete('connection')
        next.delete('panel')

        return next
      },
      { replace: true }
    )
  }, [profile, setParams])

  return null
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
