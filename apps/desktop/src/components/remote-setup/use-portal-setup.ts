import { useEffect, useRef, useState } from 'react'

import { cancelCloudSignIn } from '@/app/settings/cloud-sign-in-link'
import type { DesktopCloudAgent, DesktopCloudDiscoverResult, DesktopCloudStatus } from '@/global'
import { useI18n } from '@/i18n'

import { agentsToAdd, openOrder } from './light-agents'
import { lightSetupCopy } from './light-setup-copy'

type Team = Extract<DesktopCloudDiscoverResult, { agents: DesktopCloudAgent[] }> & Pick<DesktopCloudStatus, 'portalBaseUrl'>
type Phase = 'idle' | 'loading' | 'browser' | 'personal' | 'connecting' | 'signing-out'

/** Each try can take a full connection timeout; after these, or one that would not wake, the user
 * sees the list and chooses. */
const MAX_AUTO_OPENS = 3

interface PortalSetupOptions {
  /** First run: open an agent and save the whole account, instead of asking which agents to add. */
  addAll?: boolean
  onApplied?: () => void
}

/** Desktop's browser session is scoped to the team chosen in Portal. This
 * path must work before the app has *any* backend to make requests through. */
export function usePortalSetup({ addAll = false, onApplied }: PortalSetupOptions = {}) {
  const { locale, t } = useI18n()
  const [team, setTeam] = useState<Team | null>(null)
  const [picks, setPicks] = useState<DesktopCloudAgent[]>([])
  const [phase, setPhase] = useState<Phase>('idle')
  const [loginFailed, setLoginFailed] = useState(false)
  const [error, setError] = useState('')
  const flight = useRef<AbortController | null>(null)

  useEffect(() => () => flight.current?.abort(), [])

  const run = async (start: 'loading' | 'connecting' | 'signing-out', task: (signal: AbortSignal) => Promise<void>) => {
    if (flight.current) {
      return
    }

    const controller = new AbortController()
    flight.current = controller
    setPhase(start)
    setLoginFailed(false)
    setError('')

    try {
      await task(controller.signal)
    } catch {
      if (!controller.signal.aborted) {
        setLoginFailed(start === 'loading')
        const copy = t.settings.gateway
        const message = { loading: copy.cloudSignInFailed, connecting: copy.cloudConnectFailed, 'signing-out': copy.signOutFailed }
        setError(message[start])
      }
    } finally {
      if (!controller.signal.aborted) {
        flight.current = null
        setPhase('idle')
      }
    }
  }

  const discover = (account: 'current' | 'another' | 'personal' = 'current') => run('loading', async signal => {
    const cloud = window.hermesDesktop.cloud
    const { signedIn, portalBaseUrl } = await cloud.status()
    signal.throwIfAborted()

    if (account !== 'current' || !signedIn) {
      // Portal owns the choice. Guide the user, but only display the team returned by discovery.
      setPhase(account === 'personal' ? 'personal' : 'browser')
      signal.addEventListener('abort', cancelCloudSignIn, { once: true })
      const result = await cloud.login().finally(() => signal.removeEventListener('abort', cancelCloudSignIn))
      signal.throwIfAborted()
      if (result.cancelled) {
        return
      }
      if (!result.ok || !result.signedIn) {
        throw new Error('Sign-in incomplete')
      }
    }

    // A previous team's rows are no longer valid, even if the refresh fails.
    setPicks([])
    setTeam(null)
    setPhase('loading')
    const result = await cloud.discover()
    signal.throwIfAborted()
    if (result.needsOrgSelection) {
      throw new Error('Choose a team in the browser')
    }

    const found = { ...result, portalBaseUrl }
    const opened = addAll ? await openFirst(found, signal) : 'none'
    if (opened === 'yes') {
      return finish()
    }
    setTeam(found)
    if (opened === 'failed') {
      setError(t.settings.gateway.cloudConnectFailed)
    }
  })

  async function openFirst(found: Team, signal: AbortSignal): Promise<'yes' | 'none' | 'failed'> {
    let tries = 0
    for (const agent of openOrder(found.agents)) {
      setPhase('connecting')
      // Failing to save is not this agent's fault, so it is no reason to contact another.
      const failed = await openAgents(found, [agent], signal, true).catch(() => 'save' as const)
      signal.throwIfAborted()
      if (!failed) {
        return 'yes'
      }
      tries++
      if (failed === 'save' || agent.isSleeping || tries === MAX_AUTO_OPENS) {
        break
      }
    }

    return tries ? 'failed' : 'none'
  }

  function finish() {
    setTeam(null)
    setPicks([])
    onApplied?.()
  }

  /** Connects to the picks, the first of which opens. Returns the pick that could not. */
  async function openAgents(from: Team, chosen: DesktopCloudAgent[], signal: AbortSignal, automatic = false) {
    const desktop = window.hermesDesktop

    for (const agent of chosen) {
      const result = agent.dashboardUrl
        ? await desktop.cloud.agentSignIn(agent.dashboardUrl, agent.id, ...(automatic ? [true] : [])).catch(() => null)
        : null
      signal.throwIfAborted()
      if (!result?.connected) {
        return agent
      }
    }

    const applied = await desktop.applyConnectionConfig({
      mode: 'cloud',
      remoteUrl: chosen[0].dashboardUrl ?? '',
      remoteAuthMode: 'oauth',
      cloudName: chosen[0].name,
      cloudOrg: from.org?.id ?? '',
      cloudSelection: chosen,
      ...(automatic ? { cloudAutomatic: true } : {}),
      ...(addAll ? { cloudOthers: agentsToAdd(from.agents, chosen) } : {})
    })

    return applied && 'failedPick' in applied ? chosen[applied.failedPick] : null
  }

  const connect = () => run('connecting', async signal => {
    if (!picks.length || !team) {
      return
    }

    const agent = await openAgents(team, picks, signal)
    if (signal.aborted) {
      return
    }
    if (!agent) {
      return finish()
    }
    const duplicate = team.agents.some(other => other !== agent && other.name === agent.name)
    const name = agent.name && duplicate ? `${agent.name} · ${agent.id}` : agent.name || agent.id
    setError(`${name}: ${t.settings.gateway.cloudConnectFailed}. ${lightSetupCopy(locale).refreshList}`)
  })

  const back = () => {
    flight.current?.abort()
    flight.current = null
    setPhase('idle')
    setTeam(null)
    setPicks([])
    setLoginFailed(false)
    setError('')
  }

  // Switching accounts and leaving the picker must never clear the Portal session.
  const signOut = () => run('signing-out', async signal => {
    const result = await window.hermesDesktop.cloud.logout()
    signal.throwIfAborted()
    if (!result.ok || result.signedIn) {
      throw new Error('Sign-out incomplete')
    }
    setPicks([])
    setTeam(null)
  })

  function toggle(agent: DesktopCloudAgent) {
    setPicks(current => current.includes(agent) ? current.filter(item => item !== agent) : [...current, agent])
  }

  async function open(url: string) {
    setLoginFailed(false)
    setError('')
    try {
      await window.hermesDesktop.openExternal(url)
    } catch {
      setError(t.externalOpenFailed.title)
    }
  }

  return { team, picks, phase, error, loginFailed, back, connect, discover, signOut, toggle, open }
}
