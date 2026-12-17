import { useEffect, useRef, useState } from 'react'

import { cancelCloudSignIn } from '@/app/settings/cloud-sign-in-link'
import type { DesktopCloudAgent, DesktopCloudDiscoverResult, DesktopCloudStatus } from '@/global'
import { useI18n } from '@/i18n'

type Team = Extract<DesktopCloudDiscoverResult, { agents: DesktopCloudAgent[] }> & Pick<DesktopCloudStatus, 'portalBaseUrl'>
type Phase = 'idle' | 'loading' | 'browser' | 'connecting'

/** Desktop's browser session is scoped to the team chosen in Portal. This
 * path must work before the app has *any* backend to make requests through. */
export function usePortalSetup(onApplied?: () => void) {
  const { t } = useI18n()
  const [team, setTeam] = useState<Team | null>(null)
  const [picks, setPicks] = useState<DesktopCloudAgent[]>([])
  const [phase, setPhase] = useState<Phase>('idle')
  const [loginFailed, setLoginFailed] = useState(false)
  const [error, setError] = useState('')
  const flight = useRef<AbortController | null>(null)

  useEffect(() => () => flight.current?.abort(), [])

  const run = async (start: 'loading' | 'connecting', task: (signal: AbortSignal) => Promise<void>) => {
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
        setError(start === 'loading' ? copy.cloudSignInFailed : copy.cloudConnectFailed)
      }
    } finally {
      if (!controller.signal.aborted) {
        flight.current = null
        setPhase('idle')
      }
    }
  }

  const discover = (switchAccount = false) => run('loading', async signal => {
    const cloud = window.hermesDesktop.cloud
    const { signedIn, portalBaseUrl } = await cloud.status()
    signal.throwIfAborted()

    if (switchAccount || !signedIn) {
      setPhase('browser')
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
    setTeam({ ...result, portalBaseUrl })
  })

  const connect = () => run('connecting', async signal => {
    const desktop = window.hermesDesktop
    const first = picks[0]
    if (!first?.dashboardUrl || !team) {
      return
    }

    for (const agent of picks) {
      if (!agent.dashboardUrl || !(await desktop.cloud.agentSignIn(agent.dashboardUrl, agent.id)).connected) {
        throw new Error('Agent unavailable')
      }
      signal.throwIfAborted()
    }

    await desktop.applyConnectionConfig({
      mode: 'cloud',
      remoteUrl: first.dashboardUrl,
      remoteAuthMode: 'oauth',
      cloudName: first.name,
      cloudOrg: team.org?.id ?? '',
      cloudSelection: picks
    })
    if (!signal.aborted) {
      setTeam(null)
      setPicks([])
      onApplied?.()
    }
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

  return { team, picks, phase, error, loginFailed, back, connect, discover, toggle, open }
}
