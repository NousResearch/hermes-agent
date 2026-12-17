import { useRef, useState } from 'react'

import type { DesktopConnectionConfigInput, DesktopConnectionProbeResult, DesktopOauthLoginOptions } from '@/global'
import { useI18n } from '@/i18n'
import { deriveRemoteAuthProviderShape } from '@/lib/desktop-remote-auth'
import { coerceRemoteUrlScheme } from '@/lib/remote-url'
import type { NotificationInput } from '@/store/notifications'

import { type RemoteConnectionTest, useRemoteConnectionTest } from './use-remote-connection-test'
import { type RemoteOAuth, useRemoteOAuth } from './use-remote-oauth'
import { useRemoteProbe } from './use-remote-probe'

export type RemoteSetupHost = 'first-run' | 'settings' | 'registry'
export type AuthMode = 'oauth' | 'proxy' | 'token'
type ProbeStatus = 'idle' | 'probing' | 'done' | 'error'

export interface RemoteCredentials {
  url: string
  authMode: AuthMode
  token: string
  tokenSet: boolean
  tokenPreview: string | null
  /** Cookie-auth session is live (OAuth or auth-proxy mode). */
  oauthConnected: boolean
}

export interface RemoteSetupOptions {
  host: RemoteSetupHost
  enabled?: boolean
  beforeOAuthLogin?: (payload: DesktopConnectionConfigInput) => Promise<void>
  /**
   * Registry-draft identity (id, label, kind, authMode) for a sign-in that
   * runs before the draft is saved; see useRemoteOAuth. Only the registry
   * host supplies it.
   */
  oauthLoginIdentity?: () => DesktopOauthLoginOptions
  /** Reports the settled connection id a pre-save sign-in wrote the session for. */
  onOAuthLoginSettled?: (connectionId: string) => void
  onNotice?: (notice: NotificationInput) => void
}

export interface RemoteSetup {
  host: RemoteSetupHost
  credentials: RemoteCredentials
  payload: DesktopConnectionConfigInput
  probeStatus: ProbeStatus
  /** An explicit auth pick pins the mode and keeps the selector available. */
  pinnedAuth: boolean
  authResolved: boolean
  providerLabel: string
  isPassword: boolean
  signingIn: boolean
  testing: boolean
  error: string | null
  success: string | null
  canTest: boolean
  canCommit: boolean
  setUrl: (url: string) => void
  setToken: (token: string) => void
  setAuthMode: (mode: AuthMode) => void
  reset: (saved?: Partial<RemoteCredentials>) => void
  signIn: () => Promise<void>
  signOut: () => Promise<void>
  test: () => Promise<void>
}

function credentialsFrom(saved: Partial<RemoteCredentials> = {}): RemoteCredentials {
  return { url: '', authMode: 'token', token: '', tokenSet: false, tokenPreview: null, oauthConnected: false, ...saved }
}

function isManualAuth(host: RemoteSetupHost, authMode: AuthMode, pinnedAuth: boolean): boolean {
  return host === 'registry' || authMode === 'proxy' || pinnedAuth
}

function probeEnabledFor(enabled: boolean, host: RemoteSetupHost, authMode: AuthMode, manualAuth: boolean): boolean {
  return enabled && (!manualAuth || (host === 'registry' && authMode === 'oauth'))
}

function remoteTokenFor(authMode: AuthMode, token: string): string | undefined {
  return authMode === 'oauth' ? undefined : token.trim() || undefined
}

function authResolvedFor(
  host: RemoteSetupHost,
  manualAuth: boolean,
  probeStatus: ProbeStatus,
  probe: DesktopConnectionProbeResult | null,
  credentials: RemoteCredentials
): boolean {
  return (
    manualAuth ||
    (probeStatus === 'done' && probe?.authMode !== 'unknown') ||
    (host === 'settings' && probeStatus === 'idle' && (credentials.tokenSet || credentials.oauthConnected))
  )
}

function credentialReadyFor(url: string, credentials: RemoteCredentials): boolean {
  if (!url) {
    return false
  }

  if (credentials.authMode === 'oauth' || credentials.authMode === 'proxy') {
    return credentials.oauthConnected
  }

  return Boolean(credentials.token.trim() || credentials.tokenSet)
}

function canTestFor(
  enabled: boolean,
  url: string,
  authResolved: boolean,
  credentialReady: boolean,
  probeStatus: ProbeStatus
): boolean {
  return enabled && Boolean(url) && ((authResolved && credentialReady) || probeStatus === 'error')
}

function canCommitFor(
  enabled: boolean,
  host: RemoteSetupHost,
  connectionTestPassed: boolean,
  credentialReady: boolean
): boolean {
  if (!enabled) {
    return false
  }

  if (host === 'first-run') {
    return connectionTestPassed
  }

  return host === 'registry' || credentialReady
}

/**
 * Host contracts:
 * first-run: no pre-save; Apply requires a test of this exact payload.
 * settings: pre-save through beforeOAuthLogin; credentials permit Save/Apply.
 * registry: explicit auth selection; storage-only Save may precede credentials.
 * Persistence and live source changes belong to the host, never this editor.
 */
export function useRemoteSetup(options: RemoteSetupOptions): RemoteSetup {
  const { t } = useI18n()
  const { host, enabled = true } = options
  const callbacks = useRef<RemoteSetupOptions>(options)
  callbacks.current = options
  const [credentials, setCredentials] = useState<RemoteCredentials>(credentialsFrom)
  // An auth pick after a failed probe pins that choice instead of retrying the
  // probe (which cannot detect an auth proxy and may just keep failing).
  const [pinnedAuth, setPinnedAuth] = useState<boolean>(false)
  const [revision, setRevision] = useState<number>(0)

  const url = coerceRemoteUrlScheme(credentials.url)
  // Auth-proxy mode is an explicit choice no probe can infer (a proxy-gated
  // gateway's public status often redirects to its login page), so it pins the
  // mode on every host just like the registry host pins any explicit pick.
  const manualAuth = isManualAuth(host, credentials.authMode, pinnedAuth)
  const probeEnabled = probeEnabledFor(enabled, host, credentials.authMode, manualAuth)
  const notify = (notice: NotificationInput): void => callbacks.current.onNotice?.(notice)

  const { probe, probeStatus, targetSeq, invalidateProbe, acceptProbe } = useRemoteProbe({
    enabled: probeEnabled,
    url,
    revision,
    onReset: (): void => {
      oauth.clearSigningIn()
      connectionTest.clearTestOutcome()
    },
    onResult: (result: DesktopConnectionProbeResult): void => {
      connectionTest.invalidateTest()

      if (!manualAuth && result.reachable && result.authMode !== 'unknown') {
        const authMode = result.authMode
        setCredentials(current => ({
          ...current,
          authMode,
          oauthConnected: authMode === 'oauth' && current.oauthConnected
        }))
      }
    }
  })

  const payload: DesktopConnectionConfigInput = {
    mode: 'remote',
    remoteAuthMode: credentials.authMode,
    // Auth-proxy carries an optional captured Hermes session token alongside
    // the proxy cookies; OAuth has none.
    remoteToken: remoteTokenFor(credentials.authMode, credentials.token),
    remoteUrl: url
  }

  const { isPassword, providerLabel } = deriveRemoteAuthProviderShape(probe?.providers, t.boot.failure.identityProvider)

  const authResolved = authResolvedFor(host, manualAuth, probeStatus, probe, credentials)
  const credentialReady = credentialReadyFor(url, credentials)
  const canTest = canTestFor(enabled, url, authResolved, credentialReady, probeStatus)

  const connectionTest: RemoteConnectionTest = useRemoteConnectionTest({
    host,
    url,
    payload,
    canTest,
    authResolved,
    targetSeq,
    acceptProbe,
    notify
  })

  const oauth: RemoteOAuth = useRemoteOAuth({
    host,
    url,
    authMode: credentials.authMode,
    providerLabel,
    targetSeq,
    beforeOAuthLogin: (value: DesktopConnectionConfigInput): Promise<void> | undefined =>
      callbacks.current.beforeOAuthLogin?.(value),
    oauthLoginIdentity: (): DesktopOauthLoginOptions | undefined => callbacks.current.oauthLoginIdentity?.(),
    onOAuthLoginSettled: (connectionId: string): void => {
      callbacks.current.onOAuthLoginSettled?.(connectionId)
    },
    setOAuthConnected: (oauthConnected: boolean): void => setCredentials(value => ({ ...value, oauthConnected })),
    setSessionToken: (token: string): void => setCredentials(value => ({ ...value, token })),
    clearSessionToken: (): void =>
      setCredentials(value => ({ ...value, token: '', tokenSet: false, tokenPreview: null })),
    invalidateTest: connectionTest.invalidateTest,
    reportError: connectionTest.reportError,
    notify
  })

  const invalidateTarget = (): void => {
    invalidateProbe()
    oauth.invalidateLogin()
    connectionTest.invalidateTest()
  }

  const reset = (saved?: Partial<RemoteCredentials>): void => {
    invalidateTarget()
    setPinnedAuth(false)
    setCredentials(credentialsFrom(saved))
    setRevision(value => value + 1)
  }

  const setUrl = (value: string): void => {
    invalidateTarget()
    setPinnedAuth(false)
    setCredentials(current => ({
      ...current,
      url: value,
      oauthConnected: false,
      tokenSet: false,
      tokenPreview: null,
      // A captured auth-proxy session token belongs to the old gateway URL.
      ...(current.authMode === 'proxy' ? { token: '' } : {})
    }))
    setRevision(value => value + 1)
  }

  const setToken = (token: string): void => {
    connectionTest.invalidateTest()
    setCredentials(current => ({ ...current, token }))
  }

  const setAuthMode = (authMode: AuthMode): void => {
    invalidateTarget()
    if (host !== 'registry') {
      setPinnedAuth(true)
    }
    setCredentials(current => ({
      ...current,
      authMode,
      oauthConnected: false,
      // Switching into or out of auth-proxy drops the other mode's transient token.
      ...(authMode === 'proxy' || current.authMode === 'proxy' ? { token: '' } : {})
    }))
    setRevision(value => value + 1)
  }

  return {
    host,
    credentials,
    payload,
    probeStatus,
    pinnedAuth,
    authResolved,
    providerLabel,
    isPassword,
    signingIn: oauth.signingIn,
    testing: connectionTest.testing,
    error: connectionTest.error,
    success: connectionTest.success,
    canTest,
    canCommit: canCommitFor(enabled, host, connectionTest.passed, credentialReady),
    setUrl,
    setToken,
    setAuthMode,
    reset,
    signIn: oauth.signIn,
    signOut: oauth.signOut,
    test: connectionTest.test
  }
}
