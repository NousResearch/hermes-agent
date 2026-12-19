import { type RefObject, useRef, useState } from 'react'

import type {
  DesktopConnectionConfigInput,
  DesktopOauthLoginOptions,
  DesktopOauthLoginResult,
  DesktopOauthLogoutOptions
} from '@/global'
import { useI18n } from '@/i18n'
import type { NotificationInput } from '@/store/notifications'
import { clearAllSidebarSnapshots } from '@/store/sidebar-snapshot'

import type { AuthMode, RemoteSetupHost } from './use-remote-setup'

interface RemoteOAuthOptions {
  host: RemoteSetupHost
  url: string
  authMode: AuthMode
  providerLabel: string
  targetSeq: RefObject<number>
  beforeOAuthLogin: (payload: DesktopConnectionConfigInput) => Promise<void> | undefined
  setOAuthConnected: (connected: boolean) => void
  /** Stores the optional Hermes session token captured by an auth-proxy login. */
  setSessionToken: (token: string) => void
  /** Clears the local captured token state (token, tokenSet, tokenPreview). */
  clearSessionToken: () => void
  invalidateTest: () => void
  reportError: (err: unknown, title?: string, kind?: 'error' | 'warning') => void
  notify: (notice: NotificationInput) => void
  /**
   * Registry-draft identity for a sign-in that runs BEFORE the draft is
   * saved. The main process derives the login window's cookie partition from
   * the settled connection id, gated on the draft's kind/authMode — only a
   * cookie-auth remote draft gets its own jar; cloud and token drafts sign in
   * on the legacy shared jar the saved entry reads. Without the identity an
   * unsaved draft's session lands in the legacy shared jar the saved
   * connection never reads. Absent on the first-run/settings hosts, which
   * have no draft identity.
   */
  oauthLoginIdentity?: () => DesktopOauthLoginOptions | undefined
  /** Reports the settled id a pre-save sign-in wrote the session for. */
  onOAuthLoginSettled?: (connectionId: string) => void
}

export interface RemoteOAuth {
  signingIn: boolean
  // Retargeting orphans any in-flight login; its result must not land.
  invalidateLogin: () => void
  clearSigningIn: () => void
  signIn: () => Promise<void>
  signOut: () => Promise<void>
}

function loginOptionsFor(
  authMode: AuthMode,
  identity: DesktopOauthLoginOptions | undefined
): DesktopOauthLoginOptions | undefined {
  return authMode === 'proxy' ? { ...(identity ?? {}), authMode: 'proxy' } : identity
}

function settledLoginId(result: DesktopOauthLoginResult): string | undefined {
  return result.connected ? result.connectionId : undefined
}

function sessionTokenAfterLogin(authMode: AuthMode, result: DesktopOauthLoginResult): string | undefined {
  return authMode === 'proxy' && result.connected ? (result.sessionToken ?? '') : result.sessionToken
}

function signedInMessage(
  authMode: AuthMode,
  host: RemoteSetupHost,
  providerLabel: string,
  t: ReturnType<typeof useI18n>['t']
): string {
  if (authMode !== 'proxy') {
    return t.settings.gateway.connectedTo(providerLabel)
  }

  return host === 'first-run' ? t.install.authProxySignedIn : t.settings.gateway.authProxySignedIn
}

/** OAuth leg of the remote editor: login/logout generations fenced by the probe target. */
export function useRemoteOAuth(options: RemoteOAuthOptions): RemoteOAuth {
  const { t } = useI18n()
  const g = t.settings.gateway

  const {
    host,
    url,
    authMode,
    providerLabel,
    targetSeq,
    beforeOAuthLogin,
    setOAuthConnected,
    setSessionToken,
    clearSessionToken,
    invalidateTest,
    reportError,
    notify,
    oauthLoginIdentity,
    onOAuthLoginSettled
  } = options

  const [signingIn, setSigningIn] = useState<boolean>(false)
  const loginSeq = useRef<number>(0)

  const invalidateLogin = (): void => {
    loginSeq.current += 1
    setSigningIn(false)
  }

  const clearSigningIn = (): void => {
    setSigningIn(false)
  }

  const signIn = async (): Promise<void> => {
    if (!url || signingIn) {
      return
    }

    const target: number = targetSeq.current
    const seq: number = ++loginSeq.current
    const current = (): boolean => target === targetSeq.current && seq === loginSeq.current
    invalidateTest()
    setSigningIn(true)

    try {
      await beforeOAuthLogin({ mode: 'remote', remoteAuthMode: authMode, remoteUrl: url })

      if (!current()) {
        return
      }

      // Absent identity (first-run/settings hosts) keeps the legacy single-arg
      // call for OAuth; the registry host always supplies one for its draft.
      // Auth-proxy always names its mode explicitly so main opens the proxy
      // login window even before a draft is saved.
      const loginOptions = loginOptionsFor(authMode, oauthLoginIdentity?.())

      const result = loginOptions
        ? await window.hermesDesktop.oauthLoginConnectionConfig(url, loginOptions)
        : await window.hermesDesktop.oauthLoginConnectionConfig(url)

      if (!current()) {
        return
      }

      // A pre-save sign-in settles the id the later save will reuse; the
      // registry host pins it into the draft so both agree on the jar. A
      // cancelled/failed login wrote no session and must not pin an id.
      const settledId = settledLoginId(result)
      if (settledId) {
        onOAuthLoginSettled?.(settledId)
      }

      const sessionToken = sessionTokenAfterLogin(authMode, result)
      if (sessionToken !== undefined) {
        setSessionToken(sessionToken)
      }

      setOAuthConnected(Boolean(result.connected))

      if (result.connected) {
        notify({ kind: 'success', title: g.signedIn, message: signedInMessage(authMode, host, providerLabel, t) })
      } else if (!result.cancelled) {
        // A Deny in the browser is the user's choice: no error.
        const message = host === 'first-run' ? t.install.signInIncomplete : t.boot.failure.signInIncompleteMessage
        reportError(
          result.error ? `${message}: ${result.error}` : message,
          t.boot.failure.signInIncompleteTitle,
          'warning'
        )
      }
    } catch (err) {
      if (current()) {
        reportError(err, g.signInFailed)
      }
    } finally {
      if (current()) {
        setSigningIn(false)
      }
    }
  }

  const signOut = async (): Promise<void> => {
    if (!url) {
      return
    }

    const target: number = targetSeq.current
    const seq: number = ++loginSeq.current
    const current = (): boolean => target === targetSeq.current && seq === loginSeq.current
    invalidateTest()
    setSigningIn(true)

    try {
      const identity = oauthLoginIdentity?.()
      const logoutOptions: DesktopOauthLogoutOptions | undefined =
        authMode === 'proxy' || identity ? { ...(identity ?? {}), authMode } : undefined

      if (logoutOptions) {
        await window.hermesDesktop.oauthLogoutConnectionConfig(url, logoutOptions)
      } else {
        await window.hermesDesktop.oauthLogoutConnectionConfig(url)
      }
      // The signed-out account's chats must not paint on the next launch.
      clearAllSidebarSnapshots()

      if (current()) {
        setOAuthConnected(false)

        if (authMode === 'proxy') {
          clearSessionToken()
        }

        notify({ kind: 'success', title: g.signedOutTitle, message: g.signedOutMessage })
      }
    } catch (err) {
      if (current()) {
        reportError(err, g.signOutFailed)
      }
    } finally {
      if (current()) {
        setSigningIn(false)
      }
    }
  }

  return { signingIn, invalidateLogin, clearSigningIn, signIn, signOut }
}
