/**
 * oauth-session-recovery.ts
 *
 * One cookie-authed request with its recovery: a gate 401 earns one silent
 * re-login and one retry (retryCookie401WithLogin).
 *
 * Kept free of `electron` imports: main.ts injects the request, the mirror and
 * the login window.
 */

import { retryCookie401WithLogin } from './oauth-rest-request'
import { originKeyFor, type RemoteSessionCookieStore } from './remote-session-cookies'

export interface SessionCookieRecoveryDeps<T> {
  /** One network attempt. */
  attempt: () => Promise<T>
  log: (message: string) => void
  /** The silent re-login for a refused request; rejects when it did not sign in. */
  login: (origin: string) => Promise<unknown>
  /** True while a sign-in for this jar and origin is in flight. */
  loginRunning: (origin: string) => boolean
  mirror: Pick<RemoteSessionCookieStore, 'clear'>
  partition: string
}

export function requestWithSessionCookieRecovery<T>(
  url: string,
  options: { method?: unknown; replayOn401?: unknown },
  deps: SessionCookieRecoveryDeps<T>
): Promise<T> {
  const origin = originKeyFor(url) ?? url
  const { mirror, partition } = deps

  return deps.attempt().catch(error =>
    retryCookie401WithLogin(error, options, {
      // One burst shares one clear: a joiner must not wipe the mirror the
      // running window is about to fill.
      clearCookies: () => {
        if (!deps.loginRunning(origin)) {
          mirror.clear(partition, url)
        }
      },
      login: async () => {
        try {
          await deps.login(origin)
        } catch (reloginError) {
          deps.log(
            `Remote session re-login after 401 failed for ${new URL(url).host}: ${(reloginError as Error)?.message || reloginError}`
          )

          throw reloginError
        }
      },
      retry: deps.attempt
    })
  )
}
