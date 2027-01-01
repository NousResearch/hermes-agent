/**
 * oauth-session-recovery.ts
 *
 * One cookie-authed request with its recovery: a gate 401 earns one silent
 * re-login and one retry (retryCookie401WithLogin), and session cookies the
 * gateway provably does not read are deleted instead of counted as a session.
 *
 * Why the deletion exists: a gateway's Webapp reads only the cookie names that
 * carry its own gateway suffix, while an older backend on the same address set
 * the bare names. After the address moves to the gateway, the old cookies still
 * look like a session to Desktop, so every sign-in window closed at once and
 * every request was refused again.
 *
 * Proof, not a guess: the request carried an explicit `Cookie` header built by
 * Desktop from its own mirror, that header named a session access- or
 * refresh-token cookie, and the gate still answered its own 401
 * `unauthenticated` / `no_cookie`. A cookie Desktop cannot show it sent (the
 * network stack may simply not have attached it) proves nothing.
 *
 * The deletion is destructive, so a proven name is removed only when all of
 * these also hold, and anything ambiguous is kept:
 *   - the jar cookie's `Path` is the refusing gate's own cookie path, read from
 *     the `login_url` of its 401 (`<mount>/login`): a cookie another mount on
 *     the same host set is sent here too, and still works there;
 *   - the jar cookie's value is still the value that was refused: a sign-in
 *     that finished while the request was pending has replaced it;
 *   - the jar and the mirror are the ones the refused attempt itself used,
 *     never ones looked up again when the refusal arrives;
 *   - no sign-in for that jar is running;
 *   - nothing else that keeps cookies in that jar could own this host's
 *     cookies (legacyJarHostShared in oauth-partition.ts). A cookie carries no
 *     port: in the legacy shared jar a second gateway on the same host keeps
 *     its sign-in under its own cookie suffix, an older backend there keeps
 *     the bare names, and both are sent to every port of that host. Desktop
 *     cannot tell whose a refused cookie is, so on a shared host it deletes
 *     nothing. A connection's own jar holds only its own cookies.
 * The mirror entry goes only with its jar cookie (or when the jar holds no
 * such cookie) and only while it still holds the refused value.
 *
 * One owner per attempt. The connection list can change while a request is
 * pending, and it decides which partition (and so which jar and which mirror)
 * an address rides. Each attempt resolves its partition and that partition's
 * jar together, builds its header from that partition's mirror and reports
 * the pair; a refusal is handled against that pair only. Nothing is kept from
 * a finished attempt: the mirror clear before the re-login and the seed after
 * it look the owner up again, so they act on the jar the sign-in fills and the
 * retry will send from. A sign-in that landed in a new partition is therefore
 * never answered with the old partition's cookies.
 *
 * Kept free of `electron` imports: main.ts injects the request, the mirror,
 * the owner lookup and the login window.
 */

import { readJsonErrorBody, readStatusCode } from './api-transport'
import { isSessionTokenCookieName } from './connection-config'
import { SilentLoginSuppressedError } from './oauth-login-flights'
import { retryCookie401WithLogin } from './oauth-rest-request'
import { originKeyFor, type RemoteSessionCookieStore } from './remote-session-cookies'

interface JarCookie {
  domain?: string
  name: string
  path?: string
  secure?: boolean
  value?: string
}

export interface SessionCookieJar {
  get(filter: { url: string }): Promise<JarCookie[]>
  remove(url: string, name: string): Promise<void>
}

/** A partition with its cookie jar (absent before the app can open a session). */
export interface SessionCookieOwner {
  jar?: SessionCookieJar
  partition: string
}

export interface SessionCookieRecoveryDeps<T> {
  /**
   * One network attempt. It resolves its own owner, and reports it with the
   * `Cookie` header it attached from that partition's mirror ('' when the
   * caller supplied its own or none was sent).
   */
  attempt: (noteSent: (cookieHeader: string, owner: SessionCookieOwner) => void) => Promise<T>
  /**
   * False for addresses that never sign in with cookies (Hermes Cloud agents
   * hold exchanged bearers): a refused request there is not retried through
   * a cookie login window. Defaults to true.
   */
  cookieLoginAllowed?: boolean
  log: (message: string) => void
  /** The silent re-login for a refused request; rejects when it did not sign in. */
  login: (origin: string) => Promise<unknown>
  /** True when another owner of cookies in `partition`'s jar could have set this host's cookies. */
  hostShared: (partition: string, url: string) => boolean
  /** True while a sign-in for this partition's jar and origin is in flight. */
  loginRunning: (partition: string, origin: string) => boolean
  mirror: Pick<RemoteSessionCookieStore, 'clear' | 'forget' | 'recordFromJar'>
  /** The owner this address resolves to right now. */
  owner: () => SessionCookieOwner
}

/** The session-token cookies in a `Cookie` header Desktop built, name to value. */
export function sessionCookiesIn(cookieHeader: string): Map<string, string> {
  const sent = new Map<string, string>()

  for (const pair of cookieHeader.split(';')) {
    const eq = pair.indexOf('=')
    const name = (eq < 0 ? pair : pair.slice(0, eq)).trim()

    if (eq > 0 && isSessionTokenCookieName(name)) {
      sent.set(name, pair.slice(eq + 1).trim())
    }
  }

  return sent
}

/**
 * The session cookies this refusal proves the gateway does not read: the ones
 * Desktop sent explicitly on a request the gate answered with its own 401
 * `unauthenticated` / `no_cookie`.
 */
export function unreadSessionCookieNames(error: unknown, sentCookieHeader: string): string[] {
  const body = readStatusCode(error) === 401 ? readJsonErrorBody(error) : null

  if (!sentCookieHeader || body?.error !== 'unauthenticated' || body.reason !== 'no_cookie') {
    return []
  }

  return [...sessionCookiesIn(sentCookieHeader).keys()]
}

/**
 * The `Path` the refusing gate gives its own cookies, from the `login_url` of
 * its 401 (`<mount>/login`, optionally `?next=...`): the mount, or `/` at the
 * root. Null when the body does not have that shape.
 */
function gateCookiePath(error: unknown): null | string {
  const loginUrl = readJsonErrorBody(error)?.login_url
  const mount = typeof loginUrl === 'string' ? /^((?:\/[^/?#]+)*)\/login(?:\?.*)?$/.exec(loginUrl) : null

  return mount ? mount[1] || '/' : null
}

/** Removes the refused cookies from the jar that sent them; returns how many jar cookies went. */
async function removeUnread(
  jar: SessionCookieJar,
  url: string,
  sent: Map<string, string>,
  gatePath: string,
  forget: (name: string, value: string) => void
): Promise<number> {
  const held = (await jar.get({ url })).filter(cookie => sent.has(cookie.name))
  let removed = 0

  for (const [name, value] of sent) {
    const sameName = held.filter(cookie => cookie.name === name)
    const doomed = sameName.filter(cookie => (cookie.path || '/') === gatePath && cookie.value === value)

    for (const cookie of doomed) {
      const host = String(cookie.domain || new URL(url).hostname).replace(/^\./, '')

      await jar.remove(`${cookie.secure ? 'https' : 'http'}://${host}${cookie.path || '/'}`, name)
      removed += 1
    }

    // The mirror stays in step with the jar: a cookie that was kept stays mirrored.
    if (doomed.length || !sameName.length) {
      forget(name, value)
    }
  }

  return removed
}

export function requestWithSessionCookieRecovery<T>(
  url: string,
  options: { method?: unknown; replayOn401?: unknown },
  deps: SessionCookieRecoveryDeps<T>
): Promise<T> {
  const origin = originKeyFor(url) ?? url
  const { mirror } = deps

  const attempt = async (): Promise<T> => {
    const sent: { header: string; owner?: SessionCookieOwner } = { header: '' }

    try {
      return await deps.attempt((header, owner) => {
        sent.header = header
        sent.owner = owner
      })
    } catch (error) {
      const gatePath = unreadSessionCookieNames(error, sent.header).length ? gateCookiePath(error) : null
      const { jar, partition } = sent.owner ?? { partition: '' }

      // A request that joins a running sign-in must not delete cookies under it.
      if (gatePath && jar && !deps.loginRunning(partition, origin)) {
        try {
          // On a shared host the refused cookie may be another gateway's working session.
          const removed = deps.hostShared(partition, url)
            ? 0
            : await removeUnread(jar, url, sessionCookiesIn(sent.header), gatePath, (name, value) =>
                mirror.forget(partition, url, name, value)
              )

          if (removed) {
            deps.log(`Removed ${removed} session cookie(s) the gateway at ${new URL(url).host} does not read.`)
          }
        } catch (removeError) {
          deps.log(`Removing unread session cookies failed: ${(removeError as Error)?.message || removeError}`)
        }
      }

      throw error
    }
  }

  return attempt().catch(error =>
    retryCookie401WithLogin(error, options, {
      cookieLoginAllowed: deps.cookieLoginAllowed,
      // The mirror of the jar the sign-in is about to fill, looked up now. One
      // burst shares one clear: a joiner must not wipe it under the running window.
      clearCookies: () => {
        const { partition } = deps.owner()

        if (!deps.loginRunning(partition, origin)) {
          mirror.clear(partition, url)
        }
      },
      login: async () => {
        try {
          await deps.login(origin)
        } catch (reloginError) {
          if (!(reloginError instanceof SilentLoginSuppressedError)) {
            deps.log(
              `Remote session re-login after 401 failed for ${new URL(url).host}: ${(reloginError as Error)?.message || reloginError}`
            )
          }

          throw reloginError
        }

        // The retry must carry what the sign-in left in the jar: a valid cookie
        // then recovers, and one the gateway does not read is proven unread. The
        // owner is looked up now, as the retry will: never the refused attempt's.
        try {
          const { jar, partition } = deps.owner()

          mirror.recordFromJar(partition, origin, await jar?.get({ url: origin }))
        } catch (seedError) {
          deps.log(`Remote session cookie mirror capture failed: ${(seedError as Error)?.message || seedError}`)
        }
      },
      retry: attempt
    })
  )
}
