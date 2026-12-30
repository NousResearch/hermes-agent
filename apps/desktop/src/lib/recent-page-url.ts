/**
 * The form of an address that may be kept in the list of recent pages, or null
 * when the page must not be kept at all. Sign-in returns are never kept; user
 * info never is; a query or fragment goes when any part of it looks secret.
 */

const SECRET_NAME =
  /token|signature|session|sessid|secret|passw|credential|auth(?!or(?!i))|jwt|saml|assertion|api_?key|^(?:.*[_.-])?(?:sig|sid|pwd|otp|pin|ticket|nonce|state|hmac)$|(?:code|key|keyid)$/i

/** A signed token, or a long run no person would type. */
const SECRET_VALUE = /\beyJ[\w-]{8,}|(?=[\w~-]*\d)(?=[\w~-]*[a-z])[\w~-]{32,}/i

const SIGN_IN_RESULT = /^(?:access_token|id_token|oauth_token|oauth_verifier|samlresponse)$/i
const SIGN_IN_PATH = /\/(?:[\w.-]*callback|acs|signin-oidc)\/?$/i

const MAX_URL = 2_048

function decoded(text: string): string {
  try {
    return decodeURIComponent(text)
  } catch {
    return text
  }
}

/** Every parameter name in the text, also those of an address nested in a value. */
const names = (text: string) => [...text.matchAll(/(?:^|[?&#;])([^=?&#;]+)=/g)].map(match => match[1])

function looksSecret(part: string): boolean {
  const text = decoded(decoded(part))

  return names(text).some(name => SECRET_NAME.test(name)) || SECRET_VALUE.test(text)
}

function isSignInReturn(url: URL): boolean {
  const given = [...names(url.search), ...names(url.hash)].map(name => name.toLowerCase())

  return (
    SIGN_IN_PATH.test(url.pathname) ||
    given.some(name => SIGN_IN_RESULT.test(name)) ||
    (given.includes('state') && (given.includes('code') || given.includes('error')))
  )
}

export function recentPageUrl(raw: string): null | string {
  let url: URL

  try {
    url = new URL(raw)
  } catch {
    return null
  }

  if ((url.protocol !== 'http:' && url.protocol !== 'https:') || isSignInReturn(url)) {
    return null
  }

  url.username = ''
  url.password = ''

  if (looksSecret(url.search)) {
    url.search = ''
  }

  // `#section` is a place on the page; `#/route` is a page of its own.
  if (!/^#[/!]/.test(url.hash) || looksSecret(url.hash)) {
    url.hash = ''
  }

  return url.href.length > MAX_URL ? null : url.href
}
