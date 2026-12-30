/**
 * The form of an address that may be kept in the list of recent pages, or null
 * when the page must not be kept at all. Sign-in returns and one-time links
 * (`/reset/<token>`) are never kept; user info never is; a query or fragment
 * goes when any part of it looks secret.
 */

const SECRET_NAME =
  /token|signature|session|sessid|secret|passw|credential|auth(?!or(?!i))|jwt|saml|assertion|api_?key|^(?:.*[_.-])?(?:sig|sid|pwd|otp|pin|ticket|nonce|state|hmac)$|(?:code|key|keyid)$/i

/** A signed token, or a long run no person would type. */
const SECRET_VALUE = /\beyJ[\w-]{8,}|(?=[\w~-]*\d)(?=[\w~-]*[a-z])[\w~-]{32,}/i

const SIGN_IN_RESULT = /^(?:access_token|id_token|oauth_token|oauth_verifier|samlresponse)$/i
const SIGN_IN_PATH = /\/(?:[\w.-]*callback|acs|signin-oidc)\/?$/i

/** What a page that takes a one-time secret calls itself, as the start of a word in its path. */
const SECRET_PAGE =
  /^(?:activat|apikey|confirm|credential|forgot|invit|joinlink|magic|onetime|optin|optout|otp|passcode|password|passwd|presigned|pwreset|recover|reset|secret(?!ar)|session|sessid|signature|signed|token(?!i)|unsubscri|verif|webhook)/
/** Words that say so only alone: `/login/<token>`, not `/login-screens/<id>`. */
const SECRET_PAGE_ALONE = /^(?:auth|download|email-?login|join|log-?in|oauth|sign-?in|sso)s?$/

const UUID = /[\da-f]{8}-?(?:[\da-f]{4}-?){3}[\da-f]{12}/i
/** `v26`, `iphone15`, `3rd`: a word with a number, not a random run. */
const NUMBERED_WORD = /^(?:[a-z]+\d{1,4}|\d{1,4}[a-z]{1,3})$/i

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

/** `resetPassword`, `reset-password` and `reset.password` all hold `reset` and `password`. */
const words = (segment: string) =>
  segment
    .replace(/([a-z])([A-Z])/g, '$1-$2')
    .toLowerCase()
    .split(/[^a-z\d]+/)
    .filter(Boolean)

const isSecretPage = (segment: string) =>
  SECRET_PAGE_ALONE.test(segment.toLowerCase()) ||
  words(segment).some((word, index, all) => SECRET_PAGE.test(word) || SECRET_PAGE.test(word + (all[index + 1] ?? '')))

/** A UUID, a long hex run, or a run of letters and digits nobody would name a page. */
function looksRandom(segment: string): boolean {
  const runs = segment.split(/[^a-z\d]+/i)
  const mixed = runs.filter(run => /\d/.test(run) && /[a-z]/i.test(run))

  return (
    UUID.test(segment) ||
    // `ab12-cd34-ef56`
    mixed.length > 2 ||
    mixed.some(run => run.length >= 8 && !NUMBERED_WORD.test(run)) ||
    runs.some(
      run =>
        /^[\da-f]{16,}$/i.test(run) ||
        // Letters only: too long for a word, or upper and lower case without a pattern.
        /^(?:[a-z]{24,}|[A-Z]{24,})$/.test(run) ||
        (run.length >= 12 && /[a-z]/.test(run) && /[A-Z]{2,}[a-z]+[A-Z]|[A-Z][a-z][A-Z]/.test(run))
    )
  )
}

/** The page is a one-time link: its path says what for, and carries the secret. */
function isSecretPath(path: string): boolean {
  const text = decoded(decoded(path))
  const segments = text.split(/[/;]/).filter(Boolean)

  return (
    /\beyJ[\w-]{8,}/.test(text) ||
    segments.some(segment => /^[^=]+=./.test(segment) && SECRET_NAME.test(segment.split('=')[0])) ||
    (segments.some(isSecretPage) && segments.some(looksRandom))
  )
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

  // `#/route` is a page of its own, `#section` a place on the page.
  const route = /^#!?\//.test(url.hash) ? url.hash.replace(/^#!?/, '').split('?')[0] : ''

  if (
    (url.protocol !== 'http:' && url.protocol !== 'https:') ||
    isSignInReturn(url) ||
    isSecretPath(url.pathname) ||
    isSecretPath(route)
  ) {
    return null
  }

  url.username = ''
  url.password = ''

  const secret = looksSecret(url.search) || looksSecret(url.hash)

  // `/reset?token=…` is an empty form without its token: nothing to come back to.
  if (secret && `${url.pathname}/${route}`.split('/').some(isSecretPage)) {
    return null
  }

  if (looksSecret(url.search)) {
    url.search = ''
  }

  if (!route || looksSecret(url.hash)) {
    url.hash = ''
  }

  return url.href.length > MAX_URL ? null : url.href
}
