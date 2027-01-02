/**
 * The form of an address that may be kept in the list of recent pages, or null
 * when the page must not be kept at all. The address is decoded once and judged
 * as one text, so nothing depends on which part of it, or which encoding, a
 * secret sits in. User info is never kept.
 */

/** What a page for signing in, or for a one-time link, calls itself. Letters may
 *  touch it (`resetPassword`), except where that makes another word (`preset`). */
const SECRET_PAGE = new RegExp(
  [
    'activat|callback|confirm|credential|forgot|invit|magic[-_. ]?link|passcode|passw|recover|saml|unsubscri|verif|webhook',
    '(?<!p)reset|(?<![bs])session|secret(?!ar)|token(?!i)|\\bey-?j[\\w-]{8}',
    'oauth|(?<![a-z])auth(?!or(?!i))|login|log[-_. ]in(?![a-z])|sign[-_. ]?(?:in|on|up)(?![a-z])',
    '(?<![a-z])(?:(?:pre)?signed|acs|join|oidc|otp|sso|one[-_. ]?time|opt[-_. ]?(?:in|out))(?![a-z])'
  ].join('|')
)

/** Parameters dropped from the pages that are kept. */
const SECRET_NAME =
  /signature|sessid|api[_-]?key|(?:code|key|key-?id)$|^(?:.*[_.-])?(?:sig|sid|pwd|pin|ticket|nonce|state|hmac|jwt)$/i

const UUID = /[\da-f]{8}-?(?:[\da-f]{4}-?){3}[\da-f]{12}/i
/** `v26`, `iphone15`, `3rd`: a word with a number, not a random run. */
const NUMBERED_WORD = /^(?:[a-z]+\d{1,4}|\d{1,4}[a-z]{1,3})$/i

const MAX_URL = 2_048

/** `text` with every layer of percent-encoding off, broken bytes left as they are. */
function decoded(text: string): string {
  let plain = text

  for (let previous = ''; previous !== plain; ) {
    previous = plain
    plain = plain.replace(/(?:%[\da-f]{2})+/gi, run => {
      try {
        return decodeURIComponent(run)
      } catch {
        return run.replace(/%[2-7][\da-f]/gi, byte => String.fromCharCode(parseInt(byte.slice(1), 16)))
      }
    })
  }

  return plain
}

/** Every parameter name in the text, also those of an address nested in a value. */
const names = (text: string) => [...text.matchAll(/(?:^|[?&#;/])([^=?&#;/]+)=/g)].map(match => match[1])

const hasSecretName = (text: string) => names(text).some(name => SECRET_NAME.test(name))

/** A UUID, a long number or hex run, or letters and digits nobody would name a page. */
function looksRandom(piece: string): boolean {
  const runs = piece.split(/[^a-z\d]+/i)
  const mixed = runs.filter(run => /\d/.test(run) && /[a-z]/i.test(run))

  return (
    UUID.test(piece) ||
    // `ab12-cd34-ef56`
    mixed.length > 2 ||
    mixed.some(run => run.length >= 8 && !NUMBERED_WORD.test(run)) ||
    runs.some(
      run =>
        /^(?:\d{6,}|[\da-f]{16,})$/i.test(run) ||
        // Letters only: too long for a word, or upper and lower case without a pattern.
        /^(?:[a-z]{24,}|[A-Z]{24,})$/.test(run) ||
        (run.length >= 8 && /[A-Z]{2,}[a-z]+[A-Z]|[A-Z][a-z][A-Z]/.test(run))
    )
  )
}

/** The page signs in or takes a one-time secret, and its address carries something. */
function isSecretPage(address: string): boolean {
  const page = SECRET_PAGE.test(address.replace(/([a-z])([A-Z])/g, '$1-$2').toLowerCase())
  // `#/route` is a path; any other fragment is a value.
  const carries = /[?=]./.test(address) || /#(?!!?\/)./.test(address) || address.split(/[/#;]/).some(looksRandom)
  // A sign-in may come back to a page with an ordinary name.
  const given = names(address)

  return (page && carries) || (given.includes('state') && (given.includes('code') || given.includes('error')))
}

const withoutSecrets = (query: string) =>
  query
    .split('&')
    .filter(part => !hasSecretName(decoded(part)))
    .join('&')

export function recentPageUrl(raw: string): null | string {
  let url: URL

  try {
    url = new URL(raw)
  } catch {
    return null
  }

  // `#/route` is a page of its own, `#section` a place on the page.
  const [route, ...routeQuery] = /^#!?\//.test(url.hash) ? url.hash.split('?') : ['']

  if (
    (url.protocol !== 'http:' && url.protocol !== 'https:') ||
    isSecretPage(decoded(url.pathname + url.search + url.hash)) ||
    // A path cannot lose a part and still lead to its page.
    hasSecretName(decoded(url.pathname + route))
  ) {
    return null
  }

  const query = withoutSecrets(routeQuery.join('?'))

  url.username = ''
  url.password = ''
  url.search = withoutSecrets(url.search.slice(1))
  url.hash = query ? `${route}?${query}` : route

  return url.href.length > MAX_URL ? null : url.href
}
