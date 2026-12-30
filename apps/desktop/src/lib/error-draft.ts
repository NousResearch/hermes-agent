import { redactBrowserLogText } from './browser-client-log-redaction'

/** Enough for any error a person can act on; a longer one is a log. */
const MAX_QUOTED = 1500
/** Read before the clean-up: far more than is quoted, so a word cut here never reaches the draft. */
const MAX_READ = 20_000

// The whole login of any URL scheme (`postgres://me:pw@db`, `https://token@host`), not only the password.
const URL_LOGIN_RE = /\b([a-z][a-z0-9+.-]*:\/\/)[^\s/"'<>]+@/gi

const HIDDEN = '[REDACTED]'

// Shapes the shared log rules leave alone. They stay here: those rules also decide what the logs keep and which
// sent messages the message box offers again.
const SECRET_RES: [RegExp, string][] = [
  // V8 quotes the text it could not read, which can start in the middle of a key.
  [/(?:\.\.\.)?"(?:[^\r\n])*"(?:\.\.\.)?(?= is not valid JSON)/g, HIDDEN],
  // `GITLAB_TOKEN=…`, `"X-Key": …`, quoted or not, with escaped quotes inside or around the value.
  [
    /((?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*[_-](?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PWD|CREDENTIAL)S?\\?["']?[ \t]*[:=][ \t]*)(?:\\"[^\r\n]*?(?:\\"|$)|"(?:\\[^\r\n]|[^"\\\r\n])*\\?"?|'(?:\\[^\r\n]|[^'\\\r\n])*\\?'?|[^\s,;}&"']+)/gim,
    `$1${HIDDEN}`
  ],
  [/\bgl(?:pat|oas|dt|rt|cbt|ptt|ft|imt|agent|soat|ffct)-[\w.-]+/g, HIDDEN],
  [/\bbot\d+:[\w-]+/gi, `bot${HIDDEN}`],
  [/(?<![\w/])(\/link(?:@\w+)?[ \t]+)\S+/gi, `$1${HIDDEN}`],
  // A callback address without its host.
  [/([?&#](?:state|code|login_hint)=)[^\s&"'<>]+/gi, `$1${HIDDEN}`]
]

const URL_RE = /\b([a-z][a-z0-9+.-]*:\/\/[^\s"'<>/?#]*)([^\s"'<>?#]*)([^\s"'<>]*)/gi
const WEBHOOK_HOST_RE = /\/\/hooks\.slack(?:-gov)?\.com$/i
const WEBHOOK_PATH_RE = /^(\/api\/webhooks\/).+/i
// The part after one of these is the sign-in itself; a long mix of letters and digits is one anywhere.
const LINK_WORD_RE =
  /^(?:magic(?:[-_]?link)?|verify|invite|join|reset(?:[-_]password)?|confirm|activate|sign[-_]?in|login|token)$/i
const OPAQUE_RE = /^(?=.*\d)(?=.*[a-z])[\w.~-]{24,}$/i

/** An address keeps its host and the readable part of its path: a query can hold a sign-in under any name. */
function plainUrl(_match: string, host: string, path: string, rest: string): string {
  const parts = path.split('/')

  const shown = WEBHOOK_HOST_RE.test(host)
    ? `/${HIDDEN}`
    : parts
        .map((part, index) =>
          part &&
          ((index > 0 && LINK_WORD_RE.test(parts[index - 1] ?? '') && !LINK_WORD_RE.test(part)) || OPAQUE_RE.test(part))
            ? HIDDEN
            : part
        )
        .join('/')
        .replace(WEBHOOK_PATH_RE, `$1${HIDDEN}`)

  return `${host}${shown}${rest.includes('=') ? `${rest[0]}${HIDDEN}` : rest}`
}

// A home folder names the person, and macOS and Windows names may hold spaces: in quotes or before another
// folder the name's end is certain, else capitalised words after it are taken as part of it.
const NAME = String.raw`(?:[^\\/:*?"'\x60<>|\s]+(?: [^\\/:*?"'\x60<>|\s]+){0,3}(?=[\\/"'\x60])|[^\\/:*?"'\x60<>|,;)\]\s]+(?: [A-Z][^\\/:*?"'\x60<>|,;)\]\s]*)*)`

const HOME_RES = [
  new RegExp(String.raw`(?<![\w.-])[a-zA-Z]:[\\/]+[Uu]sers[\\/]+${NAME}`, 'g'),
  new RegExp(String.raw`(?<![\w.-])(?:\/mnt)?(?:\/[a-z])?\/Users\/+${NAME}`, 'g'),
  /(?<![\w.-])\/home\/[^\s/\\:"'`<>,;)\]]+/g,
  /(?<![\w.-])\/root(?=\/|[\s:"'`<>,;)\]]|$)/g
]

// What the message box or the gateway would act on: `@file:secrets.txt` attaches a file, a lone `/name` runs
// a skill. A space or quotes leave the words readable and take the action away.
const REFERENCE_RE =
  /@(?=(?:file|folder|url|image|tool|line|terminal|session|git):)|(?<![\w/])@(?=(?:diff|staged)\b|[a-z][\w-]*:)/gi

const COMMAND_RE = /(^|\s)(\/[a-z][\w-]*)(?=\s|$)/gim

/** `text` with credentials, sign-ins, email addresses and home folders taken out. */
export function withoutPrivateData(text: string): string {
  const urls = text.replace(URL_LOGIN_RE, `$1${HIDDEN}@`).replace(URL_RE, plainUrl)
  const hidden = redactBrowserLogText(
    SECRET_RES.reduce((result, [secret, shown]) => result.replace(secret, shown), urls)
  )

  return HOME_RES.reduce((result, home) => result.replace(home, '~'), hidden)
}

const inert = (text: string) => text.replace(REFERENCE_RE, '@ ').replace(COMMAND_RE, '$1"$2"')

const oneLine = (text: string) => inert(withoutPrivateData(text)).replace(/\s+/g, ' ').trim()

export interface ErrorDraftCopy {
  intro: string
  failed: (what: string) => string
  page: (name: string) => string
  quoted: string
}

export interface ErrorDraftParts {
  detail?: string
  message: string
  page?: string
  title?: string
}

/**
 * The unsent message about an error: what failed, where the person was, and the error itself. Every line of
 * the error starts with `> `, so none of it reads as part of the request.
 */
export function errorDraft({ detail, message, page, title }: ErrorDraftParts, copy: ErrorDraftCopy): string {
  const error = [message, detail && detail !== message ? detail : ''].filter(Boolean).join('\n')
  const read = error.length > MAX_READ ? error.slice(0, MAX_READ).replace(/\S{1,200}$/, '') : error
  const clean = inert(withoutPrivateData(read)).trim()
  // Cut after redaction: half a key no longer looks like one.
  const quoted = clean.length > MAX_QUOTED ? `${clean.slice(0, MAX_QUOTED).trimEnd()}…` : clean
  const facts = [title && copy.failed(oneLine(title)), page && copy.page(oneLine(page))].filter(Boolean)

  return [
    copy.intro,
    ...(facts.length ? [facts.join('\n')] : []),
    [copy.quoted, ...quoted.split(/\r\n|[\n\r\u2028\u2029]/).map(line => `> ${line}`.trimEnd())].join('\n')
  ].join('\n\n')
}
