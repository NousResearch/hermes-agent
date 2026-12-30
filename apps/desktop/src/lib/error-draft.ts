import { redactBrowserLogText } from './browser-client-log-redaction'

/** Enough for any error a person can act on; a longer one is a log. */
const MAX_QUOTED = 1500
/** What failed, or a page's name: one short line. */
const MAX_FACT = 200
/** Read before the clean-up: far more than is quoted, so a word cut here never reaches the draft. */
const MAX_READ = 20_000

const HIDDEN = '[REDACTED]'

const PRIVATE_KEY = String.raw`[A-Z0-9 ]{0,40}PRIVATE KEY(?: BLOCK)?-----`
const SECRET_WORDS = 'key|token|secret|password|passwd|passphrase|pass|pwd|credential'
const CAPITAL_WORDS = SECRET_WORDS.replace(/\b[a-z]/g, letter => letter.toUpperCase())
// `API_KEY`, `x-key`, `apiToken`; never `keyboard` or `monkey`.
const SECRET_NAME = String.raw`(?<![\w-])[\w-]+(?<=[_-](?:${SECRET_WORDS}|${SECRET_WORDS.toUpperCase()}|${CAPITAL_WORDS})[sS]?|[a-z0-9](?:${CAPITAL_WORDS})s?)`
const SECRET_VALUE = String.raw`\\+"[^\r\n]*?(?:\\+"|$)|"(?:\\[^\r\n]|[^"\\\r\n])*\\?"?|'(?:\\[^\r\n]|[^'\\\r\n])*\\?'?|[^\s,;}&"'][^\s,;}&]*`

// Shapes the shared log rules leave alone. They stay here: those rules also decide what the logs keep and which
// sent messages the message box offers again. Each starts at one certain place, so a long text stays quick.
const SECRET_RES: [RegExp, string][] = [
  // Cut off before its end, a key runs to the end of its text.
  [new RegExp(String.raw`-----BEGIN ${PRIVATE_KEY}[\s\S]*?(?:-----END ${PRIVATE_KEY}|$)`, 'g'), HIDDEN],
  // The whole login of any URL scheme (`postgres://me:pw@db`, `https://token@host`). A password may hold a slash;
  // `host:8080/@user` is an address.
  [
    /(?<![a-z0-9+.-])([a-z0-9+.-]+:(?:\\?\/){2})(?:[^\s/\\"'<>]+@|[^\s/:@"'<>]*:(?:(?!\d+\/)[^\s"'<>]{0,1000}|[^\s"'<>]{0,1000}[^\s/"'<>])@)/gi,
    `$1${HIDDEN}@`
  ],
  // V8 quotes the text it could not read, which can start in the middle of a key.
  [/^([^"\r\n]*?)(?:\.\.\.)?"[^\r\n]*"(?:\.\.\.)?(?= is not valid JSON)/gm, `$1${HIDDEN}`],
  // `GITLAB_TOKEN=…`, `"apiToken": …`, quoted or not, with escaped quotes inside or around the value. A count
  // (`max_tokens: 4096`) is no secret.
  [
    new RegExp(
      String.raw`(${SECRET_NAME}\\*["']?[ \t]*[:=][ \t]*)(?!(?<=(?:[Tt]okens|TOKENS)\W*)\d+(?![^\s,;}]))(?:${SECRET_VALUE})`,
      'gm'
    ),
    `$1${HIDDEN}`
  ],
  [/\bgl(?:pat|oas|dt|rt|cbt|ptt|ft|imt|agent|soat|ffct)-[\w.-]+/g, HIDDEN],
  [/\bbot\d+:[\w-]+/gi, `bot${HIDDEN}`],
  [/(?<![\w/])(\/link(?:@\w+)?[ \t]+)\S+/gi, `$1${HIDDEN}`],
  // A callback address without its host.
  [/([?&#](?:state|code|login_hint)=)[^\s&"'<>]+/gi, `$1${HIDDEN}`]
]

const URL_RE = /(?<![a-z0-9+.-])([a-z0-9+.-]+:\/\/[^\s"'<>/?#]*)([^\s"'<>?#]*)([^\s"'<>]*)/gi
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

  const secret = rest.includes('=') || rest.split(/[?#&]/).some(part => OPAQUE_RE.test(part))

  return `${host}${shown}${secret ? `${rest[0]}${HIDDEN}` : rest}`
}

// A home folder names the person, and macOS and Windows names may hold spaces: in quotes or before another
// folder the name's end is certain, else capitalised words after it are taken as part of it.
const NAME = String.raw`(?:[^\\/:*?"'\x60<>|\s]+(?: [^\\/:*?"'\x60<>|\s]+){0,3}(?=[\\/"'\x60])|[^\\/:*?"'\x60<>|,;)\]\s]+(?: [A-Z][^\\/:*?"'\x60<>|,;)\]\s]*)*)`

// Slashes may be escaped, as in JSON. A path starts after a break, or after a written-out `\n`.
const SLASH = String.raw`\\{0,4}\/`
const PATH_START = String.raw`(?:(?<![\w.-])|(?<=\\[nrt]))`
const USERS = '(?:[Uu]sers|USERS)'

const HOME_RES = [
  // A network share or a Linux on Windows: `\\server\c$\Users\name`, `\\wsl$\Ubuntu\home\name`.
  new RegExp(String.raw`(?<!\\)\\{2,}[^\\/\s"'<>|]+(?:[\\/]+[^\\/\s"'<>|]+)?[\\/]+(?:${USERS}|home)[\\/]+${NAME}`, 'g'),
  new RegExp(String.raw`${PATH_START}[a-zA-Z]:[\\/]+${USERS}[\\/]+${NAME}`, 'g'),
  new RegExp(String.raw`${PATH_START}(?:${SLASH}mnt)?(?:${SLASH}[a-z])?${SLASH}Users[\\/]*\/${NAME}`, 'g'),
  new RegExp(String.raw`${PATH_START}${SLASH}home${SLASH}[^\s/\\:"'\x60<>,;)\]]+`, 'g'),
  new RegExp(String.raw`${PATH_START}${SLASH}root(?=[\\/\s:"'\x60<>,;)\]]|$)`, 'g')
]

// What the message box or the gateway would act on: `@file:secrets.txt` attaches a file, a lone `/name` runs
// a skill. A space or quotes leave the words readable and take the action away.
const REFERENCE_RE =
  /@(?=(?:file|folder|url|image|tool|line|terminal|session|git):)|(?<![\w/])@(?=(?:diff|staged)\b|[a-z][\w-]*:)/gi

const COMMAND_RE = /(^|\s)(\/[a-z][\w-]*)(?=\s|$)/gim

/** `text` with credentials, sign-ins, email addresses and home folders taken out. */
export function withoutPrivateData(text: string): string {
  const known = SECRET_RES.reduce((result, [secret, shown]) => result.replace(secret, shown), text)
  const hidden = redactBrowserLogText(known.replace(URL_RE, plainUrl))

  return HOME_RES.reduce((result, home) => result.replace(home, '~'), hidden)
}

const inert = (text: string) => text.replace(REFERENCE_RE, '@ ').replace(COMMAND_RE, '$1"$2"')

/** Cleaned before the final cut: half a key no longer looks like one. */
const clean = (text: string) =>
  inert(withoutPrivateData(text.length > MAX_READ ? text.slice(0, MAX_READ).replace(/\S{1,200}$/, '') : text)).trim()

const cut = (text: string, max: number) => (text.length > max ? `${text.slice(0, max).trimEnd()}…` : text)

const oneLine = (text: string) => cut(clean(text).replace(/\s+/g, ' '), MAX_FACT)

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
  // Each on its own: a key cut off in the message must not take the detail with it.
  const parts = [message, detail && detail !== message ? detail : ''].map(part => clean(part ?? ''))
  const quoted = cut(parts.filter(Boolean).join('\n'), MAX_QUOTED)
  const facts = [title && copy.failed(oneLine(title)), page && copy.page(oneLine(page))].filter(Boolean)

  return [
    copy.intro,
    ...(facts.length ? [facts.join('\n')] : []),
    [copy.quoted, ...quoted.split(/\r\n|[\n\r\u2028\u2029]/).map(line => `> ${line}`.trimEnd())].join('\n')
  ].join('\n\n')
}
