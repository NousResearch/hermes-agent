const MISSING_ROUTE = /(?:^|\s)(?:404|405)(?::?\s*(?:\{"detail":\s*")?(?:Not Found|Method Not Allowed)(?:"\})?)?$/i

/** The gateway predates this Marketplace request. A 404 about one agent says so in its own words. */
export const missingRoute = (error: Error | null | undefined) => MISSING_ROUTE.test(error?.message ?? '')

const release = (version: string) =>
  /^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?/
    .exec(version.trim())
    ?.slice(1)
    .map(n => Number(n ?? 0))

/** Whether `range` asks for a later release than `version`. Unreadable input is left to the gateway to judge. */
export function needsNewerHermes(range: string, version: string | undefined) {
  const current = release(version ?? '')
  if (!current) {
    return false
  }
  return range.split(',').some(clause => {
    const [, op = '>=', wanted = ''] = /^\s*(>=|==|>|<=|<|!=)?\s*(.*)$/.exec(clause) ?? []
    const target = release(wanted)
    if (!target || op.startsWith('<') || op === '!=') {
      return false
    }
    const difference = target.map((part, index) => part - current[index]).find(part => part !== 0) ?? 0
    return op === '>' ? difference >= 0 : difference > 0
  })
}

/** Whether `version` is a release that `needsNewerHermes` can compare. */
export const readableVersion = (version: string | undefined) => Boolean(release(version ?? ''))

/** The request ended without an answer: it took too long, or never got there. */
export const unanswered = (error: unknown) =>
  /timed out|network request failed|failed to fetch|ECONN/i.test(error instanceof Error ? error.message : '')

const HTTP_ERROR = /(?:^|\s)([45]\d\d):\s*([\s\S]*)$/

/** What the gateway answered to a refused request. Nothing when it did not answer at all. */
export function refusal(error: unknown) {
  const [, status, body] = HTTP_ERROR.exec(error instanceof Error ? error.message : '') ?? []
  if (!status) {
    return undefined
  }
  let detail: unknown
  try {
    detail = JSON.parse(body).detail
  } catch {
    // A proxy answers in its own format.
  }
  return { status: Number(status), detail: typeof detail === 'string' ? detail : '' }
}

/** The newest agent format this app reads. */
const SUPPORTED_MANIFEST_VERSION = 1

/** A listing's format number, 1 when absent, or undefined when it is not a positive integer. */
export function manifestVersion(row: { manifestVersion?: unknown; manifest_version?: unknown }) {
  const version = row.manifestVersion ?? row.manifest_version ?? 1
  return typeof version === 'number' && Number.isInteger(version) && version > 0 ? version : undefined
}

export const newerFormat = (version: number | undefined) => (version ?? 1) > SUPPORTED_MANIFEST_VERSION

const NEWER_HERMES = 'This agent needs a newer version of Hermes. Update Hermes first.'

/** The gateway's own words when only a newer Hermes on that machine can read the agent. */
export function newerHermesDetail(error: unknown) {
  const answer = refusal(error)
  return answer?.status === 400 && answer.detail === NEWER_HERMES ? answer.detail : undefined
}
