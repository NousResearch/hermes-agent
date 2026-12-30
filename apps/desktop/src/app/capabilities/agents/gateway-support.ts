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
