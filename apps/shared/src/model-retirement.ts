/**
 * A provider's published retirement day for a model (`ModelOptionProvider.retiring`, `YYYY-MM-DD`).
 * It is a calendar day with no time zone: built and compared as local days, never parsed as an
 * instant (`new Date('2027-01-08')` is UTC midnight, the evening before in the Americas).
 * Python twin: hermes_cli/catalog_retirement.py.
 */
export interface ModelRetirement {
  /** The day in *locale*, e.g. `Jan 8, 2027`. */
  date: string
  /** The day is behind us. The provider may still serve the model, so this never blocks a pick. */
  past: boolean
}

export function modelRetirement(day: unknown, locale?: string, now = new Date()): ModelRetirement | null {
  const parts = typeof day === 'string' ? /^(\d{4})-(\d{2})-(\d{2})$/.exec(day) : null

  if (!parts) {
    return null
  }

  const [year, month, dayOfMonth] = parts.slice(1).map(Number)
  const date = new Date(year, month - 1, dayOfMonth)

  // `2027-02-30` rolls over to March: not a day the provider can have meant.
  if (date.getFullYear() !== year || date.getMonth() !== month - 1 || date.getDate() !== dayOfMonth) {
    return null
  }

  const past = date < new Date(now.getFullYear(), now.getMonth(), now.getDate())
  const options: Intl.DateTimeFormatOptions = { day: 'numeric', month: 'short', year: 'numeric' }

  try {
    return { date: date.toLocaleDateString(locale, options), past }
  } catch {
    // A language pack can carry an id Intl does not accept.
    return { date: date.toLocaleDateString(undefined, options), past }
  }
}

/**
 * The day a catalog row publishes for *model*. OpenRouter lists only the base id of a routing pick
 * (`:nitro`, `@preset/x`); `:free` and the like are models of their own.
 */
export function retirementDay(
  provider: { retiring?: null | Record<string, string>; slug: string } | null | undefined,
  model: string
): string | undefined {
  const days = provider?.retiring

  if (!days || days[model] || provider.slug !== 'openrouter') {
    return days?.[model]
  }

  const base = model.split('@preset/')[0]

  return days[base] ?? days[base.replace(/:(nitro|floor|exacto|online)$/i, '')]
}
