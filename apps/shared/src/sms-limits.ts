/** The profile setting shared by the SMS channel editors. Store whole cents, display USD. */
export const smsFields = [
  ['monthly_cents', 2000, 1],
  ['reserve_cents', 200, 0],
  ['warning_cents', 1500, 0],
  ['segment_cents', 2, 1],
  ['daily_segments', 100, 1],
  ['burst_messages', 10, 1],
  ['burst_minutes', 5, 1],
  ['duplicate_minutes', 5, 0]
] as const

export function supportsSmsLimits(platform: { id: string; settings?: readonly string[]; relay_exclusive?: boolean }) {
  return platform.id === 'sms' && !platform.relay_exclusive && platform.settings?.includes('send_limits')
}

export type SmsField = (typeof smsFields)[number][0]
export interface SmsDraft {
  enabled: boolean
  values: Record<SmsField, string>
}

type Problem = 'amount' | 'minutes' | 'count' | 'reserve' | 'warning'

function record(value: unknown): Record<string, unknown> | null {
  if (value === undefined) {
    return {}
  }
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
}

export function readSmsDraft(config: Record<string, unknown>): SmsDraft | null {
  const platforms = record(config.platforms)
  const sms = platforms && record(platforms.sms)
  const extra = sms && record(sms.extra)
  if (!sms || !extra) {
    return null
  }
  const saved = record('send_limits' in extra ? extra.send_limits : sms.send_limits)
  if (!saved || (Object.keys(saved).length && typeof saved.enabled !== 'boolean')) {
    return null
  }
  if (Object.keys(saved).some(key => key !== 'enabled' && !smsFields.some(([name]) => name === key))) {
    return null
  }
  const values = {} as SmsDraft['values']
  for (const [key, initial] of smsFields) {
    const value = key in saved ? saved[key] : initial
    if (typeof value !== 'number' || !Number.isInteger(value)) {
      return null
    }
    values[key] = key.endsWith('_cents') ? (value / 100).toFixed(2) : String(value)
  }
  return { enabled: saved.enabled === true, values }
}

export function smsLimitsEdit(initial: SmsDraft, enabled: boolean, values: SmsDraft['values']) {
  const limits = {} as Record<SmsField, number>
  const errors: Partial<Record<SmsField, Problem>> = {}
  for (const [key, , min] of smsFields) {
    const money = key.endsWith('_cents')
    const minutes = key.endsWith('_minutes')
    const input = values[key].trim().replace(',', '.')
    const valid = money ? /^(?:\d+\.?\d{0,2}|\.\d{1,2})$/.test(input) : /^\d+$/.test(input)
    const n = money ? Math.round(Number(input) * 100) : Number(input)
    limits[key] = n
    if (!valid || n < min || n > (minutes ? 1440 : 100_000_000)) {
      errors[key] = money ? 'amount' : minutes ? 'minutes' : 'count'
    }
  }
  const cutoff = limits.monthly_cents - limits.reserve_cents
  if (!Object.keys(errors).length) {
    if (cutoff < limits.segment_cents) {
      errors.reserve_cents = 'reserve'
    } else if (limits.warning_cents > cutoff) {
      errors.warning_cents = 'warning'
    }
  }
  const valid = !Object.keys(errors).length
  const changed =
    enabled !== initial.enabled || (enabled && smsFields.some(([key]) => values[key] !== initial.values[key]))
  // A partial PUT merges only this setting. Turning limits off keeps the last saved numbers.
  const block = enabled ? { enabled, ...limits } : { enabled }
  const patch = changed && (!enabled || valid) ? { platforms: { sms: { extra: { send_limits: block } } } } : null
  return { errors, patch, cutoff: valid ? (cutoff / 100).toFixed(2) : null }
}
