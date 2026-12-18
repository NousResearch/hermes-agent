// When a routine that is still being set up would first run (the create sheet's "First run: …" line
// above its Create button). Pure: the picker's state and a clock in, a moment and how to say it out.
// The schedule runs on the machine's wall clock; the line reads it on the viewer's, which is the
// same clock for every machine that shares the viewer's zone.

export type FirstRunFrequency = 'custom' | 'daily' | 'hourly' | 'monthly' | 'once' | 'weekdays' | 'weekly'

export interface FirstRunPick {
  frequency: FirstRunFrequency
  /** HH:MM, 24h. */
  time: string
  /** Cron day of week, 0 (Sunday) to 6. */
  weekday: string
  /** Day of the month, 1–31. */
  monthday: string
  /** YYYY-MM-DD, for Once. */
  date: string
}

/** `relative`: today or tomorrow, said so. `date`: a weekday and date. `once`: the one run. */
export interface FirstRun {
  at: Date
  style: 'date' | 'once' | 'relative'
}

const CLOCK = /^(\d{1,2}):(\d{2})$/
const ISO_DATE = /^(\d{4})-(\d{2})-(\d{2})$/
const DAY_MS = 86_400_000
/** Enough days to reach a day-31 in a run of short months (Jan 31 → Mar 31 is 59). */
const SEARCH_DAYS = 400

function clockOf(time: string): [number, number] | null {
  const match = CLOCK.exec(time)

  return match && Number(match[1]) < 24 ? [Number(match[1]), Number(match[2])] : null
}

/** A calendar day: its weekday (0 = Sunday) and day of the month. */
interface CalendarDay {
  weekday: number
  monthday: number
}

/** Where a wall-clock time lands: on this device's clock, or in a named IANA zone (a routine pinned to
 *  one runs on that zone's clock, whatever zone the viewer or the agent's machine is in). */
interface WallClock {
  /** Today's [year, month (1–12), day] on this clock. */
  today: (nowMs: number) => [number, number, number]
  /** What this clock reads at `nowMs`, as the UTC instant with the same digits (seconds kept). */
  reading: (nowMs: number) => number
  /** Every instant `y-m-d h:mi` reads on this clock, earliest first: two inside a repeated (fall-back)
   *  hour; inside a skipped (spring-forward) hour, the one the offset before the change gives. Same
   *  rules as the scheduler (both folds of a repeated hour, fold 0 for a skipped one). */
  instants: (y: number, m: number, d: number, h: number, mi: number) => number[]
}

type WallReader = (ms: number) => [number, number, number, number, number]

const MINUTE_MS = 60_000

function wallClock(read: WallReader): WallClock {
  // The zone's offset at an instant: what its clock reads there, minus the instant (to the minute).
  const offsetAt = (ms: number) => {
    const [y, m, d, h, mi] = read(ms)

    return Date.UTC(y, m - 1, d, h, mi) - Math.floor(ms / MINUTE_MS) * MINUTE_MS
  }

  return {
    instants: (y, m, d, h, mi) => {
      const wall = Date.UTC(y, m - 1, d, h, mi)
      // A day either side brackets any single offset change around this wall time.
      const before = wall - offsetAt(wall - DAY_MS)
      const after = wall - offsetAt(wall + DAY_MS)
      const reads = [...new Set([before, after])].filter(at => at + offsetAt(at) === wall).sort((x, z) => x - z)

      return reads.length ? reads : [before]
    },
    reading: nowMs => {
      const [y, m, d, h, mi] = read(nowMs)

      return Date.UTC(y, m - 1, d, h, mi) + (nowMs - Math.floor(nowMs / MINUTE_MS) * MINUTE_MS)
    },
    today: nowMs => {
      const [y, m, d] = read(nowMs)

      return [y, m, d]
    }
  }
}

const LOCAL_CLOCK: WallClock = wallClock(ms => {
  const at = new Date(ms)

  return [at.getFullYear(), at.getMonth() + 1, at.getDate(), at.getHours(), at.getMinutes()]
})

/** A fixed UTC offset as a preview-only clock name, "UTC+05:45" / "UTC-03:30" (never saved on a routine). */
const FIXED_OFFSET = /^UTC([+-])(\d{2}):(\d{2})$/
const MAX_OFFSET_MINUTES = 18 * 60

export function fixedOffsetZone(minutes: number): string {
  const abs = Math.abs(minutes)

  return `UTC${minutes < 0 ? '-' : '+'}${String(Math.floor(abs / 60)).padStart(2, '0')}:${String(abs % 60).padStart(2, '0')}`
}

/** The offset a fixed-offset clock name stands for, or null for any other zone. */
export function fixedOffsetMinutes(zone: string): null | number {
  const match = FIXED_OFFSET.exec(zone)

  if (!match) {
    return null
  }

  const minutes = Number(match[2]) * 60 + Number(match[3])

  return match[1] === '-' ? -minutes : minutes
}

function fixedReader(offset: number): WallReader {
  return ms => {
    const at = new Date(ms + offset * MINUTE_MS)

    return [at.getUTCFullYear(), at.getUTCMonth() + 1, at.getUTCDate(), at.getUTCHours(), at.getUTCMinutes()]
  }
}

function zoneReader(zone: string): WallReader {
  const offset = fixedOffsetMinutes(zone)

  if (offset !== null) {
    return fixedReader(offset)
  }

  const format = new Intl.DateTimeFormat('en-US', {
    day: 'numeric',
    hour: 'numeric',
    hourCycle: 'h23',
    minute: 'numeric',
    month: 'numeric',
    timeZone: zone,
    year: 'numeric'
  })

  return ms => {
    const parts = Object.fromEntries(format.formatToParts(ms).map(part => [part.type, Number(part.value)]))

    return [parts.year, parts.month, parts.day, parts.hour % 24, parts.minute]
  }
}

/** Whether this runtime knows `zone` (a backend can store one a browser's zone data lacks). */
export function isKnownZone(zone: string): boolean {
  return safeZoneReader(zone) !== null
}

/** A clock for `zone` ('' : this device's; a zone this runtime does not know: none, since its time
 *  cannot be read here and this device's clock would be a wrong answer). */
function clockFor(zone: string | undefined): WallClock | null {
  if (!zone) {
    return LOCAL_CLOCK
  }

  const reader = safeZoneReader(zone)

  return reader ? wallClock(reader) : null
}

const firstInstant = (wall: WallClock, y: number, m: number, d: number, h: number, mi: number) =>
  wall.instants(y, m, d, h, mi)[0]

/** The scheduler's next run at wall time `y-m-d h:mi`: none unless the wall reads it strictly after
 *  it reads now (a time already passed in the first half of a repeated hour does not run again in the
 *  second), else its earliest reading still ahead of now (the second half's, once the first has gone). */
function nextAt(wall: WallClock, nowMs: number, y: number, m: number, d: number, h: number, mi: number) {
  return Date.UTC(y, m - 1, d, h, mi) > wall.reading(nowMs)
    ? wall.instants(y, m, d, h, mi).find(instant => instant > nowMs)
    : undefined
}

/** The first day from today (at `hour:minute` on `wall`) that `matches` and is still ahead of `nowMs`. */
function nextDay(
  nowMs: number,
  clock: [number, number],
  matches: (day: CalendarDay) => boolean,
  wall: WallClock
): Date | null {
  const [y, m, d] = wall.today(nowMs)

  for (let offset = 0; offset < SEARCH_DAYS; offset += 1) {
    const day = new Date(Date.UTC(y, m - 1, d + offset))

    if (!matches({ monthday: day.getUTCDate(), weekday: day.getUTCDay() })) {
      continue
    }

    const at = nextAt(wall, nowMs, day.getUTCFullYear(), day.getUTCMonth() + 1, day.getUTCDate(), clock[0], clock[1])

    if (at !== undefined) {
      return new Date(at)
    }
  }

  return null
}

function startOfDay(ms: number): number {
  const day = new Date(ms)
  day.setHours(0, 0, 0, 0)

  return day.getTime()
}

/** Today or tomorrow is said so; anything later is a date. */
function relativeOrDate(at: Date | null, nowMs: number): FirstRun | null {
  if (!at) {
    return null
  }

  const days = Math.round((startOfDay(at.getTime()) - startOfDay(nowMs)) / DAY_MS)

  return { at, style: days <= 1 ? 'relative' : 'date' }
}

const dated = (at: Date | null): FirstRun | null => (at ? { at, style: 'date' } : null)

type Rule = (pick: FirstRunPick, clock: [number, number], nowMs: number, wall: WallClock) => FirstRun | null

const RULES: Record<Exclude<FirstRunFrequency, 'custom' | 'hourly' | 'once'>, Rule> = {
  daily: (_pick, clock, nowMs, wall) =>
    relativeOrDate(
      nextDay(nowMs, clock, () => true, wall),
      nowMs
    ),
  weekdays: (_pick, clock, nowMs, wall) =>
    relativeOrDate(
      nextDay(nowMs, clock, day => day.weekday % 6 !== 0, wall),
      nowMs
    ),
  weekly: (pick, clock, nowMs, wall) =>
    dated(nextDay(nowMs, clock, day => day.weekday === Number(pick.weekday) % 7, wall)),
  monthly: (pick, clock, nowMs, wall) =>
    dated(nextDay(nowMs, clock, day => day.monthday === Number(pick.monthday), wall))
}

function nextHour(nowMs: number, wall: WallClock): FirstRun {
  // A zone a half hour off this device's runs its hourly routine at this device's half hours.
  const [y, m, d] = wall.today(nowMs)

  for (let hour = 0; hour < 48; hour += 1) {
    const at = nextAt(wall, nowMs, y, m, d, hour, 0)

    if (at !== undefined) {
      return { at: new Date(at), style: 'relative' }
    }
  }

  return { at: new Date(nowMs + 3_600_000), style: 'relative' }
}

function safeZoneReader(zone: string): null | WallReader {
  try {
    return zoneReader(zone)
  } catch {
    return null
  }
}

function once(pick: FirstRunPick, clock: [number, number], wall: WallClock): FirstRun | null {
  const match = ISO_DATE.exec(pick.date)

  return match
    ? {
        at: new Date(firstInstant(wall, Number(match[1]), Number(match[2]), Number(match[3]), clock[0], clock[1])),
        style: 'once'
      }
    : null
}

/** The routine's first run, or null before a frequency is picked, for Custom words, and for a pick
 *  that would not save (a cleared time or date). `zone`: the IANA zone the routine is pinned to, whose
 *  clock its time is read on ('' or absent: this device's). */
export function nextFirstRun(pick: FirstRunPick | null, nowMs: number, zone?: string): FirstRun | null {
  if (!pick || pick.frequency === 'custom') {
    return null
  }

  const wall = clockFor(zone)

  if (!wall) {
    return null
  }

  if (pick.frequency === 'hourly') {
    return nextHour(nowMs, wall)
  }

  const clock = clockOf(pick.time)

  if (!clock) {
    return null
  }

  return pick.frequency === 'once' ? once(pick, clock, wall) : RULES[pick.frequency](pick, clock, nowMs, wall)
}

/** The zone to read an inherited routine's time on, from its agent's clock: the named zone, else a
 *  whole-hour offset as its Etc zone, else '' (this device's clock: nothing better is known). */
export function agentClockZone(clock: null | undefined | { timezone: string; utc_offset_minutes: number }): string {
  if (!clock) {
    return ''
  }

  // A real name carries the agent's clock changes too; an offset alone is only right until the next one.
  if (clock.timezone && isKnownZone(clock.timezone) && !fixedOffsetMinutes(clock.timezone)) {
    return clock.timezone
  }

  const minutes = clock.utc_offset_minutes

  return Number.isInteger(minutes) && Math.abs(minutes) <= MAX_OFFSET_MINUTES ? fixedOffsetZone(minutes) : ''
}

/** "9:00 AM" as `zone`'s clock reads `at` (the routine's own time, where it is pinned). */
export function zoneClockText(at: Date, zone: string, locale: string): string {
  const offset = fixedOffsetMinutes(zone)

  if (offset !== null) {
    // Shift the instant onto the offset's wall clock and read that on UTC.
    return new Date(at.getTime() + offset * MINUTE_MS).toLocaleTimeString(locale, {
      hour: 'numeric',
      minute: '2-digit',
      timeZone: 'UTC'
    })
  }

  return at.toLocaleTimeString(locale, {
    hour: 'numeric',
    minute: '2-digit',
    ...(isKnownZone(zone) ? { timeZone: zone } : {})
  })
}

/** "today, 9:00 AM" · "tomorrow, 9:00 AM" · "Mon, Nov 23, 9:00 AM" (with the year once it is not
 *  this year), in the locale's words and clock. */
export function firstRunText(run: FirstRun, locale: string, nowMs: number): string {
  const time = run.at.toLocaleTimeString(locale, { hour: 'numeric', minute: '2-digit' })

  if (run.style === 'relative') {
    const days = Math.round((startOfDay(run.at.getTime()) - startOfDay(nowMs)) / DAY_MS)

    return `${new Intl.RelativeTimeFormat(locale, { numeric: 'auto' }).format(days, 'day')}, ${time}`
  }

  const day = run.at.toLocaleDateString(locale, {
    day: 'numeric',
    month: 'short',
    weekday: 'short',
    ...(new Date(nowMs).getFullYear() === run.at.getFullYear() ? {} : { year: 'numeric' })
  })

  return `${day}, ${time}`
}
