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
  /** The instant `y-m-d h:mi` reads on this clock. */
  instant: (y: number, m: number, d: number, h: number, mi: number) => number
}

const LOCAL_CLOCK: WallClock = {
  instant: (y, m, d, h, mi) => new Date(y, m - 1, d, h, mi).getTime(),
  today: nowMs => {
    const day = new Date(nowMs)

    return [day.getFullYear(), day.getMonth() + 1, day.getDate()]
  }
}

function zoneReader(zone: string): (ms: number) => [number, number, number, number, number] {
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

function zoneClock(zone: string): WallClock {
  const read = zoneReader(zone)

  return {
    // Guess the instant as if the zone were UTC, then correct by the zone's offset there (twice, so a
    // guess that lands across a DST change settles on the offset of the answer itself).
    instant: (y, m, d, h, mi) => {
      const wall = Date.UTC(y, m - 1, d, h, mi)
      let at = wall

      for (let pass = 0; pass < 2; pass += 1) {
        const [ry, rm, rd, rh, rmi] = read(at)
        at = wall - (Date.UTC(ry, rm - 1, rd, rh, rmi) - at)
      }

      return at
    },
    today: nowMs => {
      const [y, m, d] = read(nowMs)

      return [y, m, d]
    }
  }
}

/** A clock for `zone` ('' or an unknown name: this device's). */
function clockFor(zone: string | undefined): WallClock {
  if (!zone) {
    return LOCAL_CLOCK
  }

  try {
    return zoneClock(zone)
  } catch {
    return LOCAL_CLOCK
  }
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
    const at = wall.instant(day.getUTCFullYear(), day.getUTCMonth() + 1, day.getUTCDate(), clock[0], clock[1])

    if (at > nowMs && matches({ monthday: day.getUTCDate(), weekday: day.getUTCDay() })) {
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
  daily: (_pick, clock, nowMs, wall) => relativeOrDate(nextDay(nowMs, clock, () => true, wall), nowMs),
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

function nextHour(nowMs: number, zone: string | undefined): FirstRun {
  // A zone a half hour off this device's runs its hourly routine at this device's half hours.
  const reader = zone ? safeZoneReader(zone) : null

  if (reader) {
    const [y, m, d, h] = reader(nowMs)

    return { at: new Date(clockFor(zone).instant(y, m, d, h + 1, 0)), style: 'relative' }
  }

  const at = new Date(nowMs)
  at.setHours(at.getHours() + 1, 0, 0, 0)

  return { at, style: 'relative' }
}

function safeZoneReader(zone: string): ReturnType<typeof zoneReader> | null {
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
        at: new Date(wall.instant(Number(match[1]), Number(match[2]), Number(match[3]), clock[0], clock[1])),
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

  if (pick.frequency === 'hourly') {
    return nextHour(nowMs, zone)
  }

  const clock = clockOf(pick.time)

  if (!clock) {
    return null
  }

  const wall = clockFor(zone)

  return pick.frequency === 'once' ? once(pick, clock, wall) : RULES[pick.frequency](pick, clock, nowMs, wall)
}

/** "9:00 AM" as `zone`'s clock reads `at` (the routine's own time, where it is pinned). */
export function zoneClockText(at: Date, zone: string, locale: string): string {
  return at.toLocaleTimeString(locale, { hour: 'numeric', minute: '2-digit', timeZone: zone })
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
