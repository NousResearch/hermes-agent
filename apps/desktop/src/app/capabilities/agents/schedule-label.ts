import { useI18n } from '@/i18n'

import { describeSchedule, formatClock, type ScheduleWords } from '../../routines/routine-schedule'
import { useRoutinesCopy } from '../../routines/routines-copy'

export function useScheduleWords(): ScheduleWords {
  const { t, locale } = useI18n()
  return { copy: useRoutinesCopy(), locale, dayName: day => t.cron.days[day] ?? day }
}

export function scheduleLabel(expr: string, words: ScheduleWords) {
  // The routine picker handles single days and weekdays, but not lists like Mon/Wed/Fri.
  const days = /^(\d+)\s+(\d+)\s+\*\s+\*\s+([0-7](?:,[0-7])+)$/u.exec(expr.trim())
  if (days) {
    const names = days[3].split(',').map(day => words.dayName(day === '7' ? '0' : day))
    return words.copy.schedule.weekly(
      new Intl.ListFormat(words.locale).format(names),
      formatClock(`${days[2]}:${days[1]}`, words.locale)
    )
  }
  const hours = /^(\d+)\s+(\d+(?:,\d+)+)\s+\*\s+\*\s+1-5$/u.exec(expr.trim())
  if (hours) {
    const times = hours[2].split(',').map(hour => formatClock(`${hour}:${hours[1]}`, words.locale))
    return words.copy.schedule.weekdays(new Intl.ListFormat(words.locale).format(times))
  }
  const range = /^\*\/(\d+)\s+(\d+)-(\d+)\s+\*\s+\*\s+1-5$/u.exec(expr.trim())
  if (range) {
    const step = Number(range[1])
    // Cron includes the last hour, and restarts the step each hour.
    if (step > 0 && 60 % step === 0) {
      const first = formatClock(`${range[2]}:00`, words.locale)
      const last = formatClock(`${range[3]}:${60 - step}`, words.locale)
      return `${words.copy.frequencies.weekdays} · ${words.copy.schedule.everyMinutes(step)} · ${first}–${last}`
    }
  }
  return describeSchedule({ kind: 'cron', expr }, words)
}
