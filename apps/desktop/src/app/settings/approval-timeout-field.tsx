import { useState } from 'react'

import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import { CONTROL_TEXT } from './constants'

export type TimeoutUnit = 'seconds' | 'minutes'

interface TimeoutDraft {
  raw: string
  base: number | undefined
}

export interface ApprovalTimeoutFieldProps {
  label: string
  onChange: (value: unknown) => void
  placeholder: string
  value: unknown
}

function parseStoredSeconds(value: unknown): number | undefined {
  if (value === undefined || value === null || typeof value === 'boolean') {
    return undefined
  }

  if (typeof value === 'string' && value.trim() === '') {
    return undefined
  }

  const parsed = Number(value)

  return Number.isFinite(parsed) && parsed >= 0 ? Math.round(parsed) : undefined
}

export function initialTimeoutUnit(seconds: number | undefined): TimeoutUnit {
  if (seconds !== undefined && Number.isFinite(seconds) && seconds >= 60 && seconds % 60 === 0) {
    return 'minutes'
  }

  return 'seconds'
}

export function formatTimeoutForUnit(seconds: number | undefined, unit: TimeoutUnit): string {
  if (seconds === undefined || !Number.isFinite(seconds)) {
    return ''
  }

  const nonNegative = Math.max(0, seconds)

  if (unit === 'seconds') {
    return String(Math.round(nonNegative))
  }

  return String(Number((nonNegative / 60).toFixed(2)))
}

export function timeoutToSeconds(amount: number, unit: TimeoutUnit): number {
  if (!Number.isFinite(amount)) {
    return 0
  }

  return Math.max(0, Math.round(unit === 'minutes' ? amount * 60 : amount))
}

/**
 * Seconds-backed approval timeout editor with an explicit seconds/minutes unit selector.
 * Keeps `config.yaml` (`approvals.timeout`) in integer seconds while letting users read and
 * enter durations in either unit without changing the stored value on unit switches.
 */
export function ApprovalTimeoutField({ label, onChange, placeholder, value }: ApprovalTimeoutFieldProps) {
  const { t } = useI18n()
  const c = t.settings.config

  const storedSeconds = parseStoredSeconds(value)
  const [unitOverride, setUnitOverride] = useState<TimeoutUnit | null>(null)
  const [draft, setDraft] = useState<TimeoutDraft | null>(null)
  const [focused, setFocused] = useState(false)

  const unit = unitOverride ?? initialTimeoutUnit(storedSeconds)
  const displayValue =
    draft !== null && (focused || draft.base === storedSeconds) ? draft.raw : formatTimeoutForUnit(storedSeconds, unit)

  const handleUnitChange = (next: string) => {
    const nextUnit: TimeoutUnit = next === 'minutes' ? 'minutes' : 'seconds'
    setUnitOverride(nextUnit)
    setDraft(null)
  }

  return (
    <div className="flex items-center gap-2">
      <Input
        aria-label={label}
        className={cn(CONTROL_TEXT, 'w-20')}
        inputMode={unit === 'minutes' ? 'decimal' : 'numeric'}
        min={0}
        onBlur={() => {
          setFocused(false)
          setDraft(null)
        }}
        onChange={e => {
          const raw = e.target.value
          const trimmed = raw.trim()

          if (trimmed === '') {
            setDraft({ raw, base: storedSeconds })

            return
          }

          const parsed = Number(trimmed)

          if (Number.isFinite(parsed) && parsed >= 0) {
            const nextSeconds = timeoutToSeconds(parsed, unit)
            setUnitOverride(unit)
            setDraft({ raw, base: nextSeconds })
            onChange(nextSeconds)

            return
          }

          setDraft({ raw, base: storedSeconds })
        }}
        onFocus={() => {
          setFocused(true)
        }}
        placeholder={placeholder}
        step={unit === 'minutes' ? 'any' : 1}
        type="number"
        value={displayValue}
      />
      <Select onValueChange={handleUnitChange} value={unit}>
        <SelectTrigger aria-label={c.timeoutUnitLabel} className="w-auto min-w-20 shrink-0" size="xs">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="seconds">{c.timeoutUnitSeconds}</SelectItem>
          <SelectItem value="minutes">{c.timeoutUnitMinutes}</SelectItem>
        </SelectContent>
      </Select>
    </div>
  )
}
