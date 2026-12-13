import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { getHermesConfigRecord, peekConfigReadOrigin, saveHermesConfig } from '@/hermes'
import { useI18n } from '@/i18n'
import { settlementCopy } from '@/i18n/session-settlement-copy'
import { notifyError } from '@/store/notifications'
import type { HermesConfigRecord } from '@/types/hermes'

import { ListRow } from './primitives'

export function AutoSettleSetting() {
  const { locale, t } = useI18n()
  const copy = settlementCopy(locale)
  const scope = useStore($apiRequestScope)
  const [config, setConfig] = useState<HermesConfigRecord | null>(null)
  const [days, setDays] = useState(0)
  useEffect(() => {
    let alive = true
    setConfig(null)
    getHermesConfigRecord(scope)
      .then(record => {
        if (!alive) {
          return
        }
        setConfig(record)
        setDays(Number((record.sessions as Record<string, unknown> | undefined)?.auto_settle_days) || 0)
      })
      .catch(() => {})
    return () => {
      alive = false
    }
  }, [scope])
  if (!config) {
    return null
  }
  const options = [...new Set([0, 1, 3, 7, 14, 30, days])].sort((a, b) => a - b)
  return (
    <ListRow
      action={
        <Select
          onValueChange={value => {
            const next = Number(value)
            const before = days
            setDays(next)
            void saveHermesConfig({ sessions: { auto_settle_days: next } }, peekConfigReadOrigin(config)).catch(
              error => {
                setDays(before)
                notifyError(error, copy.failed)
              }
            )
          }}
          value={String(days)}
        >
          <SelectTrigger aria-label={copy.inactivity} size="sm">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {options.map(value => (
              <SelectItem key={value} value={String(value)}>
                {value === 0 ? copy.never : `${value} ${t.settings.sessions.autoArchiveDaysUnit}`}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      }
      description={copy.inactivityHint}
      title={copy.inactivity}
    />
  )
}
