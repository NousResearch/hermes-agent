import { useEffect, useState } from 'react'

import { ToggleRow } from '@/app/settings/primitives'
import { useI18n } from '@/i18n'
import { type LocalAgentAutostart, localAgentBridge } from '@/store/local-agent'
import { notifyError } from '@/store/notifications'

export function LocalAgentAutostartRow({ label }: { label: string }) {
  const { t } = useI18n()
  const [autostart, setAutostart] = useState<LocalAgentAutostart | null>(null)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    let shown = true

    localAgentBridge()
      ?.autostart()
      .then(
        next => shown && setAutostart(next),
        error => console.warn('[local-agent] Could not read start at login', error)
      )

    return () => {
      shown = false
    }
  }, [])

  if (!autostart?.available) {
    return null
  }

  const save = async (enabled: boolean) => {
    setSaving(true)
    setAutostart({ ...autostart, enabled })

    try {
      setAutostart((await localAgentBridge()?.setAutostart(enabled)) ?? autostart)
    } catch (error) {
      setAutostart(autostart)
      notifyError(error, t.gatewayAutostart.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  return <ToggleRow checked={autostart.enabled} disabled={saving} label={label} onChange={on => void save(on)} />
}
