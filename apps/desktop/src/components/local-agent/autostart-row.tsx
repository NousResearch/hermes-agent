import { useCallback, useEffect, useRef, useState } from 'react'

import { ListRow, ToggleRow } from '@/app/settings/primitives'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { type LocalAgentAutostart, localAgentBridge } from '@/store/local-agent'
import { notifyError } from '@/store/notifications'

export function LocalAgentAutostartRow({ label }: { label: string }) {
  const { t } = useI18n()
  const [autostart, setAutostart] = useState<LocalAgentAutostart | null>(null)
  const [saving, setSaving] = useState(false)
  const [failed, setFailed] = useState(false)
  const revision = useRef(0)
  const bump = useCallback(() => ++revision.current, [])

  const load = useCallback(() => {
    const mine = bump()
    setFailed(false)

    localAgentBridge()
      ?.autostart()
      .then(
        next => revision.current === mine && setAutostart(next),
        error => {
          console.warn('[local-agent] Could not read start at login', error)

          if (revision.current === mine) {
            setFailed(true)
          }
        }
      )
  }, [bump])

  useEffect(() => {
    const off = window.hermesDesktop?.gatewayService?.onChanged?.(status => {
      bump()
      setFailed(false)
      setAutostart({ available: status.available && !status.managed, enabled: status.enabled })
    })

    load()

    return () => {
      bump()
      off?.()
    }
  }, [bump, load])

  if (failed) {
    return (
      <ListRow
        action={
          <Button onClick={load} size="sm" variant="secondary">
            {t.common.retry}
          </Button>
        }
        description={t.gatewayAutostart.loadFailed}
        title={label}
      />
    )
  }

  if (!autostart?.available) {
    return null
  }

  const save = async (enabled: boolean) => {
    const mine = ++revision.current
    setSaving(true)
    setAutostart({ ...autostart, enabled })

    try {
      const next = (await localAgentBridge()?.setAutostart(enabled)) ?? autostart

      if (revision.current === mine) {
        setAutostart(next)
      }
    } catch (error) {
      if (revision.current === mine) {
        setAutostart(autostart)
      }

      notifyError(error, t.gatewayAutostart.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  return <ToggleRow checked={autostart.enabled} disabled={saving} label={label} onChange={on => void save(on)} />
}
