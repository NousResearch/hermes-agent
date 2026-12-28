import { useCallback, useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { notifyError } from '@/store/notifications'

import { ToggleRow } from './primitives'

export function LaunchAtLoginSetting() {
  const { t } = useI18n()
  const c = t.settings.config
  const bridge = window.hermesDesktop?.launchAtLogin
  const [enabled, setEnabled] = useState<boolean | null>(null)
  const [saving, setSaving] = useState(false)
  const latest = useRef(0)

  // Only the newest request may paint: Windows answers in order, so it is the freshest.
  const sync = useCallback(async (request: Promise<boolean>, failure: string) => {
    const id = ++latest.current

    try {
      const next = await request

      if (latest.current === id) {
        setEnabled(next)
      }

      return true
    } catch (error) {
      notifyError(error, failure)

      return false
    }
  }, [])

  useEffect(() => {
    if (!bridge) {
      return
    }

    const load = () => void sync(bridge.get(), c.failedLoad)

    load()
    // Task Manager and Windows Settings can change this while Hermes is open.
    window.addEventListener('focus', load)

    return () => window.removeEventListener('focus', load)
  }, [bridge, c.failedLoad, sync])

  if (!bridge) {
    return null
  }

  const save = async (on: boolean) => {
    setSaving(true)

    if (!(await sync(bridge.set(on), c.autosaveFailed))) {
      await sync(bridge.get(), c.failedLoad)
    }

    setSaving(false)
  }

  return (
    <ToggleRow
      checked={enabled ?? false}
      description={c.launchAtLoginDesc}
      disabled={enabled === null || saving}
      label={c.launchAtLoginTitle}
      onChange={on => void save(on)}
    />
  )
}
