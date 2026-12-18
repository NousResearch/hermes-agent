import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { userDeviceBridge } from '@/store/user-device'

import type { LightRipgrepAction, LightRipgrepState } from '../../../electron/user-device/bridge-types'
import { ListRow } from '../settings/primitives'

import { lightRipgrepCopy } from './light-ripgrep-copy'

export function LightRipgrepSetting() {
  const act = userDeviceBridge()?.ripgrep
  const { t, locale } = useI18n()
  const copy = lightRipgrepCopy(locale)
  const [state, setState] = useState<LightRipgrepState | null>()
  const serial = useRef(0)
  const request = useCallback(
    async (action: LightRipgrepAction) => {
      if (!act) {
        return
      }
      const id = ++serial.current
      if (action === 'install' || action === 'remove') {
        setState(current => current && { ...current, status: action === 'install' ? 'installing' : 'removing' })
      }
      const result = await act(action).catch(() => null)
      if (serial.current === id) {
        setState(result)
      }
    },
    [act]
  )

  useEffect(() => {
    if (!act) {
      return
    }
    const refresh = () => void request('state')
    refresh()
    window.addEventListener('focus', refresh)
    return () => {
      window.removeEventListener('focus', refresh)
    }
  }, [act, request])

  useEffect(() => {
    if (state?.status !== 'installing' && state?.status !== 'removing') {
      return
    }
    const timer = window.setTimeout(() => void request('state'), 500)
    return () => window.clearTimeout(timer)
  }, [state, request])

  if (!act) {
    return null
  }
  const hub = t.skills.hub
  const status = state?.status ?? (state === null ? 'error' : 'loading')
  const rows: Record<typeof status, [string, string?, LightRipgrepAction?]> = {
    loading: [t.common.loading],
    error: [t.common.failed, t.common.retry, 'state'],
    unavailable: [copy.unavailable],
    missing: ['', hub.install, 'install'],
    installing: [hub.installing, t.common.cancel, 'cancel'],
    cancelled: [copy.cancelled, t.common.retry, 'install'],
    failed: [copy.failed, t.common.retry, 'install'],
    invalid: [copy.invalid, t.common.remove, 'remove'],
    installed: [hub.installed, t.common.remove, 'remove'],
    removing: [hub.uninstalling],
    removeFailed: [t.common.failed, t.common.retry, 'remove']
  }
  const [message, label, action] = rows[status]
  const error = ['error', 'failed', 'invalid', 'removeFailed'].includes(status)
  return (
    <ListRow
      action={
        action && (
          <Button onClick={() => void request(action)} size="sm" variant="secondary">
            {label}
          </Button>
        )
      }
      below={
        message && (
          <div
            className="mt-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)"
            role={error ? 'alert' : 'status'}
          >
            {message}
          </div>
        )
      }
      description={status === 'unavailable' ? null : copy.description}
      title={`ripgrep${state?.version ? ` ${state.version}` : ''}`}
    />
  )
}
