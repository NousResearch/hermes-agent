import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { GatewayAutostartInfo, useGatewayAutostartTooltip } from '@/components/onboarding/gateway-autostart-offer'
import { Button } from '@/components/ui/button'
import type { GatewayServiceStatus } from '@/global'
import { useI18n } from '@/i18n'
import type { GatewayAutostartCopy } from '@/i18n/types_gateway_autostart'
import { isLocalGatewayTarget } from '@/lib/gateway-autostart'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'

import { ToggleRow } from './primitives'

/** Why the toggle is read-only here, or null when the user can change it. */
export function gatewayAutostartUnavailable(status: GatewayServiceStatus, copy: GatewayAutostartCopy): null | string {
  if (status.managed || status.reason === 'managed') {
    return copy.unavailable.managed
  }

  if (status.reason === 'alias_unavailable') {
    return copy.unavailable.aliasUnavailable
  }

  if (status.available) {
    return null
  }

  return status.reason === 'container' ? copy.unavailable.container : copy.unavailable.unsupported
}

/** Whether this window may show the toggle: a native bridge and the local gateway as its target. */
export function useGatewayAutostartShown(): boolean {
  const local = isLocalGatewayTarget(useStore($connection))

  return Boolean(window.hermesDesktop?.gatewayService) && local
}

/** Concise supervisor label for the quiet Settings status line; nothing while off (the switch says so). */
function gatewayAutostartStatusText(
  status: GatewayServiceStatus,
  saving: boolean,
  copy: GatewayAutostartCopy
): string | undefined {
  if (saving) {
    return copy.status.updating
  }

  if (!status.enabled) {
    return undefined
  }

  switch (status.backend) {
    case 'launchd':
      return copy.status.activeLaunchd
    case 'systemd':
      return copy.status.activeSystemd
    case 'windows':
      return copy.status.activeWindows
    default:
      return copy.status.activeGeneric
  }
}

/** This computer's gateway login service. Rendered only while the window targets the local gateway:
 *  it never claims to change login autostart on a remote, SSH or cloud machine. */
export function GatewayAutostartSetting() {
  const { t } = useI18n()
  const copy = t.gatewayAutostart
  const bridge = window.hermesDesktop?.gatewayService
  const local = useGatewayAutostartShown()
  const [status, setStatus] = useState<GatewayServiceStatus | null>(null)
  const [saving, setSaving] = useState(false)
  const [loadFailed, setLoadFailed] = useState(false)
  const revision = useRef(0)
  const tooltip = useGatewayAutostartTooltip({ inSettings: true })

  const bumpRevision = useCallback(() => ++revision.current, [])

  const load = useCallback(async () => {
    if (!bridge) {
      return
    }

    const version = bumpRevision()
    setLoadFailed(false)

    try {
      const next = await bridge.get()

      if (revision.current === version) {
        setStatus(next)
      }
    } catch (error) {
      if (revision.current === version) {
        setLoadFailed(true)
        notifyError(error, copy.loadFailed)
      }
    }
  }, [bridge, bumpRevision, copy.loadFailed])

  const reconcile = useCallback(
    async (version: number) => {
      if (!bridge) {
        return
      }

      try {
        const next = await bridge.get()

        if (revision.current === version) {
          setStatus(next)
          setLoadFailed(false)
        }
      } catch {
        // Best-effort reconciliation after a failed save: keep the rollback and original error toast.
      }
    },
    [bridge]
  )

  useEffect(() => {
    if (!bridge || !local) {
      return
    }

    const unsubscribe = bridge.onChanged(next => {
      bumpRevision()
      setStatus(next)
      setLoadFailed(false)
    })

    void load()

    return () => {
      bumpRevision()
      unsubscribe()
    }
  }, [bridge, bumpRevision, load, local])

  if (!bridge || !local) {
    return null
  }

  const save = async (enabled: boolean) => {
    if (!status) {
      return
    }

    const previous = status
    const version = bumpRevision()
    setSaving(true)
    setStatus({ ...status, enabled, installed: enabled ? true : status.installed })

    try {
      const next = await bridge.set(enabled)

      if (revision.current === version) {
        setStatus(next)
      }
    } catch (error) {
      if (revision.current === version) {
        setStatus(previous)
        void reconcile(version)
      }

      notifyError(error, copy.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  const unavailable = status ? gatewayAutostartUnavailable(status, copy) : null
  // An installed or enabled service may still be turned off even where a new install is not possible.
  const locked = Boolean(unavailable) && !((status?.enabled || status?.installed) && !status.managed)
  const enabled = status?.enabled ?? false
  // The why lives in the ⓘ; a caption appears only when the switch cannot change here.
  const description = unavailable && !saving ? unavailable : undefined
  const statusHint = status && !unavailable ? gatewayAutostartStatusText(status, saving, copy) : undefined

  return (
    <>
      <ToggleRow
        checked={enabled}
        description={description}
        disabled={!status || saving || locked}
        hint={statusHint}
        info={<GatewayAutostartInfo text={tooltip} />}
        label={copy.title}
        onChange={enabled => void save(enabled)}
      />
      {loadFailed && (
        <Button onClick={() => void load()} size="sm" variant="secondary">
          {t.settings.screenshot.retry}
        </Button>
      )}
    </>
  )
}
