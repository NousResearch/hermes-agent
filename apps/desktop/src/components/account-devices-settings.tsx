import type { ReactElement } from 'react'
import { useCallback, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { useI18n } from '@/i18n'
import { Monitor, Smartphone } from '@/lib/icons'
import { cn } from '@/lib/utils'
import {
  $accountSync,
  applyAccountSyncSnapshot,
  installAccountSyncListener,
  reconcileAccountSync,
  refreshAccountSync,
  useAccountSync,
  type AccountSyncDevice
} from '@/store/account-sync'

function DeviceIcon({ platform }: { platform: string }): ReactElement {
  if (platform === 'android' || platform === 'ios') return <Smartphone className="size-4" />
  return <Monitor className="size-4" />
}

function relativeLastActive(ms: number): string {
  if (!ms) return 'Never'
  const seconds = Math.max(0, Math.floor((Date.now() - ms) / 1000))
  if (seconds < 60) return 'Just now'
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes}m ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ago`
  const days = Math.floor(hours / 24)
  return days === 1 ? '1 day ago' : `${days} days ago`
}

function platformLabel(platform: string): string {
  if (platform === 'windows') return 'Windows'
  if (platform === 'macos') return 'macOS'
  if (platform === 'linux') return 'Linux'
  if (platform === 'android') return 'Android'
  if (platform === 'ios') return 'iOS'
  return platform
}

/**
 * Settings → Account & Devices.
 *
 * Device-scoped by Google account (`user_id`): shows every device registered to
 * the signed-in person, its platform icon, last-active time and a current
 * device badge. Never shows "Pairing" or "Connected to Host" banners.
 */
export function AccountDevicesPanel({ className }: { className?: string }): ReactElement | null {
  const { t } = useI18n()
  const snapshot = useAccountSync()
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    installAccountSyncListener()
    void refreshAccountSync()
    const timer = window.setInterval(() => {
      void refreshAccountSync()
    }, 30_000)
    return () => window.clearInterval(timer)
  }, [])

  const signOut = useCallback(async () => {
    setBusy(true)
    try {
      const status = await window.hermesDesktop?.googleAccount?.signOut()
      if (status) {
        // Account changed; the sync service marks this device offline/revoked.
        void refreshAccountSync()
      }
    } catch {
      // Main remains authoritative.
    } finally {
      setBusy(false)
    }
  }, [])

  const syncNow = useCallback(async () => {
    setBusy(true)
    try {
      const next = await reconcileAccountSync()
      applyAccountSyncSnapshot(next)
    } finally {
      setBusy(false)
    }
  }, [])

  const devices = snapshot.devices.filter(device => !device.revoked)

  if (!snapshot.signedIn && devices.length === 0) {
    return (
      <div className={cn('rounded-xl border border-(--ui-border) p-4 text-sm text-(--ui-text-tertiary)', className)}>
        {t.boot.googleSignInTitle}
      </div>
    )
  }

  return (
    <div className={cn('rounded-xl border border-(--ui-border) bg-(--ui-bg-secondary) p-4', className)}>
      <div className="mb-3 flex items-center justify-between gap-3">
        <div>
          <p className="text-sm font-medium text-foreground">Account & Devices</p>
          <p className="text-xs text-(--ui-text-tertiary)">
            {devices.length === 1 ? '1 device registered' : `${devices.length} devices registered`} · Sync:{' '}
            {snapshot.backend}
            {snapshot.lastSyncedAt ? ` · Last sync ${relativeLastActive(snapshot.lastSyncedAt)}` : ''}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button disabled={busy} onClick={() => void syncNow()} size="sm" variant="outline">
            Sync now
          </Button>
          <Button disabled={busy} onClick={() => void signOut()} size="sm" variant="outline">
            {t.boot.googleSignOut}
          </Button>
        </div>
      </div>

      <ul className="divide-y divide-(--ui-border)">
        {devices.map(device => {
          const current = device.current || device.device_id === snapshot.deviceId
          return (
            <li className="flex items-center gap-3 py-2.5" key={device.device_id}>
              <span className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-(--ui-bg-tertiary)">
                <DeviceIcon platform={device.platform} />
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="truncate text-sm font-medium">{device.device_name}</span>
                  {current && <Badge>This device</Badge>}
                  {device.status === 'online' ? (
                    <Badge variant="success">Online</Badge>
                  ) : (
                    <Badge variant="muted">Offline</Badge>
                  )}
                </div>
                <p className="truncate text-xs text-(--ui-text-tertiary)">
                  {platformLabel(device.platform)} · {device.app_version} · Active {relativeLastActive(device.last_seen_at)}
                </p>
              </div>
              {current && (
                <Button disabled={busy} onClick={() => void signOut()} size="micro" variant="text">
                  {t.boot.googleSignOut}
                </Button>
              )}
            </li>
          )
        })}
      </ul>
    </div>
  )
}

export function AccountDevicesSubpage(): ReactElement {
  return (
    <div className="mx-auto w-full max-w-2xl py-2">
      <AccountDevicesPanel />
    </div>
  )
}

export type { AccountSyncDevice }
export { $accountSync }
