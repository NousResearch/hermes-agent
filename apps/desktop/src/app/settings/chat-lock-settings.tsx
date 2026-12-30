import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { enChatLock } from '@/i18n/en_chat_lock'
import { triggerHaptic } from '@/lib/haptics'
import { hostHas } from '@/lib/host-capabilities'
import { Lock } from '@/lib/icons'
import {
  $chatLock,
  ensureChatLockSync,
  lockAllChats,
  openChangePasscodeDialog,
  openChatLockSetupDialog,
  openRecoveryPassphraseDialog,
  openResetChatLockDialog,
  revealChatLockFile,
  updateChatLockSettings
} from '@/store/chat-lock'
import { notify, notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'

import { ListRow, SectionHeading, ToggleRow } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const IDLE_PRESET_MINUTES = [0, 5, 15, 30, 60] as const

export function ChatLockSettingsSection() {
  const { t } = useI18n()
  const c = t.chatLock ?? enChatLock
  const redesign = usePortalShell()
  const lockState = useStore($chatLock)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    ensureChatLockSync()
  }, [])

  if (!hostHas('chatLock')) {
    return null
  }

  const { hasPasscode, hasRecoveryPassphrase, settings, stateError, unlockedSessionIds } = lockState
  const idleOptions = [...new Set([...IDLE_PRESET_MINUTES, settings.idleMinutes])].sort((a, b) => a - b)

  const patchSettings = async (patch: Parameters<typeof updateChatLockSettings>[0]) => {
    setSaving(true)

    try {
      await updateChatLockSettings(patch)
      triggerHaptic('selection')
    } catch (error) {
      notifyError(error, c.actionFailed)
    } finally {
      setSaving(false)
    }
  }

  const handleLockAll = async () => {
    setSaving(true)

    try {
      await lockAllChats()
      triggerHaptic('selection')
      notify({ durationMs: 2_000, kind: 'success', message: c.allLocked })
    } catch (error) {
      notifyError(error, c.actionFailed)
    } finally {
      setSaving(false)
    }
  }

  const rows = (
    <>
      <ListRow
        action={
          stateError === 'unreadable' ? (
            lockState.lockFilePath ? (
              <Button
                onClick={() => void revealChatLockFile()}
                size="sm"
                type="button"
                variant="secondary"
              >
                {c.openLockFileFolder}
              </Button>
            ) : null
          ) : hasPasscode ? (
            <div className="flex flex-wrap items-center justify-end gap-2">
              <Button onClick={openChangePasscodeDialog} size="sm" type="button" variant="secondary">
                {c.changePasscodeButton}
              </Button>
              {hasRecoveryPassphrase ? (
                <>
                  <Button
                    onClick={() => openRecoveryPassphraseDialog('regenerate')}
                    size="sm"
                    type="button"
                    variant="secondary"
                  >
                    {c.regenerateRecoveryPassphraseButton}
                  </Button>
                  <Button onClick={openResetChatLockDialog} size="sm" type="button" variant="text">
                    {c.resetWithRecovery}
                  </Button>
                </>
              ) : (
                <Button onClick={() => openRecoveryPassphraseDialog('set')} size="sm" type="button" variant="secondary">
                  {c.setRecoveryPassphraseButton}
                </Button>
              )}
            </div>
          ) : (
            <Button
              disabled={stateError === 'unreadable'}
              onClick={() => openChatLockSetupDialog()}
              size="sm"
              type="button"
              variant="secondary"
            >
              {c.setPasscodeButton}
            </Button>
          )
        }
        description={
          stateError === 'unreadable'
            ? lockState.lockFilePath
              ? `${c.stateUnreadableDesc} ${c.lockFilePath(lockState.lockFilePath)}`
              : c.stateUnreadableDesc
            : hasPasscode
              ? hasRecoveryPassphrase
                ? c.passcodeSetStatus
                : c.noRecoveryPassphraseSet
              : c.passcodeNotSetStatus
        }
        title={c.passcodeRowTitle}
      />
      <ListRow
        action={
          <Button
            disabled={saving || !hasPasscode || unlockedSessionIds.length === 0}
            onClick={() => void handleLockAll()}
            size="sm"
            type="button"
            variant="secondary"
          >
            {c.lockAllNow}
          </Button>
        }
        description={c.lockAllDesc}
        title={c.lockAllNow}
      />
      <ToggleRow
        checked={settings.lockOnOsLock}
        description={c.lockOnOsLockDesc}
        disabled={saving}
        label={c.lockOnOsLockTitle}
        onChange={checked => void patchSettings({ lockOnOsLock: checked })}
      />
      <ListRow
        action={
          <Select
            disabled={saving}
            onValueChange={value => void patchSettings({ idleMinutes: Number(value) })}
            value={String(settings.idleMinutes)}
          >
            <SelectTrigger aria-label={c.idleLockTitle} className="min-w-36">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {idleOptions.map(minutes => (
                <SelectItem key={minutes} value={String(minutes)}>
                  {minutes === 0 ? c.idleOff : c.idleMinutes(minutes)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
        description={c.idleLockDesc}
        title={c.idleLockTitle}
      />
      <ToggleRow
        checked={settings.lockOnAllWindowsBlur}
        description={c.lockOnBlurDesc}
        disabled={saving}
        label={c.lockOnBlurTitle}
        onChange={checked => void patchSettings({ lockOnAllWindowsBlur: checked })}
      />
      <ToggleRow
        checked={settings.lockOnClose}
        description={c.lockOnCloseDesc}
        disabled={saving}
        label={c.lockOnCloseTitle}
        onChange={checked => void patchSettings({ lockOnClose: checked })}
      />
    </>
  )

  return (
    <div id={settingElementId(SETTING_IDS.sessions.chatLock)}>
      {redesign ? (
        <SettingsGroup description={c.settingsNote} title={c.settingsTitle}>
          <SettingsCard>{rows}</SettingsCard>
        </SettingsGroup>
      ) : (
        <div className="mb-6">
          <SectionHeading icon={Lock} page title={c.settingsTitle} />
          <p className="mb-2 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {c.settingsNote}
          </p>
          <SettingsCard classicClassName="">{rows}</SettingsCard>
        </div>
      )}
    </div>
  )
}
