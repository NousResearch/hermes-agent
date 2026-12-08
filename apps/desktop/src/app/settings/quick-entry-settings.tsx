import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { isSubmitEnter } from '@/lib/ime'
import { cn } from '@/lib/utils'
import {
  $quickEntry,
  canUseQuickEntry,
  loadQuickEntrySettings,
  QUICK_ENTRY_DEFAULT_SHORTCUT,
  quickEntryDefaultTarget,
  saveQuickEntrySettings
} from '@/store/quick-entry'

import { CONTROL_TEXT } from './constants'
import { ListRow, ToggleRow } from './primitives'
import { SETTING_IDS, settingElementId } from './settings-manifest'

/**
 * Quick Entry — the global-hotkey mini composer's settings rows.
 *
 * The MAIN process is authoritative (it owns the OS accelerator), so this reads
 * the live registration state on mount and surfaces the failure the feature must
 * never swallow: a chord another app already owns comes back `registered: false`
 * with `error: 'taken'` and says so, right under the field.
 */
export function QuickEntrySettings() {
  const { t } = useI18n()
  const q = t.settings.quickEntry
  const state = useStore($quickEntry)
  // The field is a local draft: the accelerator is only committed on blur/Enter,
  // so a half-typed chord ("Alt+") never tears down the live registration.
  const [draft, setDraft] = useState<null | string>(null)

  useEffect(() => {
    void loadQuickEntrySettings()
  }, [])

  if (!canUseQuickEntry()) {
    return null
  }

  const commit = () => {
    const next = (draft ?? '').trim()
    setDraft(null)

    if (next && next !== state.shortcut) {
      void saveQuickEntrySettings({ shortcut: next })
    }
  }

  const status =
    state.registered === null
      ? null
      : state.error === 'taken'
        ? q.takenBy
        : state.error === 'invalid'
          ? q.invalidShortcut
          : state.enabled && state.registered
            ? q.active
            : null

  return (
    <>
      <ToggleRow
        checked={state.enabled}
        description={q.enabledDesc}
        id={settingElementId(SETTING_IDS.advanced.quickEntry)}
        label={q.enabledTitle}
        onChange={enabled => void saveQuickEntrySettings({ enabled })}
      />
      <ListRow
        action={
          <Input
            aria-label={q.shortcutTitle}
            disabled={!state.enabled}
            onBlur={commit}
            onChange={event => setDraft(event.target.value)}
            onKeyDown={event => {
              if (isSubmitEnter(event)) {
                event.preventDefault()
                commit()
              }
            }}
            placeholder={QUICK_ENTRY_DEFAULT_SHORTCUT}
            value={draft ?? state.shortcut}
          />
        }
        below={
          status && (
            <div
              className={
                state.error
                  ? 'mt-1 text-[length:var(--conversation-caption-font-size)] text-ds-warning/90'
                  : 'mt-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'
              }
            >
              {status}
            </div>
          )
        }
        description={q.shortcutDesc}
        id={settingElementId(SETTING_IDS.advanced.quickEntryShortcut)}
        title={q.shortcutTitle}
      />
      <ListRow
        action={
          <Select
            disabled={!state.enabled}
            onValueChange={value => void saveQuickEntrySettings({ defaultTarget: quickEntryDefaultTarget(value) })}
            value={state.defaultTarget}
          >
            <SelectTrigger aria-label={q.defaultTargetTitle} className={cn('h-8', CONTROL_TEXT)}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="current">{q.defaultTargetCurrent}</SelectItem>
              <SelectItem value="new">{q.defaultTargetNew}</SelectItem>
            </SelectContent>
          </Select>
        }
        description={q.defaultTargetDesc}
        id={settingElementId(SETTING_IDS.advanced.quickEntryDefaultTarget)}
        title={q.defaultTargetTitle}
      />
    </>
  )
}
