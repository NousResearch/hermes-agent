import { useEffect, useRef, useState } from 'react'

import {
  DEFAULT_TERMINAL_FONT_SIZE,
  normalizeTerminalFontSize,
  setTerminalFontSizeFromConfig,
  TERMINAL_FONT_SIZE_SUGGESTIONS
} from '@/app/right-sidebar/terminal/terminal-font'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { saveHermesConfig } from '@/hermes'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { notifyError } from '@/store/notifications'
import type { HermesConfigRecord } from '@/types/hermes'

import { setHermesConfigCache, useHermesConfigRecord } from '../hooks/use-config-record'
import { useOnProfileSwitch } from '../hooks/use-on-profile-switch'
import { useProfileSwitchLatch } from '../hooks/use-profile-switch-latch'

import { getNested, setNested } from './helpers'
import { ListRow } from './primitives'

const AUTOSAVE_DELAY_MS = 550

function fontSizeFromConfig(config: HermesConfigRecord): number {
  return normalizeTerminalFontSize(getNested(config, 'terminal.font_size'))
}

// Offer every preset plus the current value, so a size authored directly in
// config.yaml (e.g. 15) still shows as the active segment instead of snapping.
function segmentOptions(current: number) {
  const presets: number[] = [...TERMINAL_FONT_SIZE_SUGGESTIONS]
  const values = presets.includes(current) ? presets : [...presets, current].sort((a, b) => a - b)

  return values.map(value => ({ id: String(value), label: `${value}` }))
}

export function TerminalFontSizeSetting() {
  const { t } = useI18n()
  const copy = t.settings.appearance
  const { data: loadedConfig, dataUpdatedAt, writeScope } = useHermesConfigRecord()
  // draft === null ⇔ unseeded; see TerminalFontSetting for the full contract.
  const [draft, setDraft] = useState<number | null>(null)
  const { arm: armProfileLatch, pending: profilePending } = useProfileSwitchLatch({ dataUpdatedAt })
  const [saveVersion, setSaveVersion] = useState(0)
  const saveVersionRef = useRef(0)

  const cancelPendingSave = () => {
    saveVersionRef.current = 0
  }

  useEffect(() => {
    if (!loadedConfig || draft !== null || profilePending) {
      return
    }

    const value = fontSizeFromConfig(loadedConfig)
    setDraft(value)
    setTerminalFontSizeFromConfig(value)
  }, [draft, loadedConfig, profilePending])

  useOnProfileSwitch(() => {
    saveVersionRef.current += 1
    setDraft(null)
    armProfileLatch()
    setSaveVersion(0)
    // Do not flash the previous profile's size while the new one loads.
    setTerminalFontSizeFromConfig(DEFAULT_TERMINAL_FONT_SIZE)
  })

  useEffect(() => {
    if (draft === null || saveVersion === 0 || !loadedConfig) {
      return
    }

    const version = saveVersion
    const value = normalizeTerminalFontSize(draft)

    if (value === fontSizeFromConfig(loadedConfig)) {
      return
    }

    const rollback = fontSizeFromConfig(loadedConfig)

    const timeout = window.setTimeout(() => {
      const next = setNested(loadedConfig, 'terminal.font_size', value)

      // Sparse patch: PUT /api/config deep-merges, so send only this key.
      void saveHermesConfig(setNested({}, 'terminal.font_size', value), writeScope)
        .then(result => {
          if (!result.ok) {
            throw new Error(t.settings.config.autosaveFailed)
          }

          if (saveVersionRef.current !== version) {
            return
          }

          setHermesConfigCache(next)
        })
        .catch(error => {
          if (saveVersionRef.current !== version) {
            return
          }

          cancelPendingSave()
          setSaveVersion(0)
          setDraft(rollback)
          setTerminalFontSizeFromConfig(rollback)
          notifyError(error, t.settings.config.autosaveFailed)
        })
    }, AUTOSAVE_DELAY_MS)

    return () => window.clearTimeout(timeout)
  }, [draft, loadedConfig, saveVersion, t.settings.config.autosaveFailed, writeScope])

  const update = (value: number) => {
    saveVersionRef.current += 1
    const next = normalizeTerminalFontSize(value)
    setDraft(next)
    setSaveVersion(saveVersionRef.current)
    setTerminalFontSizeFromConfig(next)
  }

  const value = draft ?? DEFAULT_TERMINAL_FONT_SIZE

  return (
    <ListRow
      action={
        <SegmentedControl
          disabled={draft === null}
          onChange={id => {
            triggerHaptic('selection')
            update(Number(id))
          }}
          options={segmentOptions(value)}
          value={String(value)}
        />
      }
      description={copy.terminalFontSizeDesc}
      title={copy.terminalFontSizeTitle}
      wide
    />
  )
}
