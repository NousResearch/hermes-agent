import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect, useState } from 'react'

import { hermesConfigCacheWriter, hermesConfigKey, type useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { useAutosaveTimer } from '@/app/hooks/use-save-on-leave'
import { sameConfigValue } from '@/app/settings/config-draft'
import { configFieldValue, setConfigField } from '@/app/settings/helpers'
import { saveHermesConfig } from '@/hermes'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { announceConfigSaved } from '@/store/config-saved'
import { recordSettingsSaved } from '@/store/desktop-metrics'
import { refreshMemoryStatus } from '@/store/memory-status'
import { notifyError } from '@/store/notifications'
import type { ConfigFieldSchema } from '@/types/hermes'

import { settingDirectiveCopy } from './setting-directive-copy'
import type { TranscriptOwner } from './transcript-owner-context'

interface Pick {
  value: unknown
}

/** What the user last chose per owner and key, until that machine confirms it. Shared, so every row of
 *  one setting shows the same choice and a save can tell that a newer one replaced it. */
const $picks = atom<Readonly<Record<string, Pick | undefined>>>({})

/** One save at a time per owner, across all its rows. */
const queues = new Map<string, Promise<void>>()

const setPick = (id: string, pick: Pick | undefined) => $picks.set({ ...$picks.get(), [id]: pick })

interface SettingSaveInput {
  owner: TranscriptOwner
  settingKey: string
  fields: Record<string, ConfigFieldSchema> | undefined
  refetch: ReturnType<typeof useHermesConfigRecord>['refetch']
}

/** Saves one key of *owner* through Settings' own config write, sending and caching only that key, then
 *  re-reads it: the row always ends on what that machine really has. */
export function useSettingSave({ owner, settingKey, fields, refetch }: SettingSaveInput) {
  const { locale, t } = useI18n()
  const failed = t.settings.config.autosaveFailed
  const arm = useAutosaveTimer()
  const ownerId = JSON.stringify([owner.connectionId, owner.profile])
  const id = `${ownerId}:${settingKey}`
  const shown = useStore($picks)[id]
  const [edit, setEdit] = useState<null | Pick>(null)

  const save = async (pick: Pick) => {
    const replaced = () => $picks.get()[id] !== pick

    if (replaced()) {
      return
    }

    try {
      const patch = setConfigField({}, settingKey, pick.value)
      const result = await saveHermesConfig(patch, owner)

      if (!result.ok) {
        throw new Error(failed)
      }

      // A read that started before this save must not land on top of it.
      await queryClient.cancelQueries({ queryKey: hermesConfigKey(owner) })
      hermesConfigCacheWriter(owner)(current => current && setConfigField(current, settingKey, pick.value))
      recordSettingsSaved(patch, fields ?? {}, owner.profile)

      if ('memory' in patch) {
        refreshMemoryStatus()
      }

      announceConfigSaved()
      const read = await refetch()

      // A machine that skips a pinned key still answers ok, and an older one never named it as locked.
      if (!replaced() && read.isSuccess && !sameConfigValue(configFieldValue(read.data, settingKey), pick.value)) {
        notifyError(new Error(settingDirectiveCopy(locale).notKept), failed)
      }
    } catch (error) {
      if (!replaced()) {
        notifyError(error, failed)
      }

      await refetch()
    }

    if (!replaced()) {
      setPick(id, undefined)
    }
  }

  useEffect(() => {
    if (!edit) {
      return undefined
    }

    // A number is typed digit by digit; a switch or a pick is already the whole answer.
    return arm(
      () =>
        queues.set(
          ownerId,
          (queues.get(ownerId) ?? Promise.resolve()).then(() => save(edit))
        ),
      typeof edit.value === 'number' ? 550 : 0
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one save per edit
  }, [edit])

  const change = (value: unknown) => {
    const pick = { value }

    setPick(id, pick)
    setEdit(pick)
  }

  return { change, value: shown?.value }
}
