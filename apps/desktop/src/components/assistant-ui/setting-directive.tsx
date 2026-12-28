import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { type TranscriptOwner, useTranscriptOwner } from '@/app/chat/use-transcript-owner'
import { hermesConfigCacheWriter, hermesConfigKey, useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { useAutosaveTimer } from '@/app/hooks/use-save-on-leave'
import { PageCard } from '@/app/redesign/page-section'
import { chatMayChangeSetting, settingHref, type SettingPlace, settingPlace } from '@/app/settings/chat-setting-policy'
import { newConfigDraft, sameConfigValue, saveDraftSnapshot } from '@/app/settings/config-draft'
import { ConfigField } from '@/app/settings/config-field'
import { FIELD_LABELS } from '@/app/settings/constants'
import { fieldCopyForSchemaKey } from '@/app/settings/field-copy'
import {
  configFieldValue,
  enumOptionsFor,
  schemaSelectOptions,
  setConfigField,
  voiceFieldVisible
} from '@/app/settings/helpers'
import { SettingsCard } from '@/app/settings/settings-card'
import { VoiceDesktopRows } from '@/app/settings/voice-desktop-rows'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { getHermesConfigSchema } from '@/hermes'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { prettyName } from '@/lib/text'
import { announceConfigSaved } from '@/store/config-saved'
import { recordSettingsSaved } from '@/store/desktop-metrics'
import { refreshMemoryStatus } from '@/store/memory-status'
import { notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import { usePortalShell } from '@/store/shell-variant'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { settingDirectiveCopy } from './setting-directive-copy'

/**
 * `::setting{key="…"}`: the Settings page's own row for one key, inside the reply. The directive
 * carries only the key; the label, description, control and value are the app's, read from the machine
 * and profile that own THIS chat, and only the user's own click changes anything.
 * `chat-setting-policy.ts` decides which keys may be a control; the rest link to Settings.
 */
export function SettingDirective({ attrs }: { attrs: Readonly<Record<string, string>> }) {
  const key = (attrs.key ?? '').trim()
  const owner = useTranscriptOwner()
  // The live row belongs to the redesigned shell; classic gets the link, never the raw directive.
  const portal = usePortalShell()
  const place = settingPlace(key)

  if (!place) {
    // Settings has no such row: a config-shaped name stays readable text, anything else draws nothing.
    return /^[a-z][\w.]{0,80}$/i.test(key) ? <p>{key}</p> : null
  }

  if (!owner || !portal || !chatMayChangeSetting(key)) {
    return <SettingLink owner={owner} place={place} />
  }

  return <SettingControl key={JSON.stringify([owner, key])} owner={owner} place={place} settingKey={key} />
}

interface SettingLinkProps {
  owner: null | TranscriptOwner
  place: SettingPlace
  /** The row beside it already names the setting. */
  bare?: boolean
}

function SettingLink({ owner, place, bare = false }: SettingLinkProps) {
  const { locale, t } = useI18n()
  // Classic has no per-agent settings page to open.
  const portal = usePortalShell()
  const open = settingDirectiveCopy(locale).openInSettings

  const label = place.field
    ? (fieldCopyForSchemaKey(t.settings.fieldLabels, place.field) ??
      fieldCopyForSchemaKey(FIELD_LABELS, place.field) ??
      prettyName(place.field.split('.').pop() ?? place.field))
    : (t.settings.sections[place.section] ?? place.section)

  return (
    <Button
      data-slot="setting-link"
      onClick={() => requestRoute(settingHref(place, portal ? owner : null))}
      size="inline"
      variant="link"
    >
      {bare ? open : `${open}: ${label}`}
    </Button>
  )
}

/** Free text (instructions, a name) belongs on its page; a switch, a choice or a number fits a reply. */
function pickableOptions(key: string, schema: ConfigFieldSchema, config: HermesConfigRecord) {
  const value = configFieldValue(config, key)
  const options = enumOptionsFor(key, value, config, undefined, schema.options)

  return { options, pickable: Boolean(options ?? schemaSelectOptions(key, schema, value)) }
}

interface SettingControlProps {
  owner: TranscriptOwner
  place: SettingPlace
  settingKey: string
}

function SettingControl({ owner, place, settingKey }: SettingControlProps) {
  const { locale } = useI18n()
  const busy = useStore(useSessionView().$busy)
  const { data: config, isError: configFailed, refetch } = useHermesConfigRecord(owner)

  const { data: schema, isError: schemaFailed } = useQuery({
    // The slot an agent's own settings page reads.
    queryKey: ['hermes-config-schema', owner.connectionId, owner.profile],
    queryFn: () => getHermesConfigSchema(owner),
    staleTime: 5 * 60 * 1000
  })

  const { change, value } = useSettingSave({ config, fields: schema?.fields, owner, refetch, settingKey })

  // The agent changes settings from its own turn (`hermes config set`): re-read when one ends.
  useEffect(() => {
    if (!busy) {
      void refetch()
    }
  }, [busy, refetch])

  if ((configFailed && !config) || (schemaFailed && !schema)) {
    return <SettingLink owner={owner} place={place} />
  }

  if (!config || !schema) {
    return <Skeleton className="my-2 h-16 w-full" />
  }

  const field = schema.fields[settingKey]
  const { options, pickable } = field ? pickableOptions(settingKey, field, config) : {}

  if (!field || !(pickable || field.type === 'boolean' || field.type === 'number')) {
    return <SettingLink owner={owner} place={place} />
  }

  // A voice row of a provider that is not selected is not on the page either.
  if (place.section === 'voice' && !voiceFieldVisible(settingKey, config)) {
    return <SettingLink owner={owner} place={{ section: place.section }} />
  }

  const locked = schema.locked_keys?.includes(settingKey) ?? false

  return (
    // Not the bleeding card of a Settings page: the transcript clips at its column's edge.
    <PageCard bleed={false} className="global-settings-card my-2" data-setting-key={settingKey}>
      {/* Desktop reads replies aloud by its own switch, which no config change reaches; Settings
          shows the two together, and either one alone would look like it did nothing. */}
      {settingKey === 'voice.auto_tts' && <VoiceDesktopRows subpage="speech" />}
      <SettingsCard>
        <fieldset className="min-w-0" disabled={locked}>
          <ConfigField
            descriptionExtra={
              locked ? (
                <span data-slot="setting-locked">{settingDirectiveCopy(locale).locked}</span>
              ) : (
                <SettingLink bare owner={owner} place={place} />
              )
            }
            enumOptions={options}
            onChange={change}
            schema={field}
            schemaKey={settingKey}
            value={value ?? configFieldValue(config, settingKey)}
          />
        </fieldset>
        {/* Outside the disabled group, or the link would be dead with the control. */}
        {locked && (
          <div className="pb-3">
            <SettingLink bare owner={owner} place={place} />
          </div>
        )}
      </SettingsCard>
    </PageCard>
  )
}

interface SettingSaveInput {
  owner: TranscriptOwner
  settingKey: string
  config: HermesConfigRecord | undefined
  fields: Record<string, ConfigFieldSchema> | undefined
  refetch: ReturnType<typeof useHermesConfigRecord>['refetch']
}

/** Saves one key the way the Settings page does (its draft's sparse diff, so nothing else in the file
 *  is resent), then re-reads it: the row always ends on what that machine really has. */
function useSettingSave({ owner, settingKey, config, fields, refetch }: SettingSaveInput) {
  const { locale, t } = useI18n()
  const failed = t.settings.config.autosaveFailed
  const arm = useAutosaveTimer()
  const queue = useRef<Promise<void>>(Promise.resolve())
  const [edit, setEdit] = useState<null | { value: unknown }>(null)

  const save = (picked: { value: unknown }, loaded: HermesConfigRecord) => {
    queue.current = queue.current.then(async () => {
      try {
        // Read when its turn comes: a flip back diffs against the save before it, not the old value.
        const base = queryClient.getQueryData<HermesConfigRecord>(hermesConfigKey(owner)) ?? loaded
        const draft = newConfigDraft(base, owner)
        const patch = await saveDraftSnapshot(draft, 1, setConfigField(base, settingKey, picked.value), failed)

        hermesConfigCacheWriter(owner)(draft.baseline)
        recordSettingsSaved(patch, fields ?? {}, owner.profile)

        if ('memory' in patch) {
          refreshMemoryStatus()
        }

        announceConfigSaved()
        const read = await refetch()
        const kept = read.isSuccess && configFieldValue(read.data, settingKey)

        // A machine that skips a pinned key still answers ok, and an older one never named it as locked.
        if (read.isSuccess && !sameConfigValue(kept, picked.value)) {
          notifyError(new Error(settingDirectiveCopy(locale).notKept), failed)
        }
      } catch (error) {
        notifyError(error, failed)
        await refetch()
      }

      setEdit(current => (current === picked ? null : current))
    })
  }

  useEffect(() => {
    if (edit && config) {
      // A number is typed digit by digit; a switch or a pick is already the whole answer.
      return arm(() => save(edit, config), typeof edit.value === 'number' ? 550 : 0)
    }

    return undefined
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one save per edit, against the config it was made on
  }, [edit])

  return { change: (value: unknown) => setEdit({ value }), value: edit?.value }
}
