import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useTranscriptChat, useTranscriptOwner } from '@/app/chat/use-transcript-owner'
import { useHermesConfigRecord } from '@/app/hooks/use-config-record'
import { PageCard } from '@/app/redesign/page-section'
import {
  chatMayChangeSetting,
  fitsChat,
  namesMainModel,
  settingFromReply,
  settingHref,
  type SettingPlace
} from '@/app/settings/chat-setting-policy'
import { ConfigField } from '@/app/settings/config-field'
import { ENUM_OPTIONS, FIELD_LABELS } from '@/app/settings/constants'
import { fieldCopyForSchemaKey } from '@/app/settings/field-copy'
import { configFieldValue, voiceFieldVisible } from '@/app/settings/helpers'
import { settingsOwnerElsewhere } from '@/app/settings/profile-scope'
import { SettingsCard } from '@/app/settings/settings-card'
import { VoiceDesktopRows } from '@/app/settings/voice-desktop-rows'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { getHermesConfigSchema } from '@/hermes'
import { useI18n } from '@/i18n'
import { prettyName } from '@/lib/text'
import { requestRoute } from '@/store/recovery-requests'
import { setSettingsScope } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'

import { ChatModelButton } from './chat-model-button'
import { settingDirectiveCopy } from './setting-directive-copy'
import type { TranscriptOwner } from './transcript-owner-context'
import { useSettingSave } from './use-setting-save'

/**
 * `::setting{key="…"}`: the Settings page's own row for one key, inside the reply. The directive
 * carries only the key; the label, description, control and value are the app's, read from the machine
 * and profile that own THIS text, and only the user's own click changes anything.
 * `chat-setting-policy.ts` decides which keys may be a control; the rest link to Settings.
 */
export function SettingDirective({ attrs }: { attrs: Readonly<Record<string, string>> }) {
  const { key, place } = settingFromReply((attrs.key ?? '').trim())
  const { locale } = useI18n()
  const owner = useTranscriptOwner()
  const chat = useTranscriptChat()
  // The live row belongs to the redesigned shell; classic gets the link, never the raw directive.
  const portal = usePortalShell()

  if (!place) {
    // Settings has no such row: a config-shaped name stays readable text, anything else draws nothing.
    return /^[a-z][\w.]{0,80}$/i.test(key) ? <p>{key}</p> : null
  }

  // The main model has no row to edit: its page keeps the default, the button changes the chat it is in.
  if (namesMainModel(key) && portal && chat) {
    return (
      <ChatModelButton
        chat={chat}
        defaultLink={
          <SettingLink bare label={settingDirectiveCopy(locale).newChatsDefault} owner={owner} place={place} />
        }
        key={JSON.stringify(chat)}
      />
    )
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
  /** Replaces "Open in Settings" on a bare link. */
  label?: string
}

function SettingLink({ owner, place, bare = false, label: bareLabel }: SettingLinkProps) {
  const { locale, t } = useI18n()
  const portal = usePortalShell()
  const open = settingDirectiveCopy(locale).openInSettings

  const label = place.field
    ? (fieldCopyForSchemaKey(t.settings.fieldLabels, place.field) ??
      fieldCopyForSchemaKey(FIELD_LABELS, place.field) ??
      prettyName(place.field.split('.').pop() ?? place.field))
    : place.section === 'providers'
      ? t.settings.nav.providerApiKeys
      : (t.settings.sections[place.section] ?? place.section)

  // Classic edits one agent of the active machine at a time: pick the chat's own there. It has no page
  // for another machine's agent, and a link would open the wrong one.
  if (!portal && owner && settingsOwnerElsewhere(owner)) {
    return <p>{label}</p>
  }

  const openPage = () => {
    if (!portal && owner) {
      setSettingsScope(owner.profile)
    }

    requestRoute(settingHref(place, portal ? owner : null))
  }

  const link = (
    <Button data-slot="setting-link" onClick={openPage} size="inline" variant="link">
      {bare ? (bareLabel ?? open) : `${open}: ${label}`}
    </Button>
  )

  return bare ? link : <p>{link}</p>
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

  const { change, value } = useSettingSave({ fields: schema?.fields, owner, refetch, settingKey })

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

  if (!field || !fitsChat(settingKey, field, configFieldValue(config, settingKey))) {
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
            enumOptions={ENUM_OPTIONS[settingKey]}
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
