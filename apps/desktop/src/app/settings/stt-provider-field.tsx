import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  getToolsetConfig,
  type ProfileScope,
  profileScopeKey,
  selectToolsetProvider,
  type SelectToolsetProviderResponse
} from '@/hermes'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { asText } from '@/lib/text'
import { notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import type {
  ConfigFieldSchema,
  HermesConfigRecord,
  ToolEnvVar,
  ToolProvider,
  ToolProviderStatus
} from '@/types/hermes'

import { useAgentSettingsEditorCopy } from '../agent-settings/settings-copy'

import { ConfigField } from './config-field'
import { commandProviderNames, enumOptionsFor, getNested } from './helpers'
import { EnvVarField, PostSetupRunner } from './toolset-config-panel'
import { type OAuthPendingState, ToolsetPostSetupAction, useToolsetOAuth } from './toolset-oauth'

const STT_KEY = 'stt.provider'
const LEGACY_OWNED_KEYS = [STT_KEY]
// Plans live in Settings > Billing; a plan without speech-to-text is fixed there, not by signing in.
const PLANS_ROUTE = '/settings?tab=billing'

/** The `stt.provider` value a picker row writes: the managed row stores `nous`. */
export function sttSelectionValue(row: ToolProvider): string {
  return row.managed_nous_feature ? 'nous' : (row.stt_provider ?? '')
}

/** The row an agent's `stt.provider` names; unset is Local transcription, the autodetect default. */
export function selectedSttRow(rows: readonly ToolProvider[], value: string): ToolProvider | undefined {
  const current = value.trim().toLowerCase() || 'local'

  return rows.find(row => sttSelectionValue(row).toLowerCase() === current)
}

/** The row autodetect runs for an unset stt.provider: the backend names it by selection value
 *  (`nous` when OpenAI rides the managed gateway), so no tie-break happens here. */
export function autoSttRow(rows: readonly ToolProvider[], auto: string): ToolProvider | undefined {
  return rows.find(row => sttSelectionValue(row) === auto)
}

/** Every agent's STT readiness query (autodetect, readiness and the off state read stt.*). */
export const STT_TOOLSET_QUERY_PREFIX = ['toolset-config', 'stt'] as const

export const sttToolsetQueryKey = (profile: ProfileScope) => [...STT_TOOLSET_QUERY_PREFIX, profileScopeKey(profile)]

const sttToolsetQuery = (profile: ProfileScope) => ({
  queryKey: sttToolsetQueryKey(profile),
  queryFn: () => getToolsetConfig('stt', profile),
  staleTime: 30_000
})

/** What an unset `stt.provider` runs for this agent, from the read the picker makes. */
export function useSttAutoProvider(
  profile: ProfileScope,
  config: HermesConfigRecord | null | undefined,
  fields: readonly [string, unknown][]
): null | string | undefined {
  const enabled =
    Boolean(config) && fields.some(([key]) => key === 'stt.provider') && !asText(getNested(config!, 'stt.provider'))

  return useQuery({ ...sttToolsetQuery(profile), enabled }).data?.stt_auto_provider
}

interface SttPickerInput {
  rows: readonly ToolProvider[]
  value: string
  /** What autodetect runs for an unset provider (undefined: picked, or an older backend). */
  auto: string | undefined
  commands: readonly string[]
  statusLabel: Record<ToolProviderStatus, string | null>
  /** The tag for a signed-in user whose plan lacks the feature (`auth_detail: not_entitled`). */
  notInPlanLabel: string
  agentCopy: ReturnType<typeof useAgentSettingsEditorCopy>
}

/** The picker's options, labels, readiness hints, shown value and pending setup for one config. */
function sttPicker({ rows, value, auto, commands, statusLabel, notInPlanLabel, agentCopy }: SttPickerInput) {
  const rowStatus = (row: ToolProvider): ToolProviderStatus => row.status ?? 'ready'
  const rowValues = rows.map(sttSelectionValue)
  const extraCommands = commands.filter(name => !rowValues.includes(name))
  const labels: Record<string, string> = Object.fromEntries(rows.map(row => [sttSelectionValue(row), row.name]))

  const hints = Object.fromEntries(
    rows.flatMap(row => {
      const status = row.auth_detail === 'not_entitled' ? notInPlanLabel : statusLabel[rowStatus(row)]

      return status ? [[sttSelectionValue(row), status]] : []
    })
  )

  // Unset is autodetect: the backend names what it runs now.
  const automatic = auto !== undefined
  const selected = automatic ? undefined : selectedSttRow(rows, value)
  const shown = automatic ? '' : selected ? sttSelectionValue(selected) : value

  if (automatic) {
    labels[''] =
      auto === 'disabled'
        ? agentCopy.sttAutomaticOff
        : auto === 'none'
          ? agentCopy.sttAutomaticNone
          : agentCopy.sttAutomatic(autoSttRow(rows, auto)?.name ?? auto)
  }

  const unknown = shown && !rowValues.includes(shown) && !extraCommands.includes(shown) ? [shown] : []
  const options = [...(automatic ? [''] : []), ...rowValues, ...extraCommands, ...unknown]
  const local = selectedSttRow(rows, 'local')

  // What still needs doing: the pick's own setup, or (autodetect finds nothing that can run) Local
  // transcription's, the first choice autodetect tries.
  const setup = automatic
    ? auto === 'none' && local
      ? { notice: agentCopy.sttNothingReady, row: local }
      : undefined
    : selected && rowStatus(selected) !== 'ready'
      ? { notice: agentCopy.sttNotReady(selected.name), row: selected }
      : undefined

  return { automatic, hints, labels, options, setup, shown }
}

interface SttProviderFieldProps {
  config: HermesConfigRecord
  schema: ConfigFieldSchema
  profile: ProfileScope
  labelOverride?: string
  descriptionOverride?: string
  /** Run *write* (the backend's own `stt.provider` selection, as `hermes tools` makes it) in the
   *  page's save order; the page shows what the backend reports it wrote. */
  onSelect: (value: string, write: () => Promise<SelectToolsetProviderResponse>) => Promise<unknown>
  /** A config.yaml command provider has no picker row: the page writes it as an owned-key edit. */
  onCommandProvider: (value: string) => void
  /** The keys the backend's provider selection writes (`selection_keys`): only it saves them. */
  onOwnedKeys: (keys: readonly string[]) => void
}

/**
 * The agent's speech-to-text provider picker. Options are the backend's own Speech-to-Text rows
 * (built-ins plus plugin-registered providers, `GET /api/tools/toolsets/stt/config`) and the
 * command providers declared in config.yaml, each marked with this agent's readiness. Choosing a
 * row goes through the backend's provider selection, and a pick that is not ready shows its
 * missing key, install or sign-in right below.
 */
export function SttProviderField({
  config,
  schema,
  profile,
  labelOverride,
  descriptionOverride,
  onSelect,
  onCommandProvider,
  onOwnedKeys
}: SttProviderFieldProps) {
  const { t } = useI18n()
  const copy = t.settings.toolsets
  const agentCopy = useAgentSettingsEditorCopy()
  const queryClient = useQueryClient()
  const queryKey = sttToolsetQueryKey(profile)
  const [selecting, setSelecting] = useState(false)

  const { data, isError, refetch } = useQuery(sttToolsetQuery(profile))

  // Older backends name no keys: the pick's own key is still the backend's.
  const ownedKeys = data ? (data.selection_keys ?? LEGACY_OWNED_KEYS) : undefined

  useEffect(() => {
    if (ownedKeys) {
      onOwnedKeys(ownedKeys)
    }
  }, [ownedKeys, onOwnedKeys])

  const refresh = async () => {
    await refetch()
  }

  const { oauthPending, signInWithOAuth } = useToolsetOAuth({ copy, onApproved: refresh, profile, toolset: 'stt' })

  const value = asText(getNested(config, STT_KEY))
  // Only a backend that names each row's stt.provider value can drive this picker (the managed row
  // alone would otherwise pass for one); an older one or a failed read keeps the plain select.
  const rows =
    data?.has_category && data.providers.some(row => row.stt_provider)
      ? data.providers.filter(row => sttSelectionValue(row))
      : []

  if (isError || (data && rows.length === 0)) {
    return (
      <ConfigField
        descriptionOverride={descriptionOverride}
        enumOptions={enumOptionsFor(STT_KEY, value, config, undefined, schema.options)}
        labelOverride={labelOverride}
        onChange={next => onCommandProvider(String(next))}
        schema={schema}
        schemaKey={STT_KEY}
        value={value}
      />
    )
  }

  const { automatic, hints, labels, options, setup, shown } = sttPicker({
    agentCopy,
    auto: value.trim() ? undefined : (data?.stt_auto_provider ?? undefined),
    commands: commandProviderNames(config, 'stt'),
    rows,
    statusLabel: {
      ready: null,
      needs_keys: t.skills.needsKeys,
      needs_auth: copy.needsSignIn,
      needs_setup: copy.needsSetup
    },
    notInPlanLabel: agentCopy.sttNotInPlan,
    value
  })

  const choose = async (next: string) => {
    const row = rows.find(r => sttSelectionValue(r) === next)

    if (next === '' && automatic) {
      return
    }

    if (!row) {
      onCommandProvider(next)

      return
    }

    setSelecting(true)

    try {
      await onSelect(next, () => selectToolsetProvider('stt', row.name, undefined, profile))
      await queryClient.invalidateQueries({ queryKey })
    } catch (err) {
      notifyError(err, copy.failedSelect(row.name))
    } finally {
      setSelecting(false)
    }
  }

  return (
    <>
      <ConfigField
        descriptionExtra={selecting || !data ? <Loader2 className="size-3.5 animate-spin" /> : undefined}
        descriptionOverride={descriptionOverride}
        enumOptions={options}
        labelOverride={labelOverride}
        onChange={next => void choose(String(next))}
        optionHints={hints}
        optionLabels={labels}
        schema={schema}
        schemaKey={STT_KEY}
        value={shown}
      />
      {setup && (
        <SttProviderSetup
          notice={setup.notice}
          oauthPending={oauthPending}
          onChanged={() => void refresh()}
          onSignIn={signInWithOAuth}
          profile={profile}
          row={setup.row}
        />
      )}
    </>
  )
}

interface SttProviderSetupProps {
  row: ToolProvider
  notice: string
  profile: ProfileScope
  oauthPending: OAuthPendingState | null
  onSignIn: (provider: string, label: string) => Promise<void> | void
  onChanged: () => void
}

/** What a not-ready provider still needs, right below the picker: its key, install or sign-in. */
function SttProviderSetup({ row, notice, profile, oauthPending, onSignIn, onChanged }: SttProviderSetupProps) {
  const { t } = useI18n()
  const copy = t.settings.toolsets
  const agentCopy = useAgentSettingsEditorCopy()
  const status = row.status ?? 'ready'

  const keyField = (envVar: ToolEnvVar) => (
    <EnvVarField
      defaultEditing={!envVar.is_set}
      envVar={envVar}
      isSet={envVar.is_set}
      key={envVar.key}
      onCleared={onChanged}
      onSaved={onChanged}
      profile={profile}
    />
  )

  return (
    <div className="grid gap-2 rounded-lg bg-muted/20 p-3" data-slot="stt-provider-setup">
      <p className="text-[0.72rem] text-muted-foreground">{notice}</p>
      {row.env_vars.map(keyField)}
      {row.post_setup && (
        <ToolsetPostSetupAction
          fallback={
            <PostSetupRunner
              installed={false}
              name={row.name}
              onComplete={onChanged}
              postSetupKey={row.post_setup}
              profile={profile}
              toolset="stt"
            />
          }
          oauthPending={oauthPending}
          onSignIn={(oauthProvider, label) => void onSignIn(oauthProvider, label)}
          postSetupKey={row.post_setup}
          providerName={row.name}
          providerStatus={status}
          signInLabel={copy.nousAuthSignIn}
        />
      )}
      {status !== 'ready' && row.alt_env_vars?.length ? (
        <>
          <p className="text-[0.72rem] text-muted-foreground">{agentCopy.sttOrApiKey}</p>
          {row.alt_env_vars.map(keyField)}
        </>
      ) : null}
      {row.managed_nous_feature && status === 'needs_auth' && row.auth_detail === 'not_entitled' && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[0.72rem] text-muted-foreground">{agentCopy.sttNotEntitled}</p>
          <Button onClick={() => requestRoute(PLANS_ROUTE)} size="sm" variant="outline">
            {agentCopy.sttViewPlans}
          </Button>
        </div>
      )}
      {row.managed_nous_feature && status === 'needs_auth' && row.auth_detail !== 'not_entitled' && (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[0.72rem] text-muted-foreground">{copy.nousIncluded}</p>
          <Button disabled={oauthPending !== null} onClick={() => void onSignIn('nous', row.name)} size="sm">
            {oauthPending ? <Loader2 className="size-3.5 animate-spin" /> : null}
            {copy.nousAuthSignIn}
          </Button>
        </div>
      )}
    </div>
  )
}
