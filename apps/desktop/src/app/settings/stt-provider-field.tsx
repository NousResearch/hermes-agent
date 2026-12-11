import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { getToolsetConfig, type ProfileScope, profileScopeKey, selectToolsetProvider } from '@/hermes'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { asText } from '@/lib/text'
import { notifyError } from '@/store/notifications'
import type { ConfigFieldSchema, HermesConfigRecord, ToolProvider, ToolProviderStatus } from '@/types/hermes'

import { useAgentSettingsEditorCopy } from '../agent-settings/settings-copy'

import { ConfigField } from './config-field'
import { commandProviderNames, enumOptionsFor, getNested } from './helpers'
import { EnvVarField, PostSetupRunner } from './toolset-config-panel'
import { ToolsetPostSetupAction, useToolsetOAuth } from './toolset-oauth'

const STT_KEY = 'stt.provider'

/** The `stt.provider` value a picker row writes: the managed row stores `nous`. */
export function sttSelectionValue(row: ToolProvider): string {
  return row.managed_nous_feature ? 'nous' : (row.stt_provider ?? '')
}

/** The row an agent's `stt.provider` names; unset is Local Whisper, the autodetect default. */
export function selectedSttRow(rows: readonly ToolProvider[], value: string): ToolProvider | undefined {
  const current = value.trim().toLowerCase() || 'local'

  return rows.find(row => sttSelectionValue(row).toLowerCase() === current)
}

export const sttToolsetQueryKey = (profile: ProfileScope) => ['toolset-config', 'stt', profileScopeKey(profile)]

interface SttProviderFieldProps {
  config: HermesConfigRecord
  schema: ConfigFieldSchema
  profile: ProfileScope
  labelOverride?: string
  descriptionOverride?: string
  /** Run *write* (the backend's own `stt.provider` selection, as `hermes tools` makes it) in the
   *  page's save order, then mirror *value* into the page. */
  onSelect: (value: string, write: () => Promise<unknown>) => Promise<unknown>
  /** A config.yaml command provider has no picker row: the page saves it like any field. */
  onCommandProvider: (value: string) => void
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
  onCommandProvider
}: SttProviderFieldProps) {
  const { t } = useI18n()
  const copy = t.settings.toolsets
  const agentCopy = useAgentSettingsEditorCopy()
  const queryClient = useQueryClient()
  const queryKey = sttToolsetQueryKey(profile)
  const [selecting, setSelecting] = useState(false)

  const { data, isError, refetch } = useQuery({
    queryKey,
    queryFn: () => getToolsetConfig('stt', profile),
    staleTime: 30_000
  })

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

  const statusLabel: Record<ToolProviderStatus, string | null> = {
    ready: null,
    needs_keys: t.skills.needsKeys,
    needs_auth: copy.needsSignIn,
    needs_setup: copy.needsSetup
  }

  const rowStatus = (row: ToolProvider): ToolProviderStatus => row.status ?? 'ready'
  const labels = Object.fromEntries(rows.map(row => [sttSelectionValue(row), row.name]))

  const hints = Object.fromEntries(
    rows.flatMap(row => {
      const status = statusLabel[rowStatus(row)]

      return status ? [[sttSelectionValue(row), status]] : []
    })
  )

  const rowValues = rows.map(sttSelectionValue)
  const commands = commandProviderNames(config, 'stt').filter(name => !rowValues.includes(name))
  const selected = selectedSttRow(rows, value)
  const shown = selected ? sttSelectionValue(selected) : value
  const options = [
    ...rowValues,
    ...commands,
    ...(shown && !rowValues.includes(shown) && !commands.includes(shown) ? [shown] : [])
  ]

  const choose = async (next: string) => {
    const row = rows.find(r => sttSelectionValue(r) === next)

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

  const status = selected ? rowStatus(selected) : 'ready'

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
      {selected && status !== 'ready' && (
        <div className="grid gap-2 rounded-lg bg-muted/20 p-3" data-slot="stt-provider-setup">
          <p className="text-[0.72rem] text-muted-foreground">{agentCopy.sttNotReady(selected.name)}</p>
          {selected.env_vars.map(envVar => (
            <EnvVarField
              defaultEditing={!envVar.is_set}
              envVar={envVar}
              isSet={envVar.is_set}
              key={envVar.key}
              onCleared={() => void refresh()}
              onSaved={() => void refresh()}
              profile={profile}
            />
          ))}
          {selected.post_setup && (
            <ToolsetPostSetupAction
              fallback={
                <PostSetupRunner
                  installed={false}
                  onComplete={() => void refresh()}
                  postSetupKey={selected.post_setup}
                  profile={profile}
                  toolset="stt"
                />
              }
              oauthPending={oauthPending}
              onSignIn={(oauthProvider, label) => void signInWithOAuth(oauthProvider, label)}
              postSetupKey={selected.post_setup}
              providerName={selected.name}
              providerStatus={status}
              signInLabel={copy.nousAuthSignIn}
            />
          )}
          {selected.managed_nous_feature && status === 'needs_auth' && (
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-[0.72rem] text-muted-foreground">{copy.nousIncluded}</p>
              <Button
                disabled={oauthPending !== null}
                onClick={() => void signInWithOAuth('nous', selected.name)}
                size="sm"
              >
                {oauthPending ? <Loader2 className="size-3.5 animate-spin" /> : null}
                {copy.nousAuthSignIn}
              </Button>
            </div>
          )}
        </div>
      )}
    </>
  )
}
