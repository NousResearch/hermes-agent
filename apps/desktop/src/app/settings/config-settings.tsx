import { useStore } from '@nanostores/react'
import { type QueryClient, useQuery, useQueryClient } from '@tanstack/react-query'
import type { ChangeEvent, ReactNode } from 'react'
import { useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { type SetURLSearchParams, useSearchParams } from 'react-router'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { getElevenLabsVoices, getHermesConfigSchema, type ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { isSubmitEnter } from '@/lib/ime'
import { asText } from '@/lib/text'
import type { LiveAuthMode, LiveCredentialKind } from '@/lib/voice-live'
import { confirm } from '@/store/confirm'
import { $activeConnectionId } from '@/store/connections'
import {
  $dataUrlReadMaxMb,
  clampDataUrlReadMaxMb,
  DATA_URL_READ_DEFAULT_MAX_MB,
  DATA_URL_READ_MAX_MAX_MB,
  DATA_URL_READ_MIN_MAX_MB,
  refreshDataUrlReadMaxMb,
  setDataUrlReadMaxMb
} from '@/store/data-url-read-max'
import { recordSettingsSaved } from '@/store/desktop-metrics'
import { $disableF12, setDisableF12 } from '@/store/disable-f12'
import { $alwaysExternalLinks, setAlwaysExternalLinks } from '@/store/external-links'
import { $keepAwakeMode, type KeepAwakeMode, setKeepAwakeMode } from '@/store/keep-awake'
import { refreshMemoryStatus } from '@/store/memory-status'
import { notifyError } from '@/store/notifications'
import { normalizeProfileKey } from '@/store/profile'
import { repoDiscoveryPolicyFromConfig, repoDiscoveryPolicySignature, scanAndRecordRepos } from '@/store/projects'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { useAgentSettingsEditorCopy } from '../agent-settings/settings-copy'
import { useAgentSettingsLayoutCopy } from '../agent-settings/settings-layout-copy'
import { hermesConfigCacheWriter, hermesConfigKey, useHermesConfigRecord } from '../hooks/use-config-record'
import { useOnProfileSwitch } from '../hooks/use-on-profile-switch'
import { useSaveOnLeave } from '../hooks/use-save-on-leave'
import { PanelEmpty } from '../overlays/panel'

import { advancedSearchEntries as advancedSearchEntriesForPage } from './advanced-search'
import { AgentConfigFields } from './agent-config-fields'
import {
  type ConfigSettingsDraft,
  ConfigSettingsDraftContext,
  newConfigDraft,
  rebaseOnFile,
  saveDraftSnapshot,
  withOwnedFrom
} from './config-draft'
import { ownedConfigWrites } from './config-owned-writes'
import { configSubpageForField } from './config-subpages'
import { ConfigTransferGroup } from './config-transfer'
import { DELEGATION_ROUTE_COMPANION_KEY, DelegationRouteRow } from './delegation-route-row'
import { DelegationRoutingSlot } from './delegation/routing-section'
import { SubagentModelGate } from './delegation/subagent-model-gate'
import {
  clearsEnabledToolsets,
  configFieldValue,
  enumOptionsFor,
  filterVoiceFields,
  getNested,
  isExternalMemoryProvider,
  sectionFieldEntries,
  setConfigField,
  type VoiceFieldOptions
} from './helpers'
import { GPT_LIVE_VOICE_KEY, gptLiveVoiceIgnoredOn, gptLiveVoices } from './helpers/gpt-live-voices'
import { HostGatedConfigField } from './host-gated-config-field'
import { LiveVoiceAccess } from './live-voice-access'
import { MemoryConnect } from './memory/connect'
import { MemoryLayersSlot } from './memory/memory-layers'
import { ProviderConfigPanel } from './memory/provider-config-panel'
import { ModelSettings, ModelSettingsSkeleton } from './model-settings'
import {
  AdvancedGlobalLinks,
  fallbackBadgeForProfile,
  FallbackModelsSection,
  type ModelSettingsSubpage
} from './model-settings-unified'
import { OnboardingSettings } from './onboarding-settings'
import { PersonalityField } from './personality-field'
import { PortalSafetySettings } from './portal-safety-fields'
import { PortalVoiceCards, splitLiveVoiceFields } from './portal-voice-engines'
import { EmptyState, ListRow, SettingsContent, SettingsSkeleton, ToggleRow } from './primitives'
import { SettingsProfileScope, useSettingsOwner, useSettingsRequestScope } from './profile-scope'
import { QuickEntrySettings } from './quick-entry-settings'
import { backendImageField, useRareFields } from './rare-fields'
import { RareFieldsNote } from './rare-fields-note'
import { SettingsCard, SettingsOverview } from './settings-card'
import { NATIVE_CONTROL_OFFERED, SETTING_IDS, settingElementId } from './settings-manifest'
import { useSettingsEditsActiveAgent } from './settings-owner-request'
import { SettingsPageSearchField, SettingsPageSearchResults, useSettingsPageSearch } from './settings-page-search'
import { useSettingsPagesCopy } from './settings-pages-copy'
import type { SettingsSearchEntry } from './settings-search'
import { SettingsSubviewTabs } from './settings-subview-tabs'
import { SharedMetricsSettings } from './shared-metrics-settings'
import { SttProviderField, useSttAutoProvider } from './stt-provider-field'
import { settingsSubpages } from './subpages'
import { useDeepLinkHighlight } from './use-deep-link-highlight'
import { useSettingDeepLink } from './use-setting-deep-link'
import { VoiceDesktopRows } from './voice-desktop-rows'
import { useVoiceKindsCopy } from './voice-kinds-copy'

// One display name per engine, on every surface and in every locale (brand names stay as-is);
// Auto and Voice Chat are words, so the picker swaps in their translated labels.
const VOICE_MODE_LABELS = {
  auto: 'Auto',
  chained: 'Chained',
  'gpt-live': 'GPT-Live',
  'grok-live': 'Grok Voice',
  'gemini-live': 'Gemini Live',
  'elevenlabs-live': 'ElevenLabs Realtime'
}

export function ConfigSettings({
  activeSectionId,
  subpage,
  agentModel,
  agentLayout,
  onConfigSaved,
  onMainModelChanged,
  importInputRef
}: ConfigSettingsProps) {
  // Shared "Applies to" scope (null → the app's active profile). Remount the
  // inner page per scope so every draft/seed/autosave ref resets wholesale
  // when the target profile changes — the same guarantee useOnProfileSwitch
  // provides for app-wide switches, without hand-clearing each piece.
  const selectedProfile = useStore($settingsRequestProfile)
  const activeConnection = useStore($activeConnectionId)
  const owner = useSettingsOwner()
  const scopeProfile = owner?.profile ?? selectedProfile
  const connectionId = owner ? owner.connectionId : activeConnection

  return (
    <ConfigSettingsInner
      activeSectionId={activeSectionId}
      agentLayout={agentLayout}
      agentModel={agentModel}
      importInputRef={importInputRef}
      key={JSON.stringify([connectionId, scopeProfile ?? '__active__'])}
      onConfigSaved={onConfigSaved}
      onMainModelChanged={onMainModelChanged}
      scopeProfile={scopeProfile}
      subpage={subpage}
    />
  )
}

interface ConfigSettingsProps {
  activeSectionId: string
  /** Undefined preserves the full section for existing embedded consumers. */
  agentModel?: boolean
  agentLayout?: boolean
  subpage?: string
  onConfigSaved?: () => void
  onMainModelChanged?: (provider: string, model: string) => void
  importInputRef: React.RefObject<HTMLInputElement | null>
}

function useConfigSectionVisibility({
  activeSectionId,
  agentModel,
  subpage,
  hasOwner
}: Pick<ConfigSettingsProps, 'activeSectionId' | 'agentModel' | 'subpage'> & { hasOwner: boolean }) {
  const includesSubpage = (...pages: string[]) => agentModel || subpage === undefined || pages.includes(subpage)
  const portalSafety = usePortalShell() && activeSectionId === 'safety'

  return {
    showModelSettings: activeSectionId === 'model' && includesSubpage('main', 'auxiliary', 'moa'),
    showDesktopSettings: !hasOwner && activeSectionId === 'advanced' && includesSubpage('desktop'),
    showAttachments: !hasOwner && activeSectionId === 'chat' && includesSubpage('attachments'),
    portalSafety,
    // Global Settings only. Classic's Privacy subpage carries the usage-stats switch; the redesign
    // draws Safety as one page, which carries it whatever subpage a link names.
    showSharedMetrics: !hasOwner && activeSectionId === 'safety' && (portalSafety || subpage === 'privacy')
  }
}

interface ConfigLoadingProps {
  configLoaded: boolean
  schemaLoaded: boolean
  configFailed: boolean
  schemaFailed: boolean
  model: boolean
  subpage?: string
  onRetry: () => void
}

function ConfigLoading({
  configLoaded,
  schemaLoaded,
  configFailed,
  schemaFailed,
  model,
  subpage,
  onRetry
}: ConfigLoadingProps) {
  const { t } = useI18n()
  // Classic keeps main's label; the redesign names the action.
  const retryLabel = usePortalShell() ? t.common.retry : t.skills.refresh

  if ((configFailed && !configLoaded) || (schemaFailed && !schemaLoaded)) {
    return (
      <div className="flex h-full min-h-0 flex-1">
        <PanelEmpty
          action={
            <Button onClick={onRetry} size="sm">
              {retryLabel}
            </Button>
          }
          icon="error"
          title={t.settings.config.failedLoad}
        />
      </div>
    )
  }

  if (model) {
    return (
      <SettingsContent>
        <SettingsProfileScope className="mb-5" />
        <div className="mb-6">
          <ModelSettingsSkeleton subpage={subpage} />
        </div>
      </SettingsContent>
    )
  }

  return <SettingsSkeleton sections={[{ rows: 6 }]} />
}

// Runtime & Limits (Figma 895:22651) is one agent page over the runtime, terminal and output parts of
// the advanced config; desktop prefs and tool keys stay on their own pages.
const AGENT_LIMIT_PAGES = new Set(['runtime', 'terminal', 'output'])

/** Which fields an agent settings page shows: its whole section, except the shared advanced one. */
function agentPageShowsField(sectionId: string, key: string): boolean {
  return sectionId !== 'advanced' || AGENT_LIMIT_PAGES.has(configSubpageForField('advanced', key) ?? '')
}

/** The fields this page draws, less the rare ones nobody changed or asked for. */
function useConfigPageFields({
  activeSectionId,
  agentLayout,
  agentModel,
  compactAgent,
  config,
  scope,
  sectionFields = [],
  subpage,
  target,
  targetPage
}: {
  activeSectionId: string
  agentLayout?: boolean
  agentModel?: boolean
  compactAgent?: boolean
  config: HermesConfigRecord | null
  scope: ProfileScope | undefined
  sectionFields?: [string, ConfigFieldSchema][]
  subpage?: string
  target: null | string
  targetPage: null | string
}) {
  const owner = useSettingsOwner()
  const activeConnection = useStore($activeConnectionId)

  return useRareFields({
    config,
    connectionId: owner ? owner.connectionId : activeConnection,
    enabled: usePortalShell(),
    fields: sectionFields.filter(([key]) =>
      compactAgent
        ? agentPageShowsField(activeSectionId, key)
        : agentModel || subpage === undefined || configSubpageForField(activeSectionId, key) === subpage
    ),
    scope,
    // Only the global pages with tabs have siblings to drop.
    sectionFields: agentLayout || owner ? undefined : sectionFields,
    sectionId: activeSectionId,
    subpage,
    target,
    targetPage
  })
}

/** The hidden rail's sibling subpages, one click apart on redesigned global config pages. */
function ConfigSubpageTabs({
  activeSectionId,
  emptyPages,
  enabled,
  onChange,
  subpage
}: {
  activeSectionId: string
  /** Subpages with nothing to show right now: no tab. */
  emptyPages: ReadonlySet<string>
  enabled: boolean
  onChange: (page: string) => void
  subpage?: string
}) {
  const { t } = useI18n()
  const redesign = usePortalShell()

  if (
    !enabled ||
    !redesign ||
    activeSectionId === 'model' ||
    activeSectionId === 'appearance' ||
    activeSectionId === 'safety'
  ) {
    return null
  }

  const subpages = settingsSubpages(`config:${activeSectionId}` as Parameters<typeof settingsSubpages>[0])

  if (subpages.length < 2) {
    return null
  }

  const pages = subpages.filter(page => !emptyPages.has(page.id))

  return (
    <SettingsSubviewTabs
      label={t.settings.sections[activeSectionId] ?? activeSectionId}
      onChange={onChange}
      tabs={pages.map(page => ({ id: page.id, label: t.settings.subpages[page.labelKey] }))}
      value={subpage ?? pages[0]?.id ?? ''}
    />
  )
}

function isUnifiedGlobalModel(
  redesign: boolean,
  activeSectionId: string,
  agentModel: boolean | undefined,
  subpage: string | undefined
): boolean {
  return Boolean(
    redesign && activeSectionId === 'model' && !agentModel && (subpage === 'main' || subpage === undefined)
  )
}

function filterConfigVisibleFields(
  activeSectionId: string,
  fields: [string, ConfigFieldSchema][],
  config: HermesConfigRecord,
  agentModel: boolean | undefined,
  unifiedGlobalModel: boolean,
  voice: VoiceFieldOptions
): [string, ConfigFieldSchema][] {
  const voiceFiltered = activeSectionId === 'voice' ? filterVoiceFields(fields, config, voice) : fields

  return voiceFiltered.filter(
    ([key]) =>
      key !== DELEGATION_ROUTE_COMPANION_KEY &&
      (!(agentModel || unifiedGlobalModel) || key !== 'fallback_providers') &&
      (!unifiedGlobalModel || key !== 'model_context_length')
  )
}

function useModelSectionCallbacks({
  activeSectionId,
  config,
  queryClient,
  scopeProfile,
  searchParams,
  setSearchParams
}: {
  activeSectionId: string
  config: HermesConfigRecord | null
  queryClient: QueryClient
  scopeProfile: string | undefined
  searchParams: URLSearchParams
  setSearchParams: SetURLSearchParams
}) {
  const openModelSubpage = useCallback(
    (page: ModelSettingsSubpage) => {
      const next = new URLSearchParams(searchParams)
      next.set('page', page)
      next.delete('full')
      next.delete('view')
      setSearchParams(next)
    },
    [searchParams, setSearchParams]
  )

  const modelBadgeForProfile = useCallback(
    (profileName: string) =>
      activeSectionId === 'model'
        ? fallbackBadgeForProfile(queryClient, profileName, scopeProfile, config ?? undefined)
        : undefined,
    [activeSectionId, config, queryClient, scopeProfile]
  )

  return { modelBadgeForProfile, openModelSubpage }
}

function renderFallbackSection({
  agentModel,
  config,
  description,
  title,
  unifiedGlobalModel,
  updateConfig
}: {
  agentModel?: boolean
  config: HermesConfigRecord | null
  description: string
  title: string
  unifiedGlobalModel: boolean
  updateConfig: (next: HermesConfigRecord) => void
}): ReactNode {
  if (!(agentModel || unifiedGlobalModel) || !config) {
    return undefined
  }

  return (
    <FallbackModelsSection
      description={description}
      onChange={value => updateConfig(setConfigField(config, 'fallback_providers', value))}
      title={title}
      value={configFieldValue(config, 'fallback_providers')}
    />
  )
}

function ModelSectionSlot({
  activeSectionId,
  agentModel,
  children,
  defaultsExtra,
  fallbackSection,
  onMainModelChanged,
  onOpenSubpage,
  scopeProfile,
  showModelSettings,
  subpage,
  unifiedGlobalModel
}: {
  activeSectionId: string
  agentModel?: boolean
  children: ReactNode
  defaultsExtra?: ReactNode
  fallbackSection: ReactNode
  onMainModelChanged?: (provider: string, model: string) => void
  onOpenSubpage: (page: ModelSettingsSubpage) => void
  scopeProfile: string | undefined
  showModelSettings: boolean
  subpage?: string
  unifiedGlobalModel: boolean
}) {
  if (activeSectionId !== 'model') {
    return null
  }

  const advancedOpen = Boolean(agentModel && subpage && !['main', 'fallbacks'].includes(subpage))

  return (
    <div className={showModelSettings && !unifiedGlobalModel ? 'mb-6' : undefined}>
      <ModelSettings
        advancedChildren={agentModel ? children : undefined}
        advancedOpen={advancedOpen}
        agentLayout={agentModel}
        defaultsExtra={defaultsExtra}
        mainFooter={fallbackSection}
        onMainModelChanged={onMainModelChanged}
        onOpenSubpage={unifiedGlobalModel || agentModel ? onOpenSubpage : undefined}
        scopeProfile={scopeProfile}
        subpage={agentModel ? undefined : subpage}
        unifiedLayout={unifiedGlobalModel}
      />
    </div>
  )
}

function wrapGenericFields(
  agentModel: boolean | undefined,
  unifiedGlobalModel: boolean,
  compactAgent: boolean | undefined,
  children: ReactNode
): ReactNode {
  if (agentModel || unifiedGlobalModel) {
    return null
  }

  return compactAgent ? children : <SettingsOverview>{children}</SettingsOverview>
}

function renderUnifiedContextLength(
  unifiedGlobalModel: boolean,
  fields: [string, ConfigFieldSchema][],
  renderField: (entry: [string, ConfigFieldSchema]) => ReactNode
): ReactNode {
  if (!unifiedGlobalModel) {
    return undefined
  }

  const entry = fields.find(([key]) => key === 'model_context_length')

  return entry ? renderField(entry) : undefined
}

/** The model page's field sets: the agent page keeps the context window with the visible defaults. */
function modelPageFields(
  activeSectionId: string,
  visibleFields: [string, ConfigFieldSchema][],
  agentModel: boolean | undefined
) {
  const modelFields = activeSectionId === 'model' ? visibleFields.filter(([key]) => !key.startsWith('delegation.')) : []
  const contextFields = agentModel ? modelFields.filter(([key]) => key === 'model_context_length') : []
  const mainFields = agentModel ? modelFields.filter(([key]) => key !== 'model_context_length') : modelFields
  const trailingFields = visibleFields.filter(field => !mainFields.includes(field) && !contextFields.includes(field))

  return { contextFields, mainFields, trailingFields }
}

/** The context-window row above Advanced: the agent page's field, or the global model's own row. */
function modelDefaultsExtra(
  agentModel: boolean | undefined,
  contextFields: [string, ConfigFieldSchema][],
  unifiedGlobalModel: boolean,
  fields: [string, ConfigFieldSchema][],
  renderField: (entry: [string, ConfigFieldSchema]) => ReactNode
) {
  if (agentModel) {
    return contextFields.length > 0 ? contextFields.map(renderField) : undefined
  }

  return renderUnifiedContextLength(unifiedGlobalModel, fields, renderField)
}

function ConfigSettingsInner({
  activeSectionId,
  subpage,
  agentModel,
  agentLayout,
  onConfigSaved,
  onMainModelChanged,
  importInputRef,
  scopeProfile
}: ConfigSettingsProps & { scopeProfile: string | undefined }) {
  const { locale, t } = useI18n()
  const pages = useSettingsPagesCopy()
  const owner = useSettingsOwner()
  const redesign = usePortalShell()
  const compactAgent = redesign && agentLayout
  const agentCopy = useAgentSettingsEditorCopy()
  const voiceKinds = useVoiceKindsCopy()
  const agentRows = useAgentSettingsLayoutCopy().rows
  const requestScope = useSettingsRequestScope(scopeProfile)
  const editsActiveAgent = useSettingsEditsActiveAgent(scopeProfile)
  const c = t.settings.config
  const retainedDraft = useContext(ConfigSettingsDraftContext)
  const localDraft = useRef<ConfigSettingsDraft | null>(null)
  const draft = retainedDraft ?? localDraft
  const [config, setConfig] = useState<HermesConfigRecord | null>(() => draft.current?.config ?? null)

  const {
    data: loadedConfig,
    isError: configLoadFailed,
    refetch: refetchConfig,
    writeScope
  } = useHermesConfigRecord(requestScope)
  const queryClient = useQueryClient()

  const {
    data: schemaResponse,
    isError: schemaFailed,
    refetch: refetchSchema
  } = useQuery({
    // Base key when following the active profile (matches every pre-existing
    // consumer); suffixed only for an explicit scope override.
    queryKey: owner
      ? ['hermes-config-schema', owner.connectionId ?? '', owner.profile]
      : scopeProfile == null
        ? ['hermes-config-schema']
        : ['hermes-config-schema', normalizeProfileKey(scopeProfile)],
    queryFn: () => getHermesConfigSchema(requestScope),
    staleTime: 5 * 60 * 1000
  })

  const schema = schemaResponse?.fields ?? null
  const [elevenLabsVoiceOptions, setElevenLabsVoiceOptions] = useState<string[] | null>(null)
  const [elevenLabsVoiceLabels, setElevenLabsVoiceLabels] = useState<Record<string, string>>({})
  const savedDiscoverySignatureRef = useRef<string | undefined>(undefined)

  const [saveVersion, setSaveVersion] = useState(() =>
    draft.current && draft.current.version > draft.current.savedVersion ? draft.current.version : 0
  )

  const mounted = useRef(true)
  useLayoutEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])

  // Keep the seed, baseline and write owner together across presentation changes.
  // Refetches must not replace unsaved fields or redirect their eventual write.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- scoped editor draft, not an atom mirror
  useEffect(() => {
    if (loadedConfig && !draft.current) {
      draft.current = newConfigDraft(loadedConfig, owner ?? writeScope ?? scopeProfile)
      savedDiscoverySignatureRef.current = repoDiscoveryPolicySignature(repoDiscoveryPolicyFromConfig(loadedConfig))
      setConfig(loadedConfig)
    }
  }, [loadedConfig, draft, owner, writeScope, scopeProfile])

  // The seed above runs once. When another surface saves (Agent Overview,
  // Tools & Keys, …) this page's retained draft must adopt the new record —
  // otherwise navigating back to Voice shows the provider from when the page
  // first mounted. Only a clean draft may adopt it: any unsaved edit (version
  // ahead of savedVersion, or a pending removal) is left alone, and so is a
  // save still in flight (savedVersion advances only once it resolves).
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- scoped editor draft, not an atom mirror
  useEffect(() => {
    const pending = draft.current

    if (!loadedConfig || !pending) {
      return
    }

    if (pending.version !== pending.savedVersion || pending.removals.length > 0) {
      return
    }

    if (loadedConfig === pending.baseline) {
      return
    }

    pending.config = loadedConfig
    pending.baseline = loadedConfig
    savedDiscoverySignatureRef.current = repoDiscoveryPolicySignature(repoDiscoveryPolicyFromConfig(loadedConfig))
    setConfig(loadedConfig)
  }, [loadedConfig, draft])

  // A profile switch invalidates (but doesn't clear) the shared config query, so
  // the local draft would otherwise keep profile A's data and autosave it into
  // B. Drop the seed + draft (re-seeds from B's refetch) and zero saveVersion so
  // the pending debounced autosave is cancelled by its effect cleanup.
  useOnProfileSwitch(() => {
    if (owner) {
      return
    }

    draft.current = null
    savedDiscoverySignatureRef.current = undefined
    setConfig(null)
    setSaveVersion(0)
  })

  useEffect(() => {
    let cancelled = false

    getElevenLabsVoices(requestScope)
      .then(result => {
        if (cancelled || !result.available) {
          return
        }

        setElevenLabsVoiceOptions(result.voices.map(voice => voice.voice_id))
        setElevenLabsVoiceLabels(Object.fromEntries(result.voices.map(voice => [voice.voice_id, voice.label])))
      })
      .catch(() => {
        if (!cancelled) {
          setElevenLabsVoiceOptions(null)
          setElevenLabsVoiceLabels({})
        }
      })

    return () => void (cancelled = true)
    // scopeProfile is constant per mount (the inner component is keyed on it).
  }, [requestScope])

  /** Queue a save of the draft as it stands; nothing to do when every edit is already saved. */
  const saveDraft = () => {
    const pending = draft.current

    if (!pending || pending.version <= pending.savedVersion) {
      return
    }

    let v = pending.version
    let snapshot = pending.config

    // Chained onto the queue (not fired directly) so an older save that's
    // still awaiting its response can't land after this one and undo its
    // baseline advance — each save's diff is computed once its predecessor
    // has fully resolved.
    pending.queue = pending.queue.then(async () => {
      // A queued save still runs after the page closes (Esc mid-save): only
      // a newer save of the same draft supersedes it.
      if (pending.savedVersion >= v) {
        return
      }

      try {
        if (pending.imported) {
          await rebaseOnFile(pending)
          v = pending.version
          snapshot = pending.config

          if (draft.current === pending) {
            setConfig(snapshot)
          }
        }

        const patch = await saveDraftSnapshot(pending, v, snapshot, c.autosaveFailed)

        // A background GET that started before this PUT can resolve afterwards
        // and paint the pre-save record over the draft (the resync effect
        // adopts any clean loadedConfig). Drop it before caching our write.
        await queryClient.cancelQueries({ queryKey: hermesConfigKey(pending.writeScope), exact: true })

        // Mirror the saved record into the shared cache so MCP/model surfaces
        // reflect the edit without their own refetch.
        hermesConfigCacheWriter(pending.writeScope)(pending.baseline)
        const savedScope = pending.writeScope

        recordSettingsSaved(patch, schema ?? {}, typeof savedScope === 'string' ? savedScope : savedScope?.profile)

        // The Memory summary's "active" provider is the saved one; reread it.
        if ('memory' in patch) {
          refreshMemoryStatus()
        }

        afterPlainSave(patch)

        // A newer edit stays: the save only adds list entries it found in the file.
        if (pending.version === v || draft.current === pending) {
          setConfig(pending.config)
        }

        if (pending.version === v) {
          // The repo-discovery scan reads the ACTIVE agent's workspace
          // policy; skip it when this page is editing another one.
          if (editsActiveAgent) {
            const discoverySignature = repoDiscoveryPolicySignature(repoDiscoveryPolicyFromConfig(snapshot))

            if (savedDiscoverySignatureRef.current !== discoverySignature) {
              savedDiscoverySignatureRef.current = discoverySignature
              await scanAndRecordRepos(true)
            }
          }

          // An agent page's callback belongs to that open page; the global page refreshes the
          // live config and model stores even after it closed mid-save.
          if (!owner || mounted.current) {
            onConfigSaved?.()
          }
        }
      } catch (err) {
        if (pending.version === v) {
          notifyError(err, c.autosaveFailed, { durationMs: 0 })
        }
      }
    })

    return pending.queue
  }

  // Leaving before the debounce below fires still saves the edit.
  useSaveOnLeave(saveDraft)

  useEffect(() => {
    if (!config || saveVersion === 0) {
      return
    }

    const t = window.setTimeout(saveDraft, 550)

    return () => window.clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- re-arm per edit, not when copy or saveDraft's identity changes
  }, [config, draft, editsActiveAgent, onConfigSaved, owner, queryClient, saveVersion])

  /** *removed*: entries the user deleted in this edit (saved as `unset`, see saveDraftSnapshot). */
  const applyConfig = (proposed: HermesConfigRecord, removed: readonly string[][] = []) => {
    if (!draft.current) {
      return
    }

    // Owned keys change only through their own writes: a proposal's (even a stale one's) are ignored.
    const next = withOwnedFrom(proposed, draft.current.config, draft.current.ownedKeys)

    const version = draft.current.version + 1
    draft.current.removals.push(...removed.map(path => ({ path, version })))

    draft.current.config = next
    draft.current.version += 1
    setConfig(next)
    setSaveVersion(draft.current.version)
  }

  const updateConfig = (next: HermesConfigRecord, removed?: readonly string[][]) => {
    // Guard the single most destructive config edit: clearing the entire
    // "Enabled Toolsets" list silently disables memory, terminal, web search,
    // delegation, and most tools, and a stray select-all + Backspace can do it.
    // Auto-save is debounced with no undo, so confirm a non-empty → empty
    // transition before applying it. Every other edit passes through untouched.
    if (config && clearsEnabledToolsets(config, next)) {
      return confirm({ destructive: true, title: c.toolsetsWipeConfirm }).then(ok => {
        if (ok) {
          applyConfig(next)

          // Answered after the page closed: no autosave effect is left to pick this up.
          if (!mounted.current) {
            void saveDraft()
          }
        }

        return ok
      })
    }

    applyConfig(next, removed)
  }

  const { afterPlainSave, importFile, registerOwnedKeys, runBackendWrite, runOwnedSave } = ownedConfigWrites({
    applyConfig,
    draft,
    failedMessage: c.autosaveFailed,
    queryClient,
    // The debounced autosave would only repeat this save.
    saveDraft: () => {
      setSaveVersion(0)

      return saveDraft()
    },
    setConfig,
    wipeConfirmTitle: c.toolsetsWipeConfirm
  })

  const sectionFields = useMemo(() => {
    if (!schema || !config) {
      return new Map<string, [string, ConfigFieldSchema][]>()
    }

    return sectionFieldEntries(schema, config)
  }, [schema, config])

  const { showModelSettings, showDesktopSettings, showAttachments, portalSafety, showSharedMetrics } =
    useConfigSectionVisibility({ activeSectionId, agentModel, subpage, hasOwner: Boolean(owner) })

  const [searchParams, setSearchParams] = useSearchParams()

  const rare = useConfigPageFields({
    activeSectionId,
    agentLayout,
    agentModel,
    compactAgent,
    config,
    sectionFields: sectionFields.get(activeSectionId),
    subpage,
    target: searchParams.get('field'),
    targetPage: searchParams.get('page'),
    scope: requestScope
  })

  const fields = rare.visible
  // The agent whose backend answers what a row can do (host probes, removals).
  const hostScope = () => writeScope ?? requestScope
  const [autoLive, setAutoLive] = useState<VoiceFieldOptions['live']>()
  const sttAuto = useSttAutoProvider(
    hostScope(),
    config,
    fields.some(([key]) => key === 'stt.provider')
  )

  // Deep-link target from the command palette (?field=<key>): the row can be
  // inside a folded disclosure, on another sub-page the route is switching to,
  // or not mounted until the config record lands. The shared highlight hook
  // polls, opens every enclosing disclosure, scrolls, flashes, then drops the
  // param — so it no longer depends on the row existing in the first render.
  useSettingDeepLink(
    `config:${activeSectionId}`,
    page => (compactAgent && activeSectionId !== 'advanced') || subpage === undefined || page === subpage
  )

  const fieldElementId = useCallback(
    (field: string) => `setting-field-${field === DELEGATION_ROUTE_COMPANION_KEY ? 'delegation.model' : field}`,
    []
  )
  const fieldReady = useCallback(
    (field: string) => {
      if (!config || !schema || !rare.settled) {
        return false
      }

      const targetSubpage = configSubpageForField(activeSectionId, field)

      return targetSubpage === undefined || subpage === undefined || targetSubpage === subpage
    },
    [activeSectionId, config, rare.settled, schema, subpage]
  )
  useDeepLinkHighlight({ elementId: fieldElementId, param: 'field', ready: fieldReady })

  const advancedSearchEntries = useMemo(
    () =>
      advancedSearchEntriesForPage({
        activeSectionId,
        agentModel,
        compactAgent,
        config,
        locale,
        portal: redesign,
        schema,
        t
      }),
    [activeSectionId, agentModel, compactAgent, config, locale, redesign, schema, t]
  )

  const handleImport = (e: ChangeEvent<HTMLInputElement>) =>
    importFile(e, { imported: c.imported, invalidJson: c.invalidJson })

  const unifiedGlobalModel = isUnifiedGlobalModel(redesign, activeSectionId, agentModel, subpage)
  const { modelBadgeForProfile, openModelSubpage } = useModelSectionCallbacks({
    activeSectionId,
    config,
    queryClient,
    scopeProfile,
    searchParams,
    setSearchParams
  })
  const fallbackSection = renderFallbackSection({
    agentModel,
    config,
    description: pages.model.fallbacksDesc,
    title: pages.model.fallbacks,
    unifiedGlobalModel,
    updateConfig
  })
  // Keep the model controller and pending MoA saves at a stable position when
  // selecting siblings or returning to the first page through the parent.
  const renderPage = (children: ReactNode, defaultsExtra?: ReactNode) => (
    <SettingsContent>
      <SettingsProfileScope badgeForProfile={modelBadgeForProfile} className="mb-5" />
      <ModelSectionSlot
        activeSectionId={activeSectionId}
        agentModel={agentModel}
        defaultsExtra={defaultsExtra}
        fallbackSection={fallbackSection}
        onMainModelChanged={onMainModelChanged}
        onOpenSubpage={openModelSubpage}
        scopeProfile={scopeProfile}
        showModelSettings={showModelSettings}
        subpage={subpage}
        unifiedGlobalModel={unifiedGlobalModel}
      >
        {children}
      </ModelSectionSlot>
      <ConfigSubpageTabs
        activeSectionId={activeSectionId}
        emptyPages={rare.emptyPages}
        enabled={!agentLayout && !owner}
        onChange={page => {
          const next = new URLSearchParams(searchParams)
          next.set('page', page)
          setSearchParams(next, { replace: true })
        }}
        subpage={subpage}
      />
      {/* Untitled blocks (device prefs, memory layers, the fields card) keep the page rhythm; an
          agent page lays its blocks out itself (settings-editor.css). */}
      {wrapGenericFields(agentModel, unifiedGlobalModel, compactAgent, children)}
      <input
        accept=".json,application/json"
        className="hidden"
        onChange={handleImport}
        ref={importInputRef}
        type="file"
      />
    </SettingsContent>
  )

  if (!config || !schema || !rare.settled) {
    return (
      <ConfigLoading
        configFailed={configLoadFailed}
        configLoaded={Boolean(config)}
        model={showModelSettings}
        onRetry={() => {
          void refetchConfig()
          void refetchSchema()
        }}
        schemaFailed={schemaFailed}
        schemaLoaded={Boolean(schema)}
        subpage={subpage}
      />
    )
  }

  const visibleFields = filterConfigVisibleFields(activeSectionId, fields, config, agentModel, unifiedGlobalModel, {
    live: autoLive,
    portal: redesign,
    sttAuto
  })
  if (portalSafety) {
    return renderPage(
      <PortalSafetySettings
        config={config}
        fields={sectionFields.get('safety')}
        onChange={updateConfig}
        usageStats={showSharedMetrics}
      />
    )
  }

  const showEmptyState =
    visibleFields.length === 0 &&
    (subpage === undefined
      ? activeSectionId !== 'chat'
      : !showModelSettings && !showDesktopSettings && !showAttachments && !showSharedMetrics)

  // An agent page names its primary rows the way its design draws them.
  const agentRowCopy = (key: string) =>
    compactAgent ? { descriptionOverride: agentRows[key]?.[1], labelOverride: agentRows[key]?.[0] } : {}

  const { engineFields, pageFields } = splitLiveVoiceFields(visibleFields, redesign, activeSectionId)

  // Choices known only at run time: the account's ElevenLabs voices, the voices of the next call's sign-in.
  const liveOptions = (key: string, route?: LiveCredentialKind | null): string[] | undefined => {
    if (key === 'tts.elevenlabs.voice_id') {
      return elevenLabsVoiceOptions ?? undefined
    }

    return key === GPT_LIVE_VOICE_KEY && route ? gptLiveVoices(route) : undefined
  }

  const ignoredVoiceNote = (key: string, route?: LiveCredentialKind | null): ReactNode => {
    const ignoredOn = gptLiveVoiceIgnoredOn(key, getNested(config, key), route)
    const { voiceAccessVoiceChatGptOnly, voiceAccessVoiceIgnored } = t.composer

    return ignoredOn ? (
      <span>{ignoredOn === 'subscription' ? voiceAccessVoiceIgnored : voiceAccessVoiceChatGptOnly}</span>
    ) : undefined
  }

  const renderControl = (
    [key, field]: [string, ConfigFieldSchema],
    summary?: string,
    route?: LiveCredentialKind | null
  ) => (
    <>
      {key === 'delegation.model' ? (
        <SubagentModelGate scope={writeScope ?? scopeProfile}>
          <DelegationRouteRow config={config} onConfigChange={updateConfig} scope={writeScope ?? scopeProfile} />
        </SubagentModelGate>
      ) : key === 'stt.provider' ? (
        <SttProviderField
          config={config}
          {...agentRowCopy(key)}
          onCommandProvider={value =>
            void runOwnedSave({ [key]: value }).catch(err => notifyError(err, c.autosaveFailed, { durationMs: 0 }))
          }
          onOwnedKeys={registerOwnedKeys}
          onSelect={(value, write) => runBackendWrite(write, { [key]: value })}
          profile={hostScope()}
          schema={field}
        />
      ) : key === 'display.personality' ? (
        <PersonalityField
          config={config}
          {...agentRowCopy(key)}
          enumOptions={enumOptionsFor(key, getNested(config, key), config)}
          onConfigChange={updateConfig}
          profile={hostScope()}
          schema={field}
          schemaKey={key}
          value={configFieldValue(config, key)}
        />
      ) : (
        <HostGatedConfigField
          descriptionExtra={
            key === 'memory.provider' && isExternalMemoryProvider(getNested(config, key)) ? (
              <MemoryConnect profile={scopeProfile} provider={String(getNested(config, key))} />
            ) : (
              ignoredVoiceNote(key, route)
            )
          }
          descriptionOverride={
            summary ??
            (compactAgent && key === 'voice.voice_chat_mode'
              ? agentCopy.voiceModeDescription
              : agentRowCopy(key).descriptionOverride)
          }
          enumOptions={
            enumOptionsFor(key, getNested(config, key), config, liveOptions(key, route), field.options)
          }
          labelOverride={compactAgent ? agentRows[key]?.[0] : undefined}
          onChange={value => updateConfig(setConfigField(config, key, value))}
          onOwnedSave={runOwnedSave}
          optionLabels={
            key === 'tts.elevenlabs.voice_id'
              ? elevenLabsVoiceLabels
              : key === 'voice.voice_chat_mode'
                ? { ...VOICE_MODE_LABELS, auto: voiceKinds.autoOption, chained: voiceKinds.chatOption }
                : key === 'stt.local.model'
                  ? { tinyasr: 'TinyASR' }
                  : undefined
          }
          profile={hostScope()}
          schema={field}
          schemaKey={key}
          value={configFieldValue(config, key)}
        />
      )}
      {key === 'memory.provider' && isExternalMemoryProvider(getNested(config, key)) ? (
        <ProviderConfigPanel
          key={String(getNested(config, key))}
          profile={scopeProfile}
          provider={String(getNested(config, key))}
        />
      ) : null}
    </>
  )

  const authFor = (authKey: string) => getNested(config, authKey)

  const onAuthChange = (authKey: string, value: LiveAuthMode) => updateConfig(setConfigField(config, authKey, value))

  /** `route`: what the engine's next call runs on, for a field whose choices depend on it. */
  const renderEngineField = (entry: [string, ConfigFieldSchema], route?: LiveCredentialKind | null): ReactNode => (
    <div className="scroll-mt-6 rounded-lg" id={`setting-field-${entry[0]}`} key={entry[0]}>
      {renderControl(entry, undefined, route)}
      {entry[0] === 'voice.voice_chat_mode' && (
        <LiveVoiceAccess
          authFor={authFor}
          onAuthChange={onAuthChange}
          onAutoModeChange={setAutoLive}
          profile={scopeProfile}
        />
      )}
    </div>
  )

  const renderField = (entry: [string, ConfigFieldSchema]): ReactNode => renderEngineField(entry)

  // The redesign files a page's rows on one card (856:3439); classic keeps the plain list. Live
  // voice engines are disclosures of their own beside the Call Type card, never cards inside it.
  const renderCard = (list: [string, ConfigFieldSchema][], className?: string) =>
    redesign && list.some(([key]) => key === 'voice.voice_chat_mode') ? (
      <PortalVoiceCards
        authFor={authFor}
        className={className}
        engineFields={engineFields}
        fields={list}
        onAuthChange={onAuthChange}
        profile={scopeProfile}
        renderEngineField={renderEngineField}
        renderField={renderField}
        renderPicker={renderControl}
        saved={loadedConfig?.voice}
      />
    ) : (
      <SettingsCard classicClassName="grid gap-1" className={className}>
        {list.map(renderField)}
      </SettingsCard>
    )

  const memoryLayers = (
    <MemoryLayersSlot
      builtin={{
        memory: getNested(config, 'memory.memory_enabled') !== false,
        user: getNested(config, 'memory.user_profile_enabled') !== false
      }}
      profile={scopeProfile}
      provider={asText(getNested(config, 'memory.provider'))}
      sectionId={activeSectionId}
      subpage={subpage}
    />
  )

  // The routing section ends on the "Subagent defaults" heading, so only delegation.* rows may follow
  // it; the model section's other rows (the main model's context window) go above it.
  const {
    contextFields: agentContextFields,
    mainFields: mainModelFields,
    trailingFields
  } = modelPageFields(activeSectionId, pageFields, agentModel)

  const renderFields = (list: [string, ConfigFieldSchema][]) =>
    list.length === 0 ? null : compactAgent ? (
      <AgentConfigFields
        // The provider status card is reference, not a primary control: it files under Advanced.
        advancedExtra={activeSectionId === 'memory' ? memoryLayers : undefined}
        backendImage={backendImageField(config)}
        fields={list}
        renderCard={renderCard}
        renderField={renderField}
        sectionId={activeSectionId}
      />
    ) : (
      renderCard(list)
    )

  const pageContent = (
    <>
      {/* Device-local desktop prefs (not config.yaml) — they live here since
          keeping the machine awake and the global Quick Entry chord are both
          power-user, this-computer-only knobs. */}
      {showDesktopSettings && (
        <>
          <DesktopDeviceSettings />
          <ConfigTransferGroup importInputRef={importInputRef} onConfigSaved={onConfigSaved} />
          {redesign && <AdvancedGlobalLinks />}
        </>
      )}
      {/* Device-local attach/preview byte cap (main-process IPC guard). Chat is
          where image-attachment behavior already lives, so this sits above the
          schema fields for that section. */}
      {showAttachments ? (
        <SettingsCard>
          <AttachmentSizeSetting />
        </SettingsCard>
      ) : null}
      {/* Shared metrics are two coupled opt-ins with a consent side effect, so they
          go through their own RPC rather than the generic field autosave. */}
      {showSharedMetrics ? <SharedMetricsSettings /> : null}
      {!(compactAgent && activeSectionId === 'memory') && memoryLayers}
      {renderFields(mainModelFields)}
      {/* Routing picks the strategy and owns its routes; the subagent model row below is the
          Default strategy's route and goes inert while another strategy decides. */}
      <DelegationRoutingSlot
        readScope={scopeProfile}
        sectionId={activeSectionId}
        subpage={agentModel ? undefined : subpage}
        writeScope={writeScope}
      />
      {activeSectionId === 'voice' && !compactAgent ? <VoiceDesktopRows subpage={subpage} /> : null}
      {showEmptyState ? <EmptyState description={c.emptyDesc} title={c.emptyTitle} /> : renderFields(trailingFields)}
      <RareFieldsNote count={rare.hiddenCount} onShow={rare.show} />
    </>
  )

  return renderPage(
    <AdvancedPageSearch
      enabled={isAdvancedSettingsPage(activeSectionId, compactAgent, agentModel)}
      entries={advancedSearchEntries}
      placeholder={t.settings.search.advancedPlaceholder}
    >
      {pageContent}
    </AdvancedPageSearch>,
    modelDefaultsExtra(agentModel, agentContextFields, unifiedGlobalModel, fields, renderField)
  )
}

function isAdvancedSettingsPage(
  activeSectionId: string,
  compactAgent: boolean | undefined,
  agentModel: boolean | undefined
): boolean {
  return activeSectionId === 'advanced' && !compactAgent && !agentModel
}

/** The Advanced page's index: a top-of-page field that replaces the groups with
 *  matching rows, grouped by the sub-page each one lives on. */
function AdvancedPageSearch({
  children,
  enabled,
  entries,
  placeholder
}: {
  children: ReactNode
  enabled: boolean
  entries: SettingsSearchEntry[]
  placeholder: string
}) {
  const search = useSettingsPageSearch(entries)
  const { setQuery } = search

  // Switching to another settings tab unmounts nothing (the panel is reused),
  // so a stale query would filter the next advanced visit. Clear it on leave.
  useEffect(() => {
    if (!enabled) {
      setQuery('')
    }
  }, [enabled, setQuery])

  if (!enabled) {
    return <>{children}</>
  }

  return (
    <>
      <SettingsPageSearchField onChange={setQuery} placeholder={placeholder} value={search.query} />
      {search.isSearching ? (
        <SettingsPageSearchResults entries={search.results} onSelect={() => setQuery('')} query={search.query} />
      ) : (
        children
      )}
    </>
  )
}

/** Device-local desktop prefs (not config.yaml): keeping the machine awake, F12, external links,
 *  the Quick Entry chord and re-running onboarding. The redesign files them on one card. */
function DesktopDeviceSettings() {
  const { t } = useI18n()
  const c = t.settings.config
  const redesign = usePortalShell()
  const keepAwakeMode = useStore($keepAwakeMode)
  const disableF12 = useStore($disableF12)
  const alwaysExternalLinks = useStore($alwaysExternalLinks)

  const keepAwakeOptions = [
    { id: 'off', label: c.keepAwakeOff },
    { id: 'while-working', label: c.keepAwakeWhileWorking },
    { id: 'always', label: c.keepAwakeAlways }
  ] as const satisfies readonly { id: KeepAwakeMode; label: string }[]

  const rows = (
    <>
      {NATIVE_CONTROL_OFFERED.keepAwake(redesign) && (
        <ListRow
          action={
            <SegmentedControl
              onChange={mode => {
                triggerHaptic('selection')
                setKeepAwakeMode(mode)
              }}
              options={keepAwakeOptions}
              value={keepAwakeMode}
            />
          }
          description={c.keepAwakeDesc}
          id={settingElementId(SETTING_IDS.advanced.keepAwake)}
          title={c.keepAwakeTitle}
        />
      )}
      {NATIVE_CONTROL_OFFERED.disableF12(redesign) && (
        <ToggleRow
          checked={disableF12}
          description={c.disableF12Desc}
          id={settingElementId(SETTING_IDS.advanced.disableF12)}
          label={c.disableF12Title}
          onChange={setDisableF12}
        />
      )}
      {NATIVE_CONTROL_OFFERED.alwaysExternalLinks(redesign) && (
        <ToggleRow
          checked={alwaysExternalLinks}
          description={c.alwaysExternalLinksDesc}
          id={settingElementId(SETTING_IDS.advanced.alwaysExternalLinks)}
          label={c.alwaysExternalLinksTitle}
          onChange={setAlwaysExternalLinks}
        />
      )}
      <QuickEntrySettings />
      <OnboardingSettings />
    </>
  )

  return redesign ? <SettingsCard>{rows}</SettingsCard> : rows
}

/** Free-form MB cap for Desktop's data-URL attach/preview path (main-process). */
function AttachmentSizeSetting() {
  const { t } = useI18n()
  const c = t.settings.config
  const stored = useStore($dataUrlReadMaxMb)
  const [draft, setDraft] = useState(String(stored))

  useEffect(() => {
    void refreshDataUrlReadMaxMb()
  }, [])

  useEffect(() => {
    setDraft(String(stored))
  }, [stored])

  const commit = () => {
    // An empty draft means "reset to the default", not the 1 MB floor
    // (Number('') === 0 would otherwise clamp down to the floor).
    const applied = draft.trim() === '' ? DATA_URL_READ_DEFAULT_MAX_MB : clampDataUrlReadMaxMb(draft)

    // Unchanged: snap the draft back to the stored value and skip the
    // pointless IPC write + haptic.
    if (applied === stored) {
      setDraft(String(stored))

      return
    }

    void setDataUrlReadMaxMb(applied).then(next => {
      setDraft(String(next))

      // On a bridge write failure the store keeps the old value; only
      // celebrate when the new cap actually landed.
      if (next === applied) {
        triggerHaptic('selection')
      }
    })
  }

  return (
    <ListRow
      action={
        <div className="flex items-center gap-2">
          <Input
            aria-label={c.attachmentSizeLabel}
            className="w-20"
            inputMode="numeric"
            max={DATA_URL_READ_MAX_MAX_MB}
            min={DATA_URL_READ_MIN_MAX_MB}
            onBlur={commit}
            onChange={event => setDraft(event.target.value)}
            onKeyDown={event => {
              if (isSubmitEnter(event)) {
                event.currentTarget.blur()
              }
            }}
            type="number"
            value={draft}
          />
          <span className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {c.attachmentSizeUnit}
          </span>
        </div>
      }
      description={c.attachmentSizeDesc}
      id={settingElementId(SETTING_IDS.chat.attachmentSize)}
      title={c.attachmentSizeTitle}
    />
  )
}
