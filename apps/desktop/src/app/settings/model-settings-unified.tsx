import type { ModelOptionProvider } from '@hermes/shared'
import type { QueryClient } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { AuxiliaryModelsResponse, MoaConfigResponse, ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { ChevronDown, Loader2 } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import { asText } from '@/lib/text'
import { cn } from '@/lib/utils'
import { normalizeProfileKey } from '@/store/profile'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigKey } from '../hooks/use-config-record'
import { PageSectionHeader } from '../redesign/page-section'
import { SETTINGS_ROUTE } from '../routes'

import { CONTROL_TEXT } from './constants'
import { FallbackModelsField } from './fallback-models-field'
import { getNested } from './helpers'
import { ModelSelect } from './model-select'
import { ListRow } from './primitives'
import { SettingsCard, SettingsGroup, SettingsLinkRow } from './settings-card'
export type ModelSettingsSubpage = 'auxiliary' | 'delegation' | 'moa'

/** Count complete `{ provider, model }` fallback pairs in `fallback_providers`. */
export function countConfiguredFallbacks(value: unknown): number {
  if (!Array.isArray(value)) {
    return 0
  }

  let count = 0

  for (const item of value) {
    if (item && typeof item === 'object') {
      const record = item as Record<string, unknown>

      if (String(record.provider ?? '').trim() && String(record.model ?? '').trim()) {
        count += 1
      }
    } else if (typeof item === 'string' && item.includes('/')) {
      count += 1
    }
  }

  return count
}

/** Read a profile's fallback count from the active record or React Query config cache without triggering fetches. */
export function fallbackBadgeForProfile(
  queryClient: QueryClient,
  profileName: string,
  currentScope: string | undefined,
  currentConfig: HermesConfigRecord | undefined,
  badge: { count: (count: number) => string; none: string }
): string | undefined {
  const normalized = normalizeProfileKey(profileName)
  const activeKey = currentScope ? normalizeProfileKey(currentScope) : undefined

  const record =
    activeKey && normalized === activeKey && currentConfig
      ? currentConfig
      : queryClient.getQueryData<HermesConfigRecord>(hermesConfigKey(profileName))

  if (!record) {
    return undefined
  }

  const count = countConfiguredFallbacks(getNested(record, 'fallback_providers'))

  return count > 0 ? badge.count(count) : badge.none
}

export function FallbackModelsSection({
  bleed,
  description,
  id = 'setting-field-fallback_providers',
  onChange,
  onIncompleteChange,
  scope,
  title,
  value
}: {
  bleed?: boolean
  description: string
  /** The settings deep-link anchor; null where a second copy of the section would duplicate it. */
  id?: null | string
  onChange: (next: Record<string, unknown>[]) => void
  onIncompleteChange?: (incomplete: boolean) => void
  scope?: ProfileScope
  title: string
  value: unknown
}) {
  const { t } = useI18n()
  const configured = countConfiguredFallbacks(value)

  return (
    <SettingsGroup
      description={description}
      id={id ?? undefined}
      meta={
        configured > 0
          ? t.settings.model.fallbackConfiguredCount(configured)
          : t.settings.model.fallbackNone
      }
      title={title}
    >
      <FallbackModelsField
        bleed={bleed}
        onChange={onChange}
        onIncompleteChange={onIncompleteChange}
        scope={scope}
        value={value}
        variant="card"
      />
    </SettingsGroup>
  )
}

function auxiliarySummary(
  auxiliary: AuxiliaryModelsResponse | null,
  copy: { auto: string; custom: (count: number) => string }
): string {
  if (!auxiliary) {
    return copy.auto
  }

  const custom = auxiliary.tasks.filter(task => {
    const provider = (task.provider ?? '').trim().toLowerCase()

    return Boolean(provider && provider !== 'auto' && provider !== 'main')
  }).length

  return custom > 0 ? copy.custom(custom) : copy.auto
}

function delegationSummary(config: HermesConfigRecord | undefined, inheritsMain: string): string {
  if (!config) {
    return inheritsMain
  }

  const backend = asText(getNested(config, 'delegation.backend'))

  if (backend && backend !== 'default') {
    return backend
  }

  const model = asText(getNested(config, 'delegation.model'))

  return model || inheritsMain
}

function moaSummary(moa: MoaConfigResponse | null, off: string): string {
  if (!moa) {
    return off
  }

  const activeName = moa.active_preset || moa.default_preset
  const preset = activeName ? moa.presets[activeName] : undefined

  if (!preset || preset.enabled === false) {
    return off
  }

  return activeName
}

export function MoreModelSettingsSection({
  auxiliary,
  config,
  moa,
  onOpenSubpage
}: {
  auxiliary: AuxiliaryModelsResponse | null
  config: HermesConfigRecord | undefined
  moa: MoaConfigResponse | null
  onOpenSubpage: (page: ModelSettingsSubpage) => void
}) {
  const { t } = useI18n()
  const m = t.settings.model

  return (
    <SettingsGroup
      description={t.settings.sections.moreModelSettingsDescription}
      title={t.settings.sections.moreModelSettings}
    >
      <SettingsCard data-slot="more-model-settings-card">
        <SettingsLinkRow
          description={t.settings.subpages.modelAuxiliaryDescription}
          meta={auxiliarySummary(auxiliary, { auto: m.auxiliaryAuto, custom: m.auxiliaryCustomCount })}
          onClick={() => onOpenSubpage('auxiliary')}
          title={t.settings.subpages.modelAuxiliary}
        />
        <SettingsLinkRow
          description={t.settings.subpages.advancedDelegationDescription}
          meta={delegationSummary(config, m.inheritsMain)}
          onClick={() => onOpenSubpage('delegation')}
          title={t.settings.subpages.advancedDelegation}
        />
        <SettingsLinkRow
          description={t.settings.subpages.modelMoaDescription}
          meta={moaSummary(moa, t.common.off)}
          onClick={() => onOpenSubpage('moa')}
          title={t.settings.subpages.modelMoa}
        />
      </SettingsCard>
    </SettingsGroup>
  )
}

/** Surface global settings that have no top-level Settings Home row from Advanced › Desktop & startup. */
export function AdvancedGlobalLinks() {
  const { t } = useI18n()
  const navigate = useNavigate()

  return (
    <SettingsGroup description={t.settings.sections.moreSettingsDescription} title={t.settings.sections.moreSettings}>
      <SettingsCard data-slot="advanced-global-links">
        <SettingsLinkRow
          description={t.pageDescriptions.behavior}
          onClick={() => void navigate(`${SETTINGS_ROUTE}?tab=config:chat`)}
          title={t.settings.sections.chat}
        />
        <SettingsLinkRow
          description={t.settings.nav.backupDescription}
          onClick={() => void navigate(`${SETTINGS_ROUTE}?tab=backup`)}
          title={t.settings.nav.backup}
        />
        <SettingsLinkRow
          description={t.settings.nav.apiKeysDescription}
          onClick={() => void navigate(`${SETTINGS_ROUTE}?tab=keys`)}
          title={t.settings.nav.apiKeys}
        />
        <SettingsLinkRow
          description={t.settings.nav.pluginsDescription}
          onClick={() => void navigate(`${SETTINGS_ROUTE}?tab=plugins`)}
          title={t.settings.nav.plugins}
        />
      </SettingsCard>
    </SettingsGroup>
  )
}

function MainModelControls({
  children,
  enabled,
  label,
  title,
  description
}: {
  children: ReactNode
  enabled?: boolean
  label: string
  title: string
  description: string
}) {
  if (!enabled) {
    return <>{children}</>
  }

  return (
    <SettingsCard>
      <ListRow
        action={
          <Popover>
            <PopoverTrigger asChild>
              <Button aria-label={title} className="max-w-full" size="lg" variant="outline">
                <span className="truncate">{label}</span>
                <ChevronDown />
              </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-[min(28rem,calc(100vw-2rem))] max-h-[80vh] overflow-y-auto">
              {children}
            </PopoverContent>
          </Popover>
        }
        description={description}
        title={title}
      />
    </SettingsCard>
  )
}

function MainModelActionControl({
  activating,
  apiKeyDraft,
  needsSetup,
  onActivateApiKey,
  onApiKeyDraftChange,
  onRefreshModels,
  onSelectModel,
  onStartProviderSetup,
  selectedModel,
  selectedProvider,
  selectedProviderModels,
  selectedProviderRow,
  setupIsApiKey
}: {
  activating: boolean
  apiKeyDraft: string
  needsSetup: boolean
  onActivateApiKey: () => void
  onApiKeyDraftChange: (value: string) => void
  onRefreshModels: () => Promise<void>
  onSelectModel: (model: string) => void
  onStartProviderSetup: () => void
  selectedModel: string
  selectedProvider: string
  selectedProviderModels: readonly string[]
  selectedProviderRow?: ModelOptionProvider
  setupIsApiKey: boolean
}) {
  const { t } = useI18n()
  const m = t.settings.model

  if (!needsSetup) {
    return (
      <ModelSelect
        aria-label={m.model}
        className="w-full min-w-0 max-w-full @2xl:w-72 [&_[data-slot=select-value]]:truncate"
        models={selectedProviderModels}
        onRefresh={onRefreshModels}
        onValueChange={onSelectModel}
        provider={selectedProviderRow}
        providerSlug={selectedProvider}
        value={selectedModel}
      />
    )
  }

  if (!setupIsApiKey) {
    return (
      <Button onClick={onStartProviderSetup} size="sm" variant="textStrong">
        {m.setUpProvider(selectedProviderRow?.name ?? m.setupProviderFallback)}
      </Button>
    )
  }

  return (
    <div className="grid w-full min-w-0 max-w-full @2xl:w-72 justify-items-end gap-2">
      <Input
        aria-label={t.settings.credentials.pasteLabelKey(selectedProviderRow?.name ?? selectedProvider)}
        autoComplete="off"
        className={cn('min-w-0', CONTROL_TEXT)}
        onChange={event => onApiKeyDraftChange(event.target.value)}
        onKeyDown={event => {
          if (isSubmitEnter(event)) {
            onActivateApiKey()
          }
        }}
        placeholder={m.pasteApiKey(selectedProviderRow?.key_env ?? m.apiKeyFallback)}
        type="password"
        value={apiKeyDraft}
      />
      <Button disabled={!apiKeyDraft.trim() || activating} onClick={onActivateApiKey} size="sm">
        {activating && <Loader2 className="size-3.5 animate-spin" />}
        {activating ? m.activating : m.activate}
      </Button>
    </div>
  )
}

function MainModelSetupNote({
  needsSetup,
  selectedProviderRow,
  setupIsApiKey
}: {
  needsSetup: boolean
  selectedProviderRow?: ModelOptionProvider
  setupIsApiKey: boolean
}) {
  const { t } = useI18n()

  if (!needsSetup || setupIsApiKey || !selectedProviderRow) {
    return null
  }

  return (
    <p className="mt-2 text-xs text-muted-foreground">
      {selectedProviderRow.auth_type === 'api_key'
        ? t.settings.model.needsApiKeyNote(selectedProviderRow.name)
        : t.settings.model.browserSignInNote(selectedProviderRow.name)}
    </p>
  )
}

export interface MainModelSectionProps {
  activating: boolean
  agentLayout?: boolean
  apiKeyDraft: string
  applying: boolean
  mainDefaults: ReactNode
  mainModel: { model: string; provider: string } | null
  mainNotices: ReactNode
  mainProviderOptions: readonly ModelOptionProvider[]
  needsSetup: boolean
  onActivateApiKey: () => void
  onApiKeyDraftChange: (value: string) => void
  onApply: () => void
  onRefreshModels: () => Promise<void>
  onSelectModel: (model: string) => void
  onStartProviderSetup: () => void
  onSwitchProvider: (slug: string) => void
  selectedModel: string
  selectedProvider: string
  selectedProviderModels: readonly string[]
  selectedProviderRow?: ModelOptionProvider
  setupIsApiKey: boolean
  unifiedLayout?: boolean
}

export function MainModelSection(props: MainModelSectionProps) {
  const { t } = useI18n()
  const m = t.settings.model
  const {
    agentLayout,
    applying,
    mainDefaults,
    mainModel,
    mainNotices,
    mainProviderOptions,
    needsSetup,
    onApply,
    onSwitchProvider,
    selectedModel,
    selectedProvider,
    selectedProviderRow,
    setupIsApiKey,
    unifiedLayout
  } = props

  const rows = (
    <>
      <ListRow
        action={
          <Select onValueChange={onSwitchProvider} value={selectedProviderRow?.slug ?? selectedProvider}>
            <SelectTrigger
              aria-label={m.provider}
              className={cn(
                'w-full min-w-0 max-w-full @2xl:w-72 [&_[data-slot=select-value]]:truncate',
                CONTROL_TEXT
              )}
            >
              <SelectValue placeholder={m.provider} />
            </SelectTrigger>
            <SelectContent>
              {mainProviderOptions.map(provider => (
                <SelectItem key={provider.slug || 'none'} value={provider.slug || 'none'}>
                  {provider.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
        title={m.provider}
      />
      <ListRow action={<MainModelActionControl {...props} />} title={m.model} />
    </>
  )

  const fields = (
    <>
      {!unifiedLayout && <p className="mb-3 text-xs text-muted-foreground">{m.appliesDesc}</p>}
      {unifiedLayout ? rows : <div className="grid gap-1">{rows}</div>}
      {!needsSetup && (
        <div className={unifiedLayout ? 'unified-model-apply-row' : 'flex justify-end pt-1'}>
          <Button disabled={!selectedProvider || !selectedModel || applying} onClick={onApply} size="sm">
            {applying && <Loader2 className="size-3.5 animate-spin" />}
            {applying ? m.applying : t.common.apply}
          </Button>
        </div>
      )}
      <MainModelSetupNote
        needsSetup={needsSetup}
        selectedProviderRow={selectedProviderRow}
        setupIsApiKey={setupIsApiKey}
      />
    </>
  )

  if (unifiedLayout) {
    return (
      <SettingsGroup description={m.appliesDesc} title={t.settings.subpages.modelMain}>
        <SettingsCard data-slot="unified-main-model-card">{fields}</SettingsCard>
        {mainNotices}
      </SettingsGroup>
    )
  }

  return (
    <section className={agentLayout ? 'agent-settings-main-model' : undefined}>
      {agentLayout && <PageSectionHeader heading="h3" title={t.settings.subpages.modelMain} />}
      <MainModelControls
        description={m.appliesDesc}
        enabled={agentLayout}
        label={mainModel?.model || m.model}
        title={m.model}
      >
        {fields}
        {!agentLayout && mainDefaults}
        {!agentLayout && mainNotices}
      </MainModelControls>
      {/* A closed picker popover must not hide a load or apply failure. */}
      {agentLayout && mainNotices}
    </section>
  )
}
