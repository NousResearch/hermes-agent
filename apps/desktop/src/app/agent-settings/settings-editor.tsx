import './settings-editor.css'

import { type KeyboardEvent, type ReactNode, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { TabDropdown } from '@/components/ui/tab-dropdown'
import { useI18n } from '@/i18n'

import { CapabilitiesView } from '../capabilities'
import { toolsetKeyGroup, useToolsetsQuery } from '../capabilities/toolsets/toolsets-data'
import { useAgentCapabilityCopy } from '../capabilities/ui/agent-capability-copy'
import { MessagingView } from '../messaging'
import { AgentRoutines } from '../routines/agent-routines'
import { BrowserRealProfilePanel } from '../settings/browser-real-profile-panel'
import { ConfigSettings } from '../settings/config-settings'
import { KeysSettings } from '../settings/keys-settings'
import { PluginSettingsPane, usePluginSettingsRoute } from '../settings/plugin-settings'
import { SettingsBreadcrumbContext } from '../settings/primitives'
import { SettingsOwnerContext, SettingsTargetNote } from '../settings/profile-scope'
import {
  PROVIDER_VIEWS,
  type ProviderKeyFocusRequest,
  ProvidersSettings,
  type ProviderView
} from '../settings/providers-settings'
import { RareFieldsNotePage } from '../settings/rare-fields-note'
import { SettingsCard, SettingsDisclosure, SettingsOverview } from '../settings/settings-card'
import type { SettingsPageProps } from '../settings/types'
import { VaultSettings } from '../settings/vault-settings'

import type { AgentRouteOwner, AgentSettingsOwner } from './data'
import { agentSettingsLabels, type AgentSettingsLabels } from './labels'
import { useAgentSettingsEditorCopy } from './settings-copy'
import type { AgentCapabilityCounts } from './settings-counts'
import { AgentGeneralSettings, AgentInstructionsSettings } from './settings-general'
import { useAgentSettingsLayoutCopy } from './settings-layout-copy'
import {
  AGENT_SETTINGS_GROUPS,
  AGENT_SETTINGS_PAGES,
  type AgentSettingsPage,
  agentSettingsSearch,
  type AgentSettingsSection,
  resolveAgentSettingsSection
} from './settings-routes'
import { AgentUserDeviceSetting } from './user-device-setting'

interface AgentSettingsEditorProps extends SettingsPageProps {
  owner: AgentRouteOwner
  onProfileRenamed: (name: string) => Promise<void>
  /** Counts from data the agent page already holds; absent ones stay blank. */
  counts?: AgentCapabilityCounts
  /** False for a page the new header already names: no vertical settings list and no second H2. */
  chrome?: boolean
}

/** Mounted only by the redesign's owner gate. All embedded controls share that immutable owner. */
export function AgentSettingsEditor(props: AgentSettingsEditorProps) {
  return (
    <SettingsOwnerContext.Provider value={props.owner}>
      <SettingsBreadcrumbContext.Provider value>
        <AgentSettingsEditorContent {...props} key={JSON.stringify(props.owner)} />
      </SettingsBreadcrumbContext.Provider>
    </SettingsOwnerContext.Provider>
  )
}

/** The section and group names the agent settings menu and page headings share. */
export function useAgentSettingsLabels(): AgentSettingsLabels {
  const { locale, t } = useI18n()

  return agentSettingsLabels(t, locale)
}

/** Open a settings section in place (the URL is the selection, so deep links and Back work). */
export function useOpenAgentSettingsSection() {
  const location = useLocation()
  const navigate = useNavigate()

  return (next: AgentSettingsSection) =>
    navigate({ pathname: location.pathname, search: agentSettingsSearch(location.search, next) }, { replace: true })
}

// health: allow CC -- HADESK-380: the editor's section switch is the page table; the chrome flag adds one guarded wrapper, not a second renderer
function AgentSettingsEditorContent({
  chrome = true,
  owner,
  counts,
  onClose,
  onConfigSaved,
  onMainModelChanged,
  onProfileRenamed
}: AgentSettingsEditorProps) {
  const { t } = useI18n()
  const layout = useAgentSettingsLayoutCopy()
  const location = useLocation()
  const navigate = useNavigate()
  const params = new URLSearchParams(location.search)
  const section = resolveAgentSettingsSection(params)
  const page = params.get('page') ?? undefined
  const tab = params.get('tab')
  const importInputRef = useRef<HTMLInputElement | null>(null)
  const bodyRef = useRef<HTMLElement | null>(null)

  const labels = useAgentSettingsLabels()

  const open = useOpenAgentSettingsSection()
  // A newly selected page starts at its top, whichever menu chose it; Tools ⇄ its Advanced
  // disclosure is one page and keeps its place.
  const shownPage = section === 'tools-advanced' ? 'tools' : section

  const resetScroll = () => {
    const scroller = bodyRef.current?.closest<HTMLElement>('[data-slot="page-scroll"]')

    if (scroller) {
      scroller.scrollTop = 0
    }

    if (bodyRef.current) {
      bodyRef.current.scrollTop = 0
    }
  }

  useLayoutEffect(resetScroll, [shownPage])

  function openPage(key: string, value: string) {
    resetScroll()

    const next = new URLSearchParams(location.search)
    next.set(key, value)
    void navigate({ pathname: location.pathname, search: `?${next}` }, { replace: true })
  }

  const { capability, config: configSection } = section ? AGENT_SETTINGS_PAGES[section] : {}

  return (
    <div className="agent-settings-editor" data-chrome={chrome ? undefined : 'page'}>
      {chrome && (
        <>
          <AgentSettingsNavigation
            ariaLabel={t.commandCenter.settings}
            counts={counts?.nav}
            labels={labels}
            onOpen={open}
            section={section}
          />
          <AgentSettingsSectionPicker counts={counts?.nav} labels={labels} onOpen={open} section={section} />
        </>
      )}
      <section aria-label={t.commandCenter.settings} className="agent-settings-body" ref={bodyRef}>
        {chrome && <AgentSettingsHeading counts={counts} labels={labels} section={section} />}
        <RareFieldsNotePage>
          {section === 'general' && <AgentGeneralSettings onProfileRenamed={onProfileRenamed} owner={owner} />}
          {section === 'instructions' && <AgentInstructionsSettings owner={owner} />}
          {configSection && (
            <ConfigSettings
              activeSectionId={configSection}
              agentLayout
              agentModel={section === 'model'}
              importInputRef={importInputRef}
              onConfigSaved={onConfigSaved}
              onMainModelChanged={onMainModelChanged}
              subpage={section === 'model' ? page : undefined}
            />
          )}
          {section && capability && (
            <AgentCapabilitiesSettings
              capability={capability}
              onOpenAdvanced={() => open(section === 'tools-advanced' ? 'tools' : 'tools-advanced')}
              owner={owner}
              params={params}
              primary={
                section === 'tools' || section === 'tools-advanced' ? <AgentToolKeys owner={owner} /> : undefined
              }
              section={section}
            >
              {(section === 'tools' || section === 'tools-advanced') && (
                <ConfigSettings
                  activeSectionId="advanced"
                  importInputRef={importInputRef}
                  onConfigSaved={onConfigSaved}
                  subpage="tools"
                />
              )}
            </AgentCapabilitiesSettings>
          )}
          {section === 'safety' && <AgentUserDeviceSetting owner={owner} />}
          {section === 'messaging' && <MessagingView className="agent-settings-messaging" />}
          {section === 'schedules' && <AgentRoutines owner={owner} />}
          {section === 'browser' && (
            <VaultSettings
              after={
                <>
                  <SettingsCard>
                    <BrowserRealProfilePanel profile={owner} />
                  </SettingsCard>
                  <SettingsDisclosure
                    description={layout.summaries.browser}
                    open={tab === 'config:browser' && page === 'network'}
                    title={t.settings.sections.advanced}
                  >
                    <ConfigSettings
                      activeSectionId="browser"
                      importInputRef={importInputRef}
                      onConfigSaved={onConfigSaved}
                      subpage="network"
                    />
                  </SettingsDisclosure>
                </>
              }
              subpage={tab === 'vault' ? page : undefined}
            />
          )}
          {section === 'providers' && (
            <AgentProviderSettings
              onClose={onClose}
              onConfigSaved={onConfigSaved}
              onMainModelChanged={onMainModelChanged}
              onViewChange={view => openPage('pview', view)}
              owner={owner}
              params={params}
            />
          )}
        </RareFieldsNotePage>
      </section>
    </div>
  )
}

interface AgentSettingsHeadingProps {
  labels: AgentSettingsLabels
  section: AgentSettingsSection | null
  counts?: AgentCapabilityCounts
}

function AgentSettingsHeading({ labels, section, counts }: AgentSettingsHeadingProps) {
  const { t } = useI18n()
  const c = useAgentSettingsEditorCopy()
  const capability = useAgentCapabilityCopy()
  const page = section === 'tools-advanced' ? 'tools' : section

  // Tools and Skills lead with what this agent has on (895:14659); the rest keep their fixed line.
  const summary =
    page === 'tools' && counts?.tools
      ? capability.tools.summary(counts.tools.toolsets, counts.tools.tools)
      : page === 'skills' && counts?.skills !== undefined
        ? capability.skills.summary(counts.skills)
        : page && c.descriptions[page]

  return (
    <>
      <header>
        <h2>{section ? labels[section] : t.commandCenter.settings}</h2>
        {summary && <p>{summary}</p>}
      </header>
      {!section && <p role="alert">{c.invalid}</p>}
    </>
  )
}

interface AgentCapabilitiesSettingsProps {
  owner: AgentSettingsOwner
  capability: NonNullable<AgentSettingsPage['capability']>
  section: AgentSettingsSection
  params: URLSearchParams
  onOpenAdvanced: () => void
  /** Everyday controls rendered above Advanced (the Tools page's API keys). */
  primary?: ReactNode
  children: ReactNode
}

function AgentCapabilitiesSettings({
  owner,
  capability,
  section,
  params,
  onOpenAdvanced,
  primary,
  children
}: AgentCapabilitiesSettingsProps) {
  const { t } = useI18n()
  const layout = useAgentSettingsLayoutCopy()
  const tools = capability === 'toolsets'

  if (section === 'plugins' && (params.get('agent') || params.get('plugin'))) {
    return <AgentPluginSettings />
  }

  return (
    <>
      <CapabilitiesView
        className="agent-settings-capabilities"
        embedded
        fixedConnection={owner.connectionId}
        fixedMode={capability}
        fixedProfile={owner.profile}
        installedPluginsOnly
      />
      {tools && primary}
      {tools && (
        // The route owns the expanded state (tab=agent:tools-advanced): opening follows a deep link,
        // and the user's toggle writes back to it.
        <SettingsDisclosure
          description={layout.summaries.tools}
          onOpenChange={next => next !== (section === 'tools-advanced') && onOpenAdvanced()}
          open={section === 'tools-advanced'}
          title={t.settings.sections.advanced}
        >
          {children}
        </SettingsDisclosure>
      )}
    </>
  )
}

/** The tool API keys, grouped by the toolset that calls each (895:23456). */
export function AgentToolKeys({ owner }: { owner: AgentSettingsOwner }) {
  const copy = useAgentCapabilityCopy()
  const { data: toolsets } = useToolsetsQuery(owner)

  const groupBy = useMemo(
    () => (toolsets ? toolsetKeyGroup(toolsets, copy.tools.otherKeys) : undefined),
    [copy.tools.otherKeys, toolsets]
  )

  return <KeysSettings groupBy={groupBy} view="tools" />
}

interface AgentProviderSettingsProps extends SettingsPageProps {
  owner: AgentRouteOwner
  params: URLSearchParams
  onViewChange: (view: ProviderView) => void
}

// Providers & Keys (Figma 895:21016): accounts, then API keys, then custom endpoints under Advanced.
const PROVIDER_SECTIONS = ['accounts', 'keys'] as const

function AgentProviderSettings({
  owner,
  params,
  onClose,
  onConfigSaved,
  onMainModelChanged,
  onViewChange
}: AgentProviderSettingsProps) {
  const { t } = useI18n()
  const c = useAgentSettingsEditorCopy()
  const layout = useAgentSettingsLayoutCopy()
  const [focusedEnvKey, setFocusedEnvKey] = useState<null | ProviderKeyFocusRequest>(null)
  const requested = params.get('pview')
  const known = !requested || PROVIDER_VIEWS.includes(requested as ProviderView)

  const titles: Record<(typeof PROVIDER_SECTIONS)[number], string> = {
    accounts: t.settings.nav.providerAccounts,
    keys: t.settings.nav.providerApiKeys
  }

  // A cross-link ("Have an API key instead?") moves to its section; Local Models is a page of its own.
  const showView = (view: ProviderView) =>
    view === 'local'
      ? onViewChange(view)
      : document.getElementById(`agent-providers-${view}`)?.scrollIntoView({ block: 'start' })

  const openApiKey = (envKey: string) =>
    setFocusedEnvKey(prev => ({ envKey, token: (prev?.token ?? 0) + 1 }))

  const providers = (view: ProviderView) => (
    <ProvidersSettings
      embedded
      focusEnvKey={view === 'keys' ? focusedEnvKey : null}
      onClose={onClose}
      onConfigSaved={onConfigSaved}
      onMainModelChanged={onMainModelChanged}
      onOpenApiKey={view === 'accounts' ? openApiKey : undefined}
      onViewChange={showView}
      view={view}
    />
  )

  if (!known) {
    return <p role="alert">{c.invalid}</p>
  }

  if (requested === 'local') {
    return (
      <ProvidersSettings
        onClose={onClose}
        onConfigSaved={onConfigSaved}
        onMainModelChanged={onMainModelChanged}
        onViewChange={onViewChange}
        showViewSwitcher
        view="local"
      />
    )
  }

  return (
    <SettingsOverview>
      <SettingsTargetNote connectionId={owner.connectionId} profile={owner.profile} />
      {PROVIDER_SECTIONS.map(view => (
        <section className="agent-settings-group" id={`agent-providers-${view}`} key={view}>
          <h3>{titles[view]}</h3>
          {providers(view)}
        </section>
      ))}
      <SettingsDisclosure
        description={layout.summaries.providers}
        open={requested === 'custom-endpoints'}
        title={t.settings.sections.advanced}
      >
        {providers('custom-endpoints')}
      </SettingsDisclosure>
    </SettingsOverview>
  )
}

function AgentPluginSettings() {
  const plugins = usePluginSettingsRoute(true)

  return (
    <PluginSettingsPane
      entries={plugins.entries}
      missing={plugins.missing}
      onOpen={plugins.open}
      pending={plugins.pending}
      target={plugins.target}
    />
  )
}

interface AgentSettingsNavigationProps {
  ariaLabel: string
  labels: AgentSettingsLabels
  section: AgentSettingsSection | null
  counts?: AgentCapabilityCounts['nav']
  onOpen: (section: AgentSettingsSection) => void
}

/** Up/Down, Home and End walk the menu's rows, like the page sidebar's lists. */
function moveMenuFocus(event: KeyboardEvent<HTMLElement>) {
  const rows = [...event.currentTarget.querySelectorAll<HTMLElement>('button')]
  const at = rows.indexOf(document.activeElement as HTMLElement)
  const target = { ArrowDown: rows[at + 1], ArrowUp: rows[at - 1], End: rows.at(-1), Home: rows[0] }[event.key]

  if (at >= 0 && target) {
    event.preventDefault()
    target.focus()
  }
}

const isCurrentSection = (section: AgentSettingsSection | null, id: AgentSettingsSection) =>
  section === id || (id === 'tools' && section === 'tools-advanced')

/** A narrow editor (the app Settings' rule, overlay-split-layout.tsx): one "Section ⌄" menu that
 *  lists every section instead of a capped grid whose last groups fall below the fold. CSS swaps
 *  it in for the inline menu at the editor's narrow container width. */
export function AgentSettingsSectionPicker({
  counts,
  labels,
  onOpen,
  section
}: Omit<AgentSettingsNavigationProps, 'ariaLabel'>) {
  return (
    <div className="agent-settings-section-picker" data-slot="agent-settings-section-picker">
      <TabDropdown
        align="start"
        className="w-60"
        items={AGENT_SETTINGS_GROUPS.flatMap(([group, sections], groupIndex) =>
          sections.map((id, index) => ({
            active: isCurrentSection(section, id),
            id,
            label: `${labels[group]} › ${labels[id]}`,
            meta: counts?.[id] || undefined,
            onSelect: () => onOpen(id),
            separatorBefore: groupIndex > 0 && index === 0
          }))
        )}
      />
    </div>
  )
}

export function AgentSettingsNavigation({ ariaLabel, labels, section, counts, onOpen }: AgentSettingsNavigationProps) {
  return (
    <nav aria-label={ariaLabel} className="agent-settings-navigation" onKeyDown={moveMenuFocus}>
      {AGENT_SETTINGS_GROUPS.map(([group, sections]) => (
        <div className="agent-settings-nav-group" key={group}>
          <h2>{labels[group]}</h2>
          {sections.map(id => (
            <button
              aria-current={isCurrentSection(section, id) ? 'page' : undefined}
              aria-label={counts?.[id] ? `${labels[id]}, ${counts[id]}` : undefined}
              key={id}
              onClick={() => onOpen(id)}
              type="button"
            >
              <span>{labels[id]}</span>
              {/* Zero reads as noise in a nav; the page itself says what is off. */}
              {Boolean(counts?.[id]) && <span className="agent-settings-nav-count">{counts?.[id]}</span>}
            </button>
          ))}
        </div>
      ))}
    </nav>
  )
}
