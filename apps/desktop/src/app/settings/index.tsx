import './global-overviews.css'

import { useStore } from '@nanostores/react'
import { type ComponentProps, type ComponentType, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Navigate, useLocation, useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { codiconIcon } from '@/components/ui/codicon'
import { KbdCombo } from '@/components/ui/kbd'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { DOCS_URL } from '@/lib/docs'
import { openExternalLink } from '@/lib/external-link'
import { triggerHaptic } from '@/lib/haptics'
import { servedByHermesCloud } from '@/lib/hermes-cloud-host'
import {
  Activity,
  Archive,
  BarChart3,
  Bell,
  CloudUpload,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Gateway,
  Globe,
  Info,
  Keyboard,
  KeyRound,
  Network,
  RefreshCw,
  Search,
  Settings2,
  ShieldLock,
  SlidersHorizontal,
  Upload,
  Wrench,
  Zap
} from '@/lib/icons'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { typeToFocusChar } from '@/lib/keybinds/composer-focus-keys'
import { cn } from '@/lib/utils'
import { $commandPaletteOpen, openCommandPalettePage } from '@/store/command-palette'
import { $activeConnectionId } from '@/store/connections'
import { recordFeatureUse, settingsArea } from '@/store/desktop-metrics'
import { bindingsFor } from '@/store/keybinds'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $settingsScopeProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'

import { agentRouteOwner } from '../agent-settings/overview-queries'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { OverlayIconButton } from '../overlays/overlay-chrome'
import { OverlayMain, OverlayNav, type OverlayNavGroup, OverlaySplitLayout } from '../overlays/overlay-split-layout'
import { OverlayView } from '../overlays/overlay-view'
import { PageHero, type PageHeroArt } from '../redesign/page-hero'
import { COMMAND_CENTER_ROUTE, SETTINGS_ROUTE } from '../routes'

import { AboutSettings } from './about-settings'
import { AppearanceSettings } from './appearance-settings'
import { BackupSettings } from './backup-settings'
import { BILLING_VIEWS, BillingSettings, type BillingSubView } from './billing'
import { deriveBillingView, useBillingState, useSubscriptionState } from './billing/use-billing-state'
import { ConfigSettings } from './config-settings'
import { useConfigTransfer } from './config-transfer'
import { SECTIONS } from './constants'
import { GatewaySettings } from './gateway-settings'
import { KeybindSettings } from './keybind-settings'
import { KEYS_VIEWS, KeysSettings, type KeysView } from './keys-settings'
import { rememberSettingsPage } from './last-page'
import { movedSettingsTabRedirect } from './moved-tabs'
import { NotificationsSettings } from './notifications-settings'
import { SettingsPageHeaderActionsHost, SettingsPageHeaderSlot } from './page-header-slot'
import {
  PAGE_SCOPED_PARAMS,
  PLUGINS_NAV_ICON,
  pluginSettingsNavChildren,
  PluginSettingsPane,
  usePluginSettingsRoute
} from './plugin-settings'
import { SettingsBreadcrumbContext } from './primitives'
import { type SettingsOwner, SettingsOwnerContext } from './profile-scope'
import { PROVIDER_VIEWS, ProvidersSettings, type ProviderView } from './providers-settings'
import { redesignSettingsLabels, settingsNavigationPresentation } from './redesign-navigation'
import { redesignNavigationCopy } from './redesign-navigation-copy'
import { SessionsSettings } from './sessions-settings'
import { globalSettingsPage } from './settings-back'
import { SettingsHome } from './settings-home'
import { SETTINGS_VIEWS } from './settings-views'
import { StorageSettings } from './storage-section'
import { SettingsSubpageHeader } from './subpage-navigation'
import { resolveSettingsSubpage, settingsSubpageIcon, settingsSubpages } from './subpages'
import { SystemSettings } from './system'
import { SystemStatusItemsContext } from './system/status-items-context'
import type { SettingsPageProps, SettingsView as SettingsViewId } from './types'
import { UsageSettings } from './usage'
import { vaultOwnerKey, VaultSettings } from './vault-settings'
import { useWebAccessAvailable, WebAccessSettings } from './web-access-settings'

// Pages that take nothing but the resolved sub-page.
const SUBPAGE_VIEWS: Partial<Record<SettingsViewId, ComponentType<{ subpage?: string }>>> = {
  'config:appearance': AppearanceSettings,
  about: AboutSettings,
  // 'connections' renders the unified page too so the frame before the alias
  // redirect lands doesn't flash the fallback view.
  connections: GatewaySettings,
  gateway: GatewaySettings,
  keybinds: KeybindSettings,
  notifications: NotificationsSettings,
  storage: StorageSettings
}

// Redesign-only Settings pages whose content the Command Center used to own.
const REDESIGN_SETTINGS_PAGES: Partial<Record<SettingsViewId, ComponentType>> = {
  system: SystemSettings,
  usage: UsageSettings
}

/** The Settings pages that carry the page hero band (Account & Plan's overview 18563:12067, Machines
 *  18563:12326); the redesign only. */
function settingsHeroArt(
  redesign: boolean,
  view: SettingsViewId,
  billingView: BillingSubView,
  canViewPlans: boolean
): PageHeroArt | undefined {
  if (!redesign) {
    return undefined
  }

  if (view === 'gateway' || view === 'connections') {
    return 'veil'
  }

  return view === 'billing' && (billingView === 'overview' || !canViewPlans) ? 'stream' : undefined
}

/** Home draws no hero band; every detail page keeps the one it had. */
function settingsSurfaceHero(
  home: boolean,
  simplified: boolean,
  view: SettingsViewId,
  billingView: BillingSubView,
  canViewPlans: boolean
): PageHeroArt | undefined {
  return home ? undefined : settingsHeroArt(simplified, view, billingView, canViewPlans)
}

function recordSettingsUse(home: boolean, view: SettingsViewId) {
  if (!home) {
    recordFeatureUse(settingsArea(view))
  }
}

/** The home replaces the detail shell on the same route; classic never takes this branch. */
function SettingsSurface({ children, home }: { children: ReactNode; home: boolean }) {
  return home ? <SettingsHome /> : <>{children}</>
}

/** The column, and with a band the band's containing block before the content that paints over it. */
function SettingsMain({ children, hero }: { children: ReactNode; hero?: PageHeroArt }) {
  return (
    <OverlayMain className={cn('px-0 pb-0', hero && 'relative')}>
      {hero && <PageHero art={hero} />}
      {children}
    </OverlayMain>
  )
}

/** Type-to-search: printable keystrokes on the Settings surface (outside any
 *  field) open the settings-scoped palette, seeded with the character — same
 *  reflex as the chat surface's type-to-focus, pointed at search instead. */
function useSettingsTypeToSearch() {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ($commandPaletteOpen.get() || isEditableTarget(event.target)) {
        return
      }

      // A dialog opened over Settings (a picker, a confirm) owns the keyboard: a printable key is
      // its business, not a shortcut into the settings palette. Settings itself is an overlay, not
      // a dialog, so only modals above it match. Radix labels its dialog content; the composer's
      // bare role="dialog" help drawer (mounted beneath the overlay) must not count.
      if (
        document.querySelector('[aria-modal="true"], [role="alertdialog"], [role="dialog"][aria-labelledby]') !== null
      ) {
        return
      }

      const char = typeToFocusChar(event)

      if (char === null || char === ' ') {
        return
      }

      event.preventDefault()
      openCommandPalettePage('settings', char)
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])
}

function SettingsSearchPill() {
  const { t } = useI18n()

  // Fake search pill riding the card's top edge, dead-center and half off it.
  // Clicking (or just typing) opens the ⌘K palette scoped to settings; while
  // the palette is up the pill hands over to it — grows slightly and fades,
  // then fades back when the palette closes. It sits outside the raised card,
  // so it needs its own opaque glass surface to mask the content underneath.
  const searchCombo = bindingsFor('nav.commandPalette')[0]
  const paletteOpen = useStore($commandPaletteOpen)

  return (
    <button
      className={cn(
        'flex h-(--titlebar-control-height) items-center gap-1.5 rounded-full border border-(--ui-stroke-secondary) bg-(--ui-chat-surface-background) px-2.5 text-(--ui-text-tertiary) shadow-sm transition-all duration-200 ease-out hover:text-foreground motion-reduce:transition-none',
        paletteOpen && 'pointer-events-none scale-110 opacity-0'
      )}
      data-glass-opaque=""
      data-slot="settings-search-pill"
      onClick={() => {
        triggerHaptic('open')
        openCommandPalettePage('settings')
      }}
      tabIndex={paletteOpen ? -1 : undefined}
      type="button"
    >
      <Search className="size-3" />
      <span className="text-xs">{t.settings.search.pill}</span>
      {searchCombo && <KbdCombo combo={searchCombo} data-slot="settings-search-shortcut" size="sm" variant="ghost" />}
    </button>
  )
}

/** The redesign's settings search: a 30px button at the end of the column's title (16292:16369) in
 *  place of the band's pill; it opens the same palette, and typing or ⌘K still do from anywhere. */
function SettingsSearchButton() {
  const { t } = useI18n()

  return (
    <Tip label={t.settings.search.pill} placement="toolbar">
      <Button
        aria-label={t.settings.search.pill}
        className="portal-chrome-button"
        onClick={() => {
          triggerHaptic('open')
          openCommandPalettePage('settings')
        }}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        <Search />
      </Button>
    </Tip>
  )
}

/** The Settings pages that carry a one-line description under their H1 (HADESK-387). */
function settingsPageDescription(t: Translations, view: SettingsViewId, subpage: string | undefined) {
  if (view === 'providers') {
    return t.pageDescriptions.providers
  }

  if (view === 'keys') {
    return t.pageDescriptions.toolsKeys
  }

  if (view === 'config:model' && subpage === 'main') {
    return t.pageDescriptions.mainModel
  }

  if (view === 'config:chat' && subpage === 'behavior') {
    return t.pageDescriptions.behavior
  }

  if (view === 'config:workspace' && subpage === 'projects') {
    return t.pageDescriptions.projectsDiscovery
  }

  return undefined
}

function redesignPageFor(simplified: boolean, view: SettingsViewId): ComponentType | undefined {
  return simplified ? REDESIGN_SETTINGS_PAGES[view] : undefined
}

/** The redesign-only rail rows (Usage, System) that the Command Center's pages became. Classic keeps
 *  those panels where they are, so this contributes nothing there. */
function redesignDestinationGroups(
  simplified: boolean,
  t: ReturnType<typeof useI18n>['t'],
  activeView: SettingsViewId,
  setActiveView: (view: SettingsViewId) => void
): OverlayNavGroup[] {
  if (!simplified) {
    return []
  }

  return [
    {
      active: activeView === 'usage',
      icon: BarChart3,
      id: 'usage',
      label: t.commandCenter.sections.usage,
      onSelect: () => setActiveView('usage')
    },
    {
      active: activeView === 'system',
      icon: Activity,
      id: 'system',
      label: t.commandCenter.sections.system,
      onSelect: () => setActiveView('system')
    }
  ]
}

/** Storage measures this machine's disk, so only the native app lists it. */
function storageDestination(
  t: ReturnType<typeof useI18n>['t'],
  activeView: SettingsViewId,
  setActiveView: (view: SettingsViewId) => void
): OverlayNavGroup[] {
  return window.hermesDesktop?.storage
    ? [
        {
          active: activeView === 'storage',
          icon: Database,
          id: 'storage',
          label: t.settings.nav.storage,
          onSelect: () => setActiveView('storage')
        }
      ]
    : []
}

/** Classic has no Usage/System Settings pages: those tabs are the Command Center's panels, so a
 *  hand-typed `?tab=usage|system` lands back on the panel instead of a Sessions fallback. */
function ClassicCommandCenterTabRedirect({ simplified, view }: { simplified: boolean; view: SettingsViewId }) {
  const navigate = useNavigate()

  useEffect(() => {
    if (simplified || (view !== 'usage' && view !== 'system')) {
      return
    }

    void navigate(`${COMMAND_CENTER_ROUTE}?section=${view}`, { replace: true })
  }, [navigate, simplified, view])

  return null
}

const LINKED_OWNER_PARAMS = ['agentProfile', 'connection', 'panel']

interface LinkedProvidersProps extends ComponentProps<typeof ProvidersSettings> {
  connectionId: null | string
  profile: null | string
}

/** Classic has no agent page: a link into one agent's providers (provider-settings-route.ts) pins them here. */
function LinkedProvidersSettings({ search, ...props }: ComponentProps<typeof ProvidersSettings> & { search: string }) {
  const params = new URLSearchParams(search)
  const link = { connectionId: params.get('connection'), profile: params.get('agentProfile') }

  return <PinnedProvidersSettings key={JSON.stringify(link)} {...props} {...link} />
}

function PinnedProvidersSettings({ connectionId, onMainModelChanged, profile, ...props }: LinkedProvidersProps) {
  // Pinned on entry like the agent page (entry.tsx), machine included: without one, reads follow the window and
  // saves go to the primary machine.
  const [owner] = useState<SettingsOwner | undefined>(() =>
    profile ? agentRouteOwner(connectionId, profile) : undefined
  )

  return (
    <SettingsOwnerContext.Provider value={owner}>
      <ProvidersSettings {...props} onMainModelChanged={owner ? undefined : onMainModelChanged} />
    </SettingsOwnerContext.Provider>
  )
}

function useSettingsNavigation(simplified: boolean, search: string) {
  const navigate = useNavigate()
  const page = simplified ? globalSettingsPage(search) : null

  return {
    showsHome: page === 'home',
    onBack: page === 'detail' ? () => void navigate(SETTINGS_ROUTE, { replace: true }) : page === 'home' ? null : undefined
  }
}

function buildSubpageSearch(search: string, activeView: SettingsViewId, subpage: string | null, simplified: boolean) {
  const next = new URLSearchParams(search)

  if (subpage) {
    if (!simplified && !next.get('tab')) {
      next.set('tab', activeView)
    }

    next.set('page', subpage)
  }

  return next
}

export function SettingsView({ onClose, onConfigSaved, onMainModelChanged, statusItems }: SettingsPageProps) {
  const simplified = usePortalShell()
  const scopeProfile = useStore($settingsScopeProfile)
  const activeConnectionId = useStore($activeConnectionId)
  const { t, locale } = useI18n()
  const redesignCopy = redesignNavigationCopy(locale)
  const navigate = useNavigate()
  const { hash, pathname, search } = useLocation()
  useSettingsTypeToSearch()

  const { showsHome, onBack } = useSettingsNavigation(simplified, search)

  const openAgentSettings = () => {
    const query = new URLSearchParams({ agentProfile: scopeProfile, panel: 'settings' })

    if (activeConnectionId) {
      query.set('connection', activeConnectionId)
    }

    navigate(`${SETTINGS_ROUTE}?${query}`)
  }

  // MCP moved out of Settings into Capabilities. Keep old `/settings?tab=mcp`
  // deep links working — `useRouteEnumParam` would silently coerce the unknown
  // tab to the default view otherwise. (`tab=plugins` is live: Settings ▸
  // Plugins hosts each plugin's own settings pages.)
  useEffect(() => {
    const redirect = movedSettingsTabRedirect(search)

    if (redirect) {
      navigate(redirect, { replace: true })
    }
  }, [navigate, search])

  const [activeView] = useRouteEnumParam(
    'tab',
    SETTINGS_VIEWS,
    (simplified ? 'billing' : 'config:model') as SettingsViewId
  )

  useEffect(() => recordSettingsUse(showsHome, activeView), [activeView, showsHome])

  // Remember where in Settings the user is so a plain "open Settings" press from a chat returns
  // here (last-page.ts). The home and agent pages leave the memory alone.
  useEffect(() => rememberSettingsPage(search), [search])
  const params = new URLSearchParams(search)
  const requestedSubpage = params.get('page')
  const subpage = resolveSettingsSubpage(activeView, params)
  const needsSubpageRedirect = Boolean(subpage && subpage !== requestedSubpage)
  const subpageSearch = buildSubpageSearch(search, activeView, subpage ?? null, simplified)

  const pageDescription = settingsPageDescription(t, activeView, subpage)

  const openSettingsPage = useCallback(
    (view: SettingsViewId, page?: string) => {
      const next = new URLSearchParams(search)

      for (const key of [...PAGE_SCOPED_PARAMS, ...LINKED_OWNER_PARAMS, 'pview', 'kview', 'bview']) {
        next.delete(key)
      }

      next.set('tab', view)
      const destination = page ?? settingsSubpages(view)[0]?.id

      if (destination) {
        next.set('page', destination)
      }

      navigate({ hash, pathname, search: `?${next}` }, { replace: true })
    },
    [hash, navigate, pathname, search]
  )

  const setActiveView = useCallback((view: SettingsViewId) => openSettingsPage(view), [openSettingsPage])

  // Connections merged into the unified Gateways page: land old
  // `?tab=connections` routes/bookmarks there instead of a dead entry.
  useEffect(() => {
    if (activeView === 'connections') {
      setActiveView('gateway')
    }
  }, [activeView, setActiveView])
  // Providers subnav (Accounts vs API keys) lives in its own param so each
  // sub-view is deep-linkable and survives a refresh.
  const [providerView, setProviderView] = useRouteEnumParam<ProviderView>('pview', PROVIDER_VIEWS, 'accounts')
  const [keysView] = useRouteEnumParam<KeysView>('kview', KEYS_VIEWS, 'tools')
  const [billingView] = useRouteEnumParam<BillingSubView>('bview', BILLING_VIEWS, 'overview')
  const billingState = useBillingState()
  const subscriptionState = useSubscriptionState()
  const billingPresentation = deriveBillingView(billingState.data, subscriptionState.data)
  const canViewPlans = billingPresentation.status === 'normal' && Boolean(billingPresentation.plan?.action)

  // Jump to a section + its sub-view in one navigate. Two sequential setters
  // would each read the same stale `search` and the second would clobber the
  // first's `tab` — so the sub-view never opened on narrow screens.
  const openSubView = useCallback(
    (tab: SettingsViewId, param: string, value: string, fallback: string) => {
      const params = new URLSearchParams(search)

      for (const key of PAGE_SCOPED_PARAMS) {
        params.delete(key)
      }

      params.set('tab', tab)

      if (value === fallback) {
        params.delete(param)
      } else {
        params.set(param, value)
      }

      const qs = params.toString()
      navigate({ hash, pathname, search: qs ? `?${qs}` : '' }, { replace: true })
    },
    [hash, navigate, pathname, search]
  )

  const openProviderView = useCallback(
    (view: ProviderView) => openSubView('providers', 'pview', view, 'accounts'),
    [openSubView]
  )

  const openKeysView = useCallback((view: KeysView) => openSubView('keys', 'kview', view, 'tools'), [openSubView])

  const plugins = usePluginSettingsRoute(activeView === 'plugins')

  const importInputRef = useRef<HTMLInputElement | null>(null)

  const { exportConfig, importConfig, resetConfig } = useConfigTransfer(importInputRef, onConfigSaved)

  const webAccessAvailable = useWebAccessAvailable()

  // Where the nav hides Web Access, its deep link lands on Gateways, like the Connections alias.
  useEffect(() => {
    if (activeView === 'web-access' && !webAccessAvailable) {
      setActiveView('gateway')
    }
  }, [activeView, setActiveView, webAccessAvailable])

  const navGroups: OverlayNavGroup[] = useMemo(
    () =>
      (
        [
          ...SECTIONS.flatMap(s => {
            const view = `config:${s.id}` as SettingsViewId

            const entry = {
              active: activeView === view,
              icon: s.icon,
              id: view,
              label: t.settings.sections[s.id] ?? s.label,
              onSelect: () => setActiveView(view)
            }

            // Credential Vault lives beside the Browser section: it feeds the
            // browser's model-blind vault fill, so the two are one mental unit.
            if (s.id === 'browser') {
              return [
                entry,
                {
                  active: activeView === 'vault',
                  icon: ShieldLock,
                  id: 'vault',
                  label: t.settings.nav.vault,
                  onSelect: () => setActiveView('vault')
                }
              ]
            }

            return [entry]
          }),
          {
            active: activeView === 'notifications',
            icon: Bell,
            id: 'notifications',
            label: t.settings.nav.notifications,
            onSelect: () => setActiveView('notifications')
          },
          {
            active: activeView === 'billing',
            children: [
              {
                active: activeView === 'billing' && (billingView === 'overview' || !canViewPlans),
                icon: BarChart3,
                id: 'bview:overview',
                label: t.settings.subpages.billingOverview,
                onSelect: () => openSubView('billing', 'bview', 'overview', 'overview')
              },
              ...(canViewPlans
                ? [
                    {
                      active: activeView === 'billing' && billingView === 'plans',
                      icon: BarChart3,
                      id: 'bview:plans',
                      label: t.settings.subpages.billingPlans,
                      onSelect: () => openSubView('billing', 'bview', 'plans', 'overview')
                    }
                  ]
                : [])
            ],
            icon: BarChart3,
            id: 'billing',
            label: t.settings.nav.billing,
            onSelect: () => setActiveView('billing')
          },
          // Redesign-only destinations: the Command Center's Usage and System pages, folded into
          // Settings. Classic keeps them where they are.
          ...redesignDestinationGroups(simplified, t, activeView, setActiveView),
          {
            active: activeView === 'providers',
            children: [
              {
                active: activeView === 'providers' && providerView === 'accounts',
                icon: codiconIcon('account'),
                id: 'pview:accounts',
                label: t.settings.nav.providerAccounts,
                onSelect: () => openProviderView('accounts')
              },
              {
                active: activeView === 'providers' && providerView === 'keys',
                icon: KeyRound,
                id: 'pview:keys',
                label: t.settings.nav.providerApiKeys,
                onSelect: () => openProviderView('keys')
              },
              {
                active: activeView === 'providers' && providerView === 'custom-endpoints',
                icon: Globe,
                id: 'pview:custom-endpoints',
                label: t.settings.nav.providerCustomEndpoints,
                onSelect: () => openProviderView('custom-endpoints')
              },
              // Local models ships behind the --local launch flag: no flag, no
              // nav entry (the pane itself also refuses to render, so a stale
              // ?pview=local deep link falls back to accounts-shaped emptiness
              // rather than a hidden feature).
              ...($localModelsEnabled.get()
                ? [
                    {
                      active: activeView === 'providers' && providerView === 'local',
                      icon: Cpu,
                      id: 'pview:local',
                      label: t.settings.nav.providerLocalModels,
                      onSelect: () => openProviderView('local')
                    }
                  ]
                : [])
            ],
            gapBefore: true,
            icon: Zap,
            id: 'providers',
            label: t.settings.nav.providers,
            onSelect: () => setActiveView('providers')
          },
          {
            active: activeView === 'gateway',
            icon: Gateway,
            id: 'gateway',
            label: t.settings.nav.gateway,
            onSelect: () => setActiveView('gateway')
          },
          // Serving the Webapp from THIS machine: only the native app on its local connection.
          ...(webAccessAvailable
            ? [
                {
                  active: activeView === 'web-access',
                  icon: Network,
                  id: 'web-access',
                  label: t.settings.gateway.webAccess.title,
                  onSelect: () => setActiveView('web-access')
                }
              ]
            : []),
          {
            active: activeView === 'keybinds',
            icon: Keyboard,
            id: 'keybinds',
            label: t.settings.nav.keybinds,
            onSelect: () => setActiveView('keybinds')
          },
          {
            active: activeView === 'keys',
            children: [
              {
                active: activeView === 'keys' && keysView === 'tools',
                icon: Wrench,
                id: 'kview:tools',
                label: t.settings.nav.keysTools,
                onSelect: () => openKeysView('tools')
              },
              {
                active: activeView === 'keys' && keysView === 'settings',
                icon: Settings2,
                id: 'kview:settings',
                label: t.settings.nav.keysSettings,
                onSelect: () => openKeysView('settings')
              },
              {
                active: activeView === 'keys' && keysView === 'custom',
                icon: SlidersHorizontal,
                id: 'kview:custom',
                label: t.settings.nav.keysCustom,
                onSelect: () => openKeysView('custom')
              }
            ],
            icon: KeyRound,
            id: 'keys',
            label: t.settings.nav.apiKeys,
            onSelect: () => setActiveView('keys')
          },
          {
            active: activeView === 'sessions',
            icon: Archive,
            id: 'sessions',
            label: t.settings.nav.sessions,
            onSelect: () => setActiveView('sessions')
          },
          // On a Webapp Hermes Cloud serves, the page is backup only: that tab IS a cloud agent.
          {
            active: activeView === 'backup',
            icon: servedByHermesCloud() ? Archive : CloudUpload,
            id: 'backup',
            label: servedByHermesCloud() ? t.settings.nav.backupOnly : t.settings.nav.backup,
            onSelect: () => setActiveView('backup')
          },
          ...storageDestination(t, activeView, setActiveView),
          {
            active: activeView === 'plugins',
            children: pluginSettingsNavChildren(plugins.entries, plugins.target, plugins.open),
            gapBefore: true,
            hasOverview: true,
            icon: PLUGINS_NAV_ICON,
            id: 'plugins',
            label: t.settings.nav.plugins,
            onSelect: () => plugins.open(null)
          },
          {
            active: activeView === 'about',
            gapBefore: true,
            icon: Info,
            id: 'about',
            label: t.settings.nav.about,
            onSelect: () => setActiveView('about')
          }
        ] as OverlayNavGroup[]
      ).map(group => {
        const view = group.id as SettingsViewId
        const children = settingsSubpages(view)

        return children.length
          ? {
              ...group,
              children: children.map(page => ({
                active: group.active && subpage === page.id,
                icon: settingsSubpageIcon(page, group.icon),
                id: `${view}:${page.id}`,
                label: t.settings.subpages[page.labelKey],
                onSelect: () => openSettingsPage(view, page.id)
              }))
            }
          : group
      }),
    [
      activeView,
      billingView,
      canViewPlans,
      keysView,
      plugins,
      providerView,
      simplified,
      subpage,
      t,
      webAccessAvailable,
      setActiveView,
      openProviderView,
      openKeysView,
      openSettingsPage,
      openSubView
    ]
  )

  const {
    groups: displayedGroups,
    headerGroup,
    headerChild,
    headerGroupNavigable
  } = settingsNavigationPresentation(
    navGroups,
    simplified,
    activeView,
    subpage,
    redesignSettingsLabels(t, redesignCopy)
  )

  // The redesign draws these as labelled rows on Advanced (config-transfer.tsx); classic keeps its icons.
  const navFooter = simplified ? (
    <Button onClick={() => openExternalLink(DOCS_URL)} size="sm" type="button" variant="ghost">
      <ExternalLink />
      {t.catalog.documentation}
    </Button>
  ) : (
    <>
      <Tip label={t.settings.exportConfig}>
        <OverlayIconButton onClick={() => void exportConfig()}>
          <Download />
        </OverlayIconButton>
      </Tip>
      <Tip label={t.settings.importConfig}>
        <OverlayIconButton onClick={importConfig}>
          <Upload />
        </OverlayIconButton>
      </Tip>
      <Tip label={t.settings.resetToDefaults}>
        <OverlayIconButton className="hover:text-destructive" onClick={() => void resetConfig()}>
          <RefreshCw />
        </OverlayIconButton>
      </Tip>
    </>
  )

  const SubpageView = SUBPAGE_VIEWS[activeView]
  const RedesignSettingsPage = redesignPageFor(simplified, activeView)

  const activeSettingsContent = SubpageView ? (
    <SubpageView subpage={subpage} />
  ) : activeView.startsWith('config:') ? (
    <ConfigSettings
      activeSectionId={activeView.slice('config:'.length)}
      importInputRef={importInputRef}
      onConfigSaved={onConfigSaved}
      onMainModelChanged={onMainModelChanged}
      subpage={subpage}
    />
  ) : activeView === 'providers' ? (
    <LinkedProvidersSettings
      onClose={onClose}
      onConfigSaved={onConfigSaved}
      onMainModelChanged={onMainModelChanged}
      onViewChange={setProviderView}
      search={search}
      showViewSwitcher={simplified}
      view={providerView}
    />
  ) : activeView === 'keys' ? (
    <KeysSettings onViewChange={openKeysView} view={keysView} />
  ) : activeView === 'billing' ? (
    <BillingSettings />
  ) : RedesignSettingsPage ? (
    <RedesignSettingsPage />
  ) : activeView === 'web-access' ? (
    <WebAccessSettings />
  ) : activeView === 'plugins' ? (
    <PluginSettingsPane
      entries={plugins.entries}
      missing={plugins.missing}
      onOpen={plugins.open}
      pending={plugins.pending}
      target={plugins.target}
    />
  ) : activeView === 'vault' ? (
    <VaultSettings key={vaultOwnerKey(activeConnectionId, scopeProfile)} subpage={subpage} />
  ) : activeView === 'backup' ? (
    <BackupSettings key={vaultOwnerKey(activeConnectionId, scopeProfile)} />
  ) : (
    <SessionsSettings subpage={subpage} />
  )

  return (
    <OverlayView
      closeLabel={t.settings.closeSettings}
      edgeBadge={simplified ? undefined : <SettingsSearchPill />}
      hideClose={simplified}
      onBack={onBack}
      onClose={onClose}
    >
      <OverlaySplitLayout>
        {!simplified && (
          <OverlayNav
            footer={navFooter}
            groups={displayedGroups}
            title={undefined}
            titleAction={<SettingsSearchButton />}
          />
        )}
        <SettingsMain hero={settingsSurfaceHero(showsHome, simplified, activeView, billingView, canViewPlans)}>
          <ClassicCommandCenterTabRedirect simplified={simplified} view={activeView} />
          <SettingsSurface home={showsHome}>
            <SettingsBreadcrumbContext.Provider value>
              <SystemStatusItemsContext.Provider value={statusItems}>
                {/* The frame owns the H1; a page mounts its own actions into the header slot it
                    renders here (HADESK-627). */}
                <SettingsPageHeaderActionsHost>
                  {headerGroup && (
                    <SettingsSubpageHeader
                      child={headerChild}
                      description={pageDescription}
                      group={headerGroup}
                      groupNavigable={headerGroupNavigable}
                      trailing={<SettingsPageHeaderSlot />}
                    />
                  )}
                  {needsSubpageRedirect ? (
                    <Navigate replace to={{ hash, pathname, search: `?${subpageSearch}` }} />
                  ) : (
                    activeSettingsContent
                  )}
                </SettingsPageHeaderActionsHost>
              </SystemStatusItemsContext.Provider>
            </SettingsBreadcrumbContext.Provider>
          </SettingsSurface>
        </SettingsMain>
      </OverlaySplitLayout>
    </OverlayView>
  )
}

export { SettingsView as SettingsPage }
