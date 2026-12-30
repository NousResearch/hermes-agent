import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useEffect } from 'react'

import { NotificationStack, ToastAskButton, type ToastAskButtonProps } from '@/components/notifications'
import { Button } from '@/components/ui/button'
import { type Translations, useI18n } from '@/i18n'
import { errorDraft } from '@/lib/error-draft'
import { $onlyAgent, type AskOwner, draftForHermes } from '@/store/ask-hermes'
import { $billingBlock } from '@/store/billing-block'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { agentBackendProfile } from '@/store/fleet-roster'
import { useMachineState } from '@/store/machine-status'
import { $desktopOnboarding } from '@/store/onboarding'
import { $profiles } from '@/store/profile'
import { $providerAuthHealth } from '@/store/provider-auth-health'
import { $currentProvider } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { $signUpRequired } from '@/store/visitor-access'

import { agentMachine } from '../agent-settings/landing'
import { connectionsCopy } from '../capabilities/connectors/redesign/connections-copy'
import {
  appViewForPath,
  ARTIFACTS_ROUTE,
  CAPABILITIES_ROUTE,
  CONNECTIONS_ROUTE,
  contributedRoutes,
  CRON_ROUTE,
  INBOX_ROUTE,
  MESSAGING_ROUTE,
  PROFILES_ROUTE,
  routePathname,
  SETTINGS_ROUTE
} from '../routes'
import { redesignSettingsLabels } from '../settings/redesign-navigation'
import { redesignNavigationCopy } from '../settings/redesign-navigation-copy'

import { askAboutErrorCopy } from './ask-about-error-copy'
import { $typedText, watchTypedText } from './typed-text'

const PAGE_NAMES: Record<string, (t: Translations) => string> = {
  [ARTIFACTS_ROUTE]: t => t.sidebar.nav.artifacts,
  [CAPABILITIES_ROUTE]: () => 'Hermes Market',
  [CRON_ROUTE]: t => t.cron.title,
  [INBOX_ROUTE]: t => t.sidebar.nav.inbox,
  [MESSAGING_ROUTE]: t => t.sidebar.nav.messaging,
  [PROFILES_ROUTE]: t => t.profiles.title
}

/** The page at router path `path` as the app names it, or undefined for one it has no name for. */
export function errorPageName(path: string, t: Translations, locale: string): string | undefined {
  const pathname = routePathname(path)

  if (pathname === CONNECTIONS_ROUTE) {
    return connectionsCopy(locale).page.title
  }

  if (pathname === SETTINGS_ROUTE) {
    const copy = redesignNavigationCopy(locale)
    const params = new URLSearchParams(path.split('?')[1] ?? '')
    const tab = params.get('tab') ?? ''
    const labels: Partial<Record<string, string>> = redesignSettingsLabels(t, copy)

    const section = params.has('agentProfile')
      ? copy.agentSettings
      : (labels[tab] ?? t.settings.sections[tab.replace(/^config:/, '')])

    return section ? `${t.commandCenter.settings} › ${section}` : t.commandCenter.settings
  }

  return appViewForPath(path) === 'chat'
    ? askAboutErrorCopy(locale).chat
    : (PAGE_NAMES[pathname]?.(t) ?? contributedRoutes().find(route => route.path === pathname)?.title)
}

/** The agent of an app with one saved machine and one agent on it, both lists loaded. */
const $soleAgent = computed([$connectionsRegistry, $profiles], (registry, profiles): AskOwner | null =>
  registry?.connections.length === 1 && profiles.length === 1
    ? { connectionId: registry.connections[0]!.id, profile: profiles[0]!.name }
    : null
)

/** An error's own agent carries no name for the profile an SSH machine serves it under. */
function withBackendProfile(owner: AskOwner): AskOwner {
  const targetProfile = agentBackendProfile(owner)

  return targetProfile && targetProfile !== owner.profile ? { ...owner, targetProfile } : owner
}

/** Whether the app already knows `owner` cannot answer: out of credits, or its provider's sign-in has expired. */
function useAccountBlocked(owner: AskOwner): boolean {
  const wall = useStore($billingBlock)
  const provider = useStore($currentProvider)
  const { entries } = useStore($providerAuthHealth)

  const expired = Object.values(entries).some(
    entry =>
      entry.status === 'stale' &&
      entry.provider === provider &&
      agentMachine(entry.connectionId || null) === agentMachine(owner.connectionId) &&
      (entry.profile || 'default') === (agentBackendProfile(owner) ?? owner.profile)
  )

  return Boolean(wall) || expired
}

/**
 * "Ask Hermes" on an error that offers nothing else. Drawn only while its agent can answer
 * (connected, with a model, no sign-up, sign-in or payment in the way), and while pressing it, which leaves
 * this screen, loses nothing the person typed.
 */
export function AskAboutErrorButton({ disabled, notification, onAsk }: ToastAskButtonProps) {
  const { detail, message, origin, title } = notification
  const { locale, t } = useI18n()
  const configured = useStore($desktopOnboarding).configured === true
  const reachable = useMachineState(origin.owner.connectionId) === 'open'
  const accountBlocked = useAccountBlocked(origin.owner)
  const typed = useStore($typedText)
  const portal = usePortalShell()
  const signUpRequired = useStore($signUpRequired)
  const copy = askAboutErrorCopy(locale)

  if (!configured || !reachable || !portal || signUpRequired || accountBlocked || typed) {
    return null
  }

  return (
    <div className="mt-1.5 flex flex-wrap gap-1.5">
      <Button
        disabled={disabled}
        onClick={() =>
          onAsk(() =>
            draftForHermes(
              errorDraft({ detail, message, page: errorPageName(origin.path, t, locale), title }, copy),
              withBackendProfile(origin.owner)
            )
          )
        }
        size="sm"
        type="button"
        variant="outline"
      >
        {copy.ask}
      </Button>
    </div>
  )
}

export function ErrorToasts() {
  useEffect(() => {
    const stops = [$soleAgent.subscribe(agent => $onlyAgent.set(agent)), () => $onlyAgent.set(null), watchTypedText()]

    return () => stops.forEach(stop => stop())
  }, [])

  return (
    <ToastAskButton value={AskAboutErrorButton}>
      <NotificationStack />
    </ToastAskButton>
  )
}
