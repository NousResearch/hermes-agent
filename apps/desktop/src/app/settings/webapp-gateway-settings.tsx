import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import type { DesktopConnectionsRegistry } from '@/global'
import { useI18n } from '@/i18n'
import { Check, Loader2 } from '@/lib/icons'
import { $activeConnectionId, $connectionsRegistry, selectConnection } from '@/store/connections'
import { notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import { clearAllSidebarSnapshots } from '@/store/sidebar-snapshot'

import { cloudMachinesBridge, useOnHermesCloudMachine } from './cloud-machines-state'
import { CloudModePanel } from './cloud-mode-panel'
import { ConnectionsRegistrySection } from './connections-registry'
import { type GatewayMode, GatewayModeSection } from './gateway-mode-section'
import { ListRow, Pill, SettingsContent } from './primitives'
import { SettingsCard, SettingsOverview, SettingsPageDescription } from './settings-card'
import { useSettingsPagesCopy } from './settings-pages-copy'

interface ServingHost {
  signedIn: boolean
  url: string
}

/** The card that matches the connection the page is on: the serving machine is Local. */
function servedMode(registry: DesktopConnectionsRegistry | null, activeId: null | string): GatewayMode {
  const kind = registry?.connections.find(connection => connection.id === activeId)?.kind

  return kind && kind !== 'local' ? kind : 'local'
}

/** How often the open page re-reads the saved connections, which native Desktop may change too. */
const SAVED_CONNECTIONS_POLL_MS = 5_000

/**
 * Machines in the Webapp: the same Connection mode cards and Hermes Cloud view as native Desktop
 * (the serving gateway holds the Nous accounts), which host serves the page and signing out of it,
 * then the Saved connections list this machine keeps. Local runtime controls and logs stay native.
 */
export function WebappGatewaySettings({ embedded }: { embedded: boolean }) {
  const { t } = useI18n()
  const g = t.settings.gateway
  const pages = useSettingsPagesCopy()
  const redesign = usePortalShell()
  const [host, setHost] = useState<null | ServingHost>(null)
  const [signingOut, setSigningOut] = useState(false)
  const registry = useStore($connectionsRegistry)
  const activeConnectionId = useStore($activeConnectionId)
  const [mode, setMode] = useState<GatewayMode>(() => servedMode(registry, activeConnectionId))
  const [connectingId, setConnectingId] = useState<null | string>(null)
  // A Hermes Cloud machine cannot open its owner's other machines: no Hermes Cloud mode there.
  const onCloudMachine = useOnHermesCloudMachine(cloudMachinesBridge())
  const hiddenModes: readonly GatewayMode[] = onCloudMachine ? ['cloud'] : []
  const shownMode = hiddenModes.includes(mode) ? 'local' : mode

  useEffect(() => {
    let cancelled = false

    void window.hermesDesktop
      .getConnectionConfig(null)
      .then(config => {
        if (!cancelled) {
          setHost({
            signedIn: config.remoteAuthMode === 'oauth' && config.remoteOauthConnected,
            url: config.remoteUrl
          })
        }
      })
      .catch(err => notifyError(err, g.failedLoad))

    return () => void (cancelled = true)
  }, [g.failedLoad])

  // An edit in native Desktop or another tab shows here while the page is open (the read publishes
  // what changed, which the section and the gateway switcher follow).
  useEffect(() => {
    const list = window.hermesDesktop?.connections?.list

    if (!list) {
      return
    }

    const timer = window.setInterval(() => void list().catch(() => undefined), SAVED_CONNECTIONS_POLL_MS)

    return () => window.clearInterval(timer)
  }, [])

  // Success leaves the page for the login screen, so only a failure re-arms.
  const signOut = async (url: string) => {
    setSigningOut(true)

    try {
      await window.hermesDesktop.oauthLogoutConnectionConfig(url)
      // The signed-out account's chats must not paint on the next launch.
      clearAllSidebarSnapshots()
    } catch (err) {
      notifyError(err, g.signOutFailed)
      setSigningOut(false)
    }
  }

  const hostRow = host ? (
    <ListRow
      action={
        host.signedIn ? (
          <div className="flex items-center gap-2">
            <Pill tone="primary">
              <Check className="size-3" />
              {g.signedIn}
            </Pill>
            <Button disabled={signingOut} onClick={() => void signOut(host.url)} variant="outline">
              {signingOut ? <Loader2 className="animate-spin" /> : null}
              {g.signOut}
            </Button>
          </div>
        ) : null
      }
      description={
        <>
          <span className="block">{host.url}</span>
          <span className="block">{g.webappHostDesc}</span>
        </>
      }
      title={pages.gateway.thisHost}
    />
  ) : null

  const switchToMachine = async (id: string) => {
    setConnectingId(id)

    try {
      await selectConnection(id)
    } catch (err) {
      notifyError(err, g.cloudConnectFailed)
    } finally {
      setConnectingId(null)
    }
  }

  // Local is the machine serving this page (shown once, here); Remote and SSH add a saved
  // connection in place, which this machine dials for the page.
  const modePanels: Record<GatewayMode, () => ReactNode> = {
    cloud: () => (
      <CloudModePanel
        activeConnectionId={activeConnectionId}
        connectingId={connectingId}
        connections={registry?.connections ?? []}
        onUse={id => void switchToMachine(id)}
      />
    ),
    local: () => (hostRow ? <SettingsCard>{hostRow}</SettingsCard> : null),
    remote: () => <ConnectionsRegistrySection compose="remote" key="remote" />,
    ssh: () => <ConnectionsRegistrySection compose="ssh" key="ssh" />
  }

  const modeSection = (
    <>
      <GatewayModeSection disabled={false} hidden={hiddenModes} mode={shownMode} onSelect={setMode} />
      {modePanels[shownMode]()}
    </>
  )

  if (redesign) {
    return (
      <SettingsContent bare={embedded}>
        <SettingsPageDescription>{pages.intro.gateways}</SettingsPageDescription>
        <SettingsOverview>
          {modeSection}
          <ConnectionsRegistrySection />
        </SettingsOverview>
      </SettingsContent>
    )
  }

  return (
    <SettingsContent bare={embedded}>
      {modeSection}
      <ConnectionsRegistrySection />
    </SettingsContent>
  )
}
