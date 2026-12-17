import type { ReactNode } from 'react'

import { machineStatusKind } from '@/app/settings/cloud-machines-state'
import { CloudSignInPendingRow } from '@/app/settings/cloud-sign-in-pending'
import { BrandMark } from '@/components/brand-mark'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { useI18n } from '@/i18n'
import { PORTAL_AGENTS_URL } from '@/lib/hermes-cloud-agents'
import { Cloud, ExternalLink, Globe, Loader2, Monitor } from '@/lib/icons'

import { usePortalSetup } from './use-portal-setup'

interface WelcomeProps {
  onRemote: () => void
}

const card = 'rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) p-4 text-start transition hover:bg-(--chrome-action-hover)'

function AgentPicker({ portal }: { portal: ReturnType<typeof usePortalSetup> }) {
  const { t } = useI18n()
  const { team, picks, phase } = portal
  const copy = t.settings.backup
  const busy = phase !== 'idle'

  if (!team) {
    return null
  }

  const agentsUrl = team.portalBaseUrl ? `${team.portalBaseUrl}/agents` : PORTAL_AGENTS_URL
  const names = team.agents.map(agent => agent.name)
  const duplicates = new Set(names.filter((name, i) => names.indexOf(name) !== i))

  return (
    <div className="grid gap-4">
      <div>
        <h3 className="font-medium">{team.org?.name || t.settings.gateway.cloudTitle}</h3>
        {team.agents.length === 0 ? (
          <>
            <p className="mt-3 text-sm font-medium">{copy.noAgentsTitle}</p>
            <p className="text-sm text-muted-foreground">{copy.noAgentsHelp}</p>
          </>
        ) : <p className="text-sm text-muted-foreground">{t.install.chooseCloudAgents}</p>}
      </div>
      <div className="grid max-h-[35vh] gap-2 overflow-y-auto">
        {team.agents.map(agent => {
          const kind = machineStatusKind({ status: agent.status, isSleeping: false })
          const offline = agent.dashboardGatewayState.toLowerCase() === 'down' ||
            kind === 'stopped' || kind === 'error' || agent.status.toLowerCase() === 'sleeping'
          const reason = offline ? copy.down : !agent.dashboardUrl || kind === 'starting' ? copy.provisioning : ''

          return (
            <label className="flex min-w-0 items-center gap-3 rounded-lg border border-(--ui-stroke-tertiary) px-4 py-3 text-sm" key={agent.id}>
              <Checkbox checked={picks.includes(agent)} disabled={busy || Boolean(reason)} onCheckedChange={() => portal.toggle(agent)} />
              <span className="min-w-0 flex-1 truncate">{agent.name || agent.id}{agent.name && duplicates.has(agent.name) && ` · ${agent.id}`}</span>
              <span className="text-xs text-muted-foreground">{reason || (agent === picks[0] && t.settings.connections.primaryPill)}</span>
            </label>
          )
        })}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button disabled={busy} onClick={() => void portal.open(agentsUrl)} size="sm" variant="secondary">
          {copy.openPortal}<ExternalLink />
        </Button>
        <Button disabled={busy} onClick={() => void portal.discover()} size="sm" variant="ghost">{t.common.refresh}</Button>
        <Button disabled={busy} onClick={() => void portal.discover(true)} size="sm" variant="ghost">{t.install.changeCloudAccount}</Button>
      </div>
      <div className="flex justify-between">
        <Button disabled={busy} onClick={portal.back} size="sm" variant="ghost">{t.common.back}</Button>
        {team.agents.length > 0 && (
          <Button disabled={busy || !picks.length} onClick={() => void portal.connect()} size="sm">
            {busy && <Loader2 className="animate-spin" />}{t.common.connect}
          </Button>
        )}
      </div>
    </div>
  )
}

function PortalProgress({ portal }: { portal: ReturnType<typeof usePortalSetup> }) {
  const { t } = useI18n()

  if (portal.phase === 'browser') {
    return <CloudSignInPendingRow copy={t.settings.gateway} />
  }
  if (portal.phase === 'loading') {
    return (
      <div className="flex items-center justify-between" role="status">
        <span className="text-sm">{t.common.loading}</span>
        <Button onClick={portal.back} size="sm" variant="ghost">{t.common.back}</Button>
      </div>
    )
  }

  return <AgentPicker portal={portal} />
}

interface PortalConnectProps {
  children?: ReactNode
  disabled?: boolean
  onApplied?: () => void
}

/** The same browser session works after startup and when the current server is offline. */
export function LightPortalConnect({ children, disabled, onApplied }: PortalConnectProps) {
  const { t } = useI18n()
  const portal = usePortalSetup(onApplied)

  return (
    <div className="grid gap-3">
      {portal.team || portal.phase !== 'idle' ? <PortalProgress portal={portal} /> : (
        <>
          <Button disabled={disabled} onClick={() => void portal.discover(portal.loginFailed)} size="sm" variant="secondary">
            <Cloud />{t.install.signInWith('Nous Portal')}
          </Button>
          {children}
        </>
      )}
      {portal.error && <p className="text-sm text-destructive" role="alert">{portal.error}</p>}
    </div>
  )
}

export function LightWelcome({ onRemote }: WelcomeProps) {
  const { t } = useI18n()
  const copy = t.install
  const portal = usePortalSetup()

  return (
    <div className="fixed inset-0 z-(--z-setup) flex items-center justify-center bg-background/90 p-4 backdrop-blur-md">
      <div className="grid max-h-full w-full max-w-xl gap-5 overflow-auto rounded-xl border border-(--stroke-nous) bg-card p-6 shadow-nous">
        <div className="flex items-center gap-4">
          <BrandMark className="size-11 shrink-0" />
          <div>
            <h2 className="text-xl font-semibold tracking-tight">{portal.team ? t.settings.gateway.cloudTitle : copy.setupChoiceTitle}</h2>
            <p className="mt-1 text-sm text-muted-foreground">{copy.remoteAccessOff}</p>
          </div>
        </div>
        {portal.team || portal.phase !== 'idle' ? <PortalProgress portal={portal} /> : (
          <div className="grid gap-3">
            <button className={card} onClick={() => void portal.discover()} type="button">
              <span className="flex items-center gap-2 text-sm font-medium"><Cloud className="size-4" />{copy.signInWith('Nous Portal')}</span>
              <span className="mt-1 block text-sm text-muted-foreground">{t.settings.gateway.cloudDesc}</span>
            </button>
            <button className={card} onClick={onRemote} type="button">
              <span className="flex items-center gap-2 text-sm font-medium"><Globe className="size-4" />{copy.connectExistingTitle}</span>
              <span className="mt-1 block text-sm text-muted-foreground">{copy.connectExistingDesc}</span>
            </button>
            <button className={card} onClick={() => void portal.open('https://hermesagent.com/desktop')} type="button">
              <span className="flex items-center gap-2 text-sm font-medium"><Monitor className="size-4" />{copy.runLocally}<ExternalLink className="size-3.5" /></span>
              <span className="mt-1 block text-sm text-muted-foreground">{copy.fullDesktopDownload}</span>
            </button>
            {portal.loginFailed && (
              <Button onClick={() => void portal.discover(true)} size="sm" variant="secondary">{copy.changeCloudAccount}</Button>
            )}
          </div>
        )}
        {portal.error && <p className="text-sm text-destructive" role="alert">{portal.error}</p>}
      </div>
    </div>
  )
}
