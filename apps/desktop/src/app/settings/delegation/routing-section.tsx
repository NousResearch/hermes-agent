import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import type { DelegationRouting, ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import type { DelegationRoutingTranslations } from '@/i18n/types_delegation_routing'
import { AlertTriangle, Check, GitFork, Plug, RefreshCw, SlidersHorizontal } from '@/lib/icons'
import { cn } from '@/lib/utils'
import {
  $agentPluginsPendingRestart,
  agentPluginRestartNotificationId,
  isAgentPluginRestartRequired
} from '@/store/agent-plugin-restart'
import { notify } from '@/store/notifications'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'
import { $gatewayRestarting, runGatewayRestart } from '@/store/system-actions'

import { useOwnerCatalog } from '../delegation-model-provider-field'
import { Pill, SectionHeading, SettingsSection } from '../primitives'
import { settingsScopeProfile, useSettingsRequestScope } from '../profile-scope'
import { SettingsCard, SettingsGroup } from '../settings-card'
import { useSettingsGatewayRequest } from '../settings-owner-request'

import { ModelRoutesEditor } from './model-routes'
import { enableAdvancedDelegation, installAdvancedDelegation, useAdvancedDelegationPlugin } from './plugin-actions'
import { ProfileRoutesEditor } from './profile-routes'
import {
  chooseDelegationMode,
  isPluginMode,
  modeAvailable,
  modeChoices,
  MODES,
  PLUGIN_MODES,
  refreshDelegationRouting,
  useDelegationRouting
} from './routing-data'

interface DelegationRoutingSlotProps {
  sectionId: string
  /** Undefined = the whole section is shown (embedded consumers). */
  subpage?: string
  /** The config page's owner: the read origin once the config loaded, else the Applies-to profile. */
  writeScope?: ProfileScope
  readScope?: string
}

/** The Routing section on the page that owns `delegation.*` (Model › Subagents); nothing elsewhere. */
export function DelegationRoutingSlot({ sectionId, subpage, writeScope, readScope }: DelegationRoutingSlotProps) {
  if (sectionId !== 'model' || (subpage !== undefined && subpage !== 'delegation')) {
    return null
  }

  return <DelegationRoutingSection scope={writeScope ?? readScope} />
}

/** Settings › Model › Subagents: how each subagent gets its model, and the routes of the chosen mode.
 *  `settingsHeading` (default on) closes the section with the "Subagent defaults" heading the Model page's
 *  fields sit under; a page that shows only this editor (Settings › Plugins › Advanced Delegation) turns it off,
 *  and sets `explainUnavailable` so a backend without the routing endpoint says so instead of rendering nothing. */
export function DelegationRoutingSection({
  explainUnavailable = false,
  scope,
  settingsHeading = true
}: {
  explainUnavailable?: boolean
  scope: ProfileScope
  settingsHeading?: boolean
}) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  const portal = usePortalShell()
  const query = useDelegationRouting(scope)
  const routing = query.data

  if (routing === null) {
    return explainUnavailable ? (
      <p className="text-xs text-muted-foreground" role="status">
        {r.endpointUnavailable}
      </p>
    ) : null
  }

  const body = routing ? (
    <RoutingBody routing={routing} scope={scope} />
  ) : query.isError ? (
    <div className="flex items-center gap-2" role="status">
      <p className="text-xs text-muted-foreground">{r.loadFailed}</p>
      <Button disabled={query.isFetching} onClick={() => void query.refetch()} size="xs" variant="secondary">
        {t.common.retry}
      </Button>
    </div>
  ) : portal ? (
    <SettingsCard>
      {MODES.map(mode => (
        <div className="py-(--portal-settings-row-pad)" key={mode}>
          <Skeleton className="h-9 rounded-lg" />
        </div>
      ))}
    </SettingsCard>
  ) : (
    <div className="grid gap-1.5">
      {MODES.map(mode => (
        <Skeleton className="h-14 rounded-lg" key={mode} />
      ))}
    </div>
  )

  // Portal files Routing on one card row per choice and its "Subagent defaults" heading on the
  // shared section header; classic keeps the icon heading and the bordered option boxes.
  if (portal) {
    return (
      <>
        <SettingsGroup description={r.intro} title={r.title}>
          {body}
        </SettingsGroup>
        {settingsHeading && <SettingsGroup title={r.settingsTitle} />}
      </>
    )
  }

  return (
    <>
      <SettingsSection icon={GitFork} title={r.title}>
        <p className="mb-3 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">{r.intro}</p>
        {body}
      </SettingsSection>
      {settingsHeading && <SectionHeading icon={SlidersHorizontal} title={r.settingsTitle} />}
    </>
  )
}

function RoutingBody({ routing, scope }: { routing: DelegationRouting; scope: ProfileScope }) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  const portal = usePortalShell()
  const mode = routing.configured
  const blocked = Boolean(routing.blocked_reason)
  const { providers } = useOwnerCatalog(scope)
  const providerNames = new Map(providers.map(p => [p.slug, p.name]))
  const pluginNeeded = (isPluginMode(mode) && blocked) || PLUGIN_MODES.some(option => !modeAvailable(routing, option))
  const options = modeChoices(routing).map(option => (
    <ModeOption
      available={modeAvailable(routing, option)}
      blocked={blocked && option === mode}
      key={option}
      mode={option}
      onChoose={() => void chooseDelegationMode(scope, option, r.modeFailed)}
      routing={routing}
      selected={option === mode}
    />
  ))

  return (
    <>
      {/* Portal: one card whose rows divide on the shared hairline. Classic keeps the boxed radios. */}
      {portal ? (
        <SettingsCard aria-label={r.title} role="radiogroup">
          {options}
        </SettingsCard>
      ) : (
        <div aria-label={r.title} className="grid gap-1.5" role="radiogroup">
          {options}
        </div>
      )}
      {pluginNeeded ? <AdvancedDelegationStatus blocked={blocked && isPluginMode(mode)} scope={scope} /> : null}
      {blocked && !isPluginMode(mode) && <BlockedBanner message={thirdPartyBlockedMessage(routing, r)} scope={scope} />}
      {mode === 'model_map' && (
        <div className="mt-6">
          <ModelRoutesEditor
            providerNames={providerNames}
            routeKeys={routing.backends.find(b => b.name === 'model_map')?.route_keys ?? []}
            routes={routing.model_map}
            scope={scope}
          />
        </div>
      )}
      {mode === 'profile_routes' && (
        <div className="mt-6">
          <ProfileRoutesEditor profiles={routing.profiles} routes={routing.profile_routes} scope={scope} />
        </div>
      )}
    </>
  )
}

/** A saved third-party backend that cannot run: registered but unavailable, or no plugin provides it at all. */
function thirdPartyBlockedMessage(routing: DelegationRouting, r: DelegationRoutingTranslations): string {
  const backend = routing.backends.find(b => b.name === routing.configured)

  return backend ? r.blockedUnavailable(backend.label || backend.name) : r.blockedUnregistered(routing.configured)
}

/** Label + description of a picker row: the copy of a mode the page edits, else the plugin backend's own. */
function modeCopy(routing: DelegationRouting, mode: string, r: DelegationRoutingTranslations) {
  if (mode === 'default' || isPluginMode(mode)) {
    return r.modes[mode]
  }

  const backend = routing.backends.find(b => b.name === mode)

  return { label: backend?.label || mode, description: backend?.description || r.thirdPartyDescription }
}

interface ModeOptionProps {
  routing: DelegationRouting
  mode: string
  selected: boolean
  blocked: boolean
  available: boolean
  onChoose: () => void
}

/** The picker row's skin: Portal's flush card row (its card draws the hairline), or classic's box. */
function modeOptionClass(portal: boolean, selected: boolean, blocked: boolean, available: boolean): string {
  if (portal) {
    return cn(!selected && available && 'portal-row-bleed-hover', 'transition-colors')
  }

  return cn(
    'rounded-lg border transition-colors hover:transition-none',
    selected
      ? blocked
        ? 'border-ds-warning/50 bg-ds-warning/5'
        : 'border-(--ui-stroke-secondary) bg-(--ui-bg-tertiary)'
      : 'border-(--ui-stroke-tertiary)',
    !selected && available && 'hover:bg-(--chrome-action-hover)'
  )
}

function ModeOption({ routing, mode, selected, blocked, available, onChoose }: ModeOptionProps) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  const portal = usePortalShell()
  const copy = modeCopy(routing, mode, r)

  return (
    <div
      className={modeOptionClass(portal, selected, blocked, available)}
      data-blocked={blocked || undefined}
      data-mode={mode}
    >
      <button
        aria-checked={selected}
        className={cn(
          'flex w-full items-start gap-3 text-left disabled:cursor-default',
          portal ? 'py-(--portal-settings-row-pad)' : 'px-3 py-2.5'
        )}
        disabled={!available || selected}
        onClick={onChoose}
        role="radio"
        type="button"
      >
        <span
          aria-hidden
          className={cn(
            'mt-0.5 grid size-4 shrink-0 place-items-center rounded-full border',
            selected
              ? 'border-primary bg-primary text-primary-foreground'
              : 'border-(--ui-stroke-primary) bg-background',
            !available && !selected && 'opacity-60'
          )}
        >
          {selected && <Check className="size-2.5" />}
        </span>
        <span className="grid min-w-0 gap-0.5">
          <span className="flex flex-wrap items-center gap-2">
            <span
              className={cn(
                'text-[length:var(--conversation-text-font-size)] font-medium',
                available || selected ? 'text-foreground' : 'text-(--ui-text-secondary)'
              )}
            >
              {copy.label}
            </span>
            {selected && (blocked ? <Pill tone="warn">{r.blockedPill}</Pill> : <Pill tone="primary">{r.inUse}</Pill>)}
            {mode !== 'default' && (!available || !isPluginMode(mode)) && !blocked && (
              <Pill tone="muted">
                <Plug className="size-3" />
                {r.plugin}
              </Pill>
            )}
          </span>
          <span className="text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
            {copy.description}
          </span>
        </span>
      </button>
    </div>
  )
}

/** The saved mode cannot run, so core refuses every subagent: say so, the fix, and the way back to Default. */
function BlockedBanner({ message, action, scope }: { message: string; action?: ReactNode; scope: ProfileScope }) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing

  return (
    <div
      className="mt-2 flex flex-wrap items-start gap-x-3 gap-y-2 rounded-md border border-ds-warning/40 bg-ds-warning/10 px-3 py-2.5"
      data-slot="delegation-blocked"
      role="alert"
    >
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-ds-warning" />
      <div className="grid min-w-0 flex-1 basis-64 gap-0.5">
        <span className="text-[length:var(--conversation-text-font-size)] font-medium text-foreground">{message}</span>
        <span className="text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-secondary)">
          {r.blockedDetail}
        </span>
      </div>
      <div className="flex shrink-0 items-center gap-2">
        {action}
        <Button onClick={() => void chooseDelegationMode(scope, 'default', r.modeFailed)} size="sm" variant="secondary">
          {r.useDefault}
        </Button>
      </div>
    </div>
  )
}

/** Where the Advanced Delegation plugin stands for the owner: a hint under the picker, or, when the saved mode
 *  is one of its own, the blocked banner with the fix (Install / Turn on / restart). */
function AdvancedDelegationStatus({ blocked, scope }: { blocked: boolean; scope: ProfileScope }) {
  const { t } = useI18n()
  const r = t.settings.model.subagents.routing
  // An agent page's plugin list, install and enable belong to its owner, never the app's active
  // profile or the classic "Applies to" pick.
  const requestGateway = useSettingsGatewayRequest()
  const selectedProfile = useStore($settingsRequestProfile)
  const owner = settingsScopeProfile(useSettingsRequestScope(selectedProfile ?? null))
  const { row, state } = useAdvancedDelegationPlugin(requestGateway, owner)
  const restarting = useStore($gatewayRestarting)

  if (state === 'loading') {
    return blocked ? <BlockedBanner message={r.blockedMissing} scope={scope} /> : null
  }

  const restartForDelegation = async () => {
    if (await runGatewayRestart(scope)) {
      void refreshDelegationRouting(scope)
    }
  }

  const action =
    state === 'missing' ? (
      <Button onClick={() => void installAdvancedDelegation(owner, r.installUnavailable)} size="sm" variant="outline">
        {r.installPlugin}
      </Button>
    ) : state === 'disabled' && row?.key ? (
      <Button
        onClick={() =>
          void enableAdvancedDelegation(requestGateway, row.key!, owner, r.enableFailed).then(result => {
            if (result.ok) {
              const pending = isAgentPluginRestartRequired(
                $agentPluginsPendingRestart.get(),
                row.key,
                owner,
                requestGateway.ownerKey
              )

              if (result.restartPending && pending) {
                notify({
                  id: agentPluginRestartNotificationId(row.key!, owner, requestGateway.ownerKey),
                  kind: 'warning',
                  message: t.skills.plugins.restartRequiredToast(row.name),
                  action: { label: t.commandCenter.restartGateway, onClick: () => void restartForDelegation() }
                })
              }

              void refreshDelegationRouting(scope)
            }
          })
        }
        size="sm"
        variant="outline"
      >
        {r.enablePlugin}
      </Button>
    ) : state === 'not_loaded' ? (
      <Button disabled={restarting} onClick={() => void restartForDelegation()} size="sm" variant="secondary">
        <RefreshCw className={restarting ? 'animate-spin' : undefined} />
        {restarting ? t.messaging.restarting : t.commandCenter.restartGateway}
      </Button>
    ) : null

  if (blocked) {
    const message = { disabled: r.blockedDisabled, missing: r.blockedMissing, not_loaded: r.blockedNotLoaded }[state]

    return <BlockedBanner action={action} message={message} scope={scope} />
  }

  const message = { disabled: r.pluginDisabled, missing: r.pluginMissing, not_loaded: r.pluginNotLoaded }[state]

  return (
    <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5 px-1" data-slot="delegation-plugin-hint">
      <Plug className="size-3.5 shrink-0 text-(--ui-text-tertiary)" />
      <span className="text-xs text-(--ui-text-secondary)">{message}</span>
      {action}
    </div>
  )
}
