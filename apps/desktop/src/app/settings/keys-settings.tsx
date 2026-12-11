import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { Field, FieldHint } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { KeyRound, Plus } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import { cn } from '@/lib/utils'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'
import type { EnvVarInfo } from '@/types/hermes'

import {
  CREDENTIAL_CONTROL_CLASS,
  CredentialKeyCard,
  credentialPlaceholder,
  credentialRowLabel
} from './credential-key-ui'
import { useEnvCredentials } from './env-credentials'
import { asText } from './helpers'
import { SectionHeading, SettingsContent, SettingsSkeleton } from './primitives'
import { SettingsProfileScope, useSettingsOwner } from './profile-scope'
import { SettingsCard } from './settings-card'
import { SettingsSubviewTabs } from './settings-subview-tabs'
import { useDeepLinkHighlight } from './use-deep-link-highlight'

// Sub-views surfaced as sidebar subnav under Tools & Keys (see settings/index.tsx).
export const KEYS_VIEWS = ['tools', 'settings', 'custom'] as const

export type KeysView = (typeof KEYS_VIEWS)[number]

// Providers live on their own page; messaging-platform credentials live on the
// dedicated Messaging page (and are hidden here via `channel_managed`). This
// view covers tool API keys plus server/setting env vars (API server, webhook,
// gateway), which fold into the Settings subnav.

// Backend categories that surface under each subnav. Platform credentials use the
// `messaging` category but are flagged ``channel_managed`` and configured on
// the Messaging page; only gateway-wide ``messaging`` rows (e.g. GATEWAY_PROXY)
// appear here alongside ``setting``. ``custom`` rows are arbitrary on-disk .env
// keys the backend synthesises (GET /api/env emits them with no catalog entry).
const VIEW_CATEGORIES: Record<KeysView, readonly string[]> = {
  custom: ['custom'],
  settings: ['setting', 'messaging'],
  tools: ['tool']
}

const credentialElementId = (key: string) => `credential-key-${key}`

const customKeyInputId = 'settings-custom-key-name'
const customKeyFeedbackId = 'settings-custom-key-feedback'

// Mirror of the backend env-name guard (hermes_cli/config.py `_ENV_VAR_NAME_RE`).
// The server also keeps a name denylist; the client validates the shape only —
// a denylisted name simply surfaces the server's rejection on save.
const ENV_VAR_NAME_RE = /^[A-Za-z_][A-Za-z0-9_]*$/

// Add-a-key row for the Custom sub-view: register an arbitrary env-var name,
// which drops a pending row into the list (via addKey) ready for its value to
// be typed and saved through the normal credential save path. It renders even
// with zero custom entries — it is the only way to create the first one.
function CustomKeyAddForm({ addKey, existing }: { addKey: (key: string) => void; existing: Set<string> }) {
  const { t } = useI18n()
  const copy = t.settings.keys
  const [newKey, setNewKey] = useState('')
  // Spelled exactly as typed: env names are case-sensitive on POSIX, so a tool
  // reading `serviceToken` gets nothing from `SERVICETOKEN`.
  const trimmed = newKey.trim()
  const nameValid = ENV_VAR_NAME_RE.test(trimmed)
  const showInvalid = trimmed.length > 0 && !nameValid
  // A name that already exists (in this or any other category) can't be added,
  // nor one differing only in case: Windows folds env names to one variable.
  // Without a reason on screen the disabled Add button is a dead end, so this
  // state gets its own message. Mutually exclusive with `showInvalid`.
  const folded = trimmed.toUpperCase()
  const showConflict = nameValid && [...existing].some(key => key.toUpperCase() === folded)
  const feedback = showInvalid ? copy.invalidKeyName : showConflict ? copy.customKeyExists : null
  const canAdd = nameValid && !showConflict

  const handleAdd = () => {
    if (!canAdd) {
      return
    }

    addKey(trimmed)
    setNewKey('')
  }

  return (
    <div className="mt-3 rounded-lg border border-dashed border-(--ui-stroke-tertiary) p-4">
      <p className="mb-2 text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
        {copy.addCustomKey}
      </p>
      {/* The label names the FIELD and is the accessible name too — the action
          lives in the caption above, so visible text and accessible name agree
          (WCAG 2.5.3 Label in Name) instead of an aria-label overriding it. */}
      <Field htmlFor={customKeyInputId} label={copy.customKeyName}>
        <div className="flex items-start gap-2">
          <div className="min-w-0 flex-1">
            <Input
              aria-describedby={feedback ? customKeyFeedbackId : undefined}
              aria-invalid={feedback ? true : undefined}
              autoCapitalize="off"
              autoComplete="off"
              className={CREDENTIAL_CONTROL_CLASS}
              id={customKeyInputId}
              onChange={e => setNewKey(e.target.value)}
              onKeyDown={e => {
                // Ignore the Enter that confirms an IME composition candidate.
                if (isSubmitEnter(e)) {
                  e.preventDefault()
                  handleAdd()
                }
              }}
              placeholder={copy.customKeyNamePlaceholder}
              spellCheck={false}
              value={newKey}
            />
            {feedback && (
              <div id={customKeyFeedbackId}>
                <FieldHint error>{feedback}</FieldHint>
              </div>
            )}
          </div>
          <Button className="h-8" disabled={!canAdd} onClick={handleAdd} size="sm">
            <Plus />
            {copy.add}
          </Button>
        </div>
      </Field>
    </div>
  )
}

export function KeysSettings({ view, groupBy, onViewChange }: KeysSettingsProps) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  // Shared settings "Applies to" scope: fetch + edit the selected profile's
  // env store instead of the active one (undefined → active, the default
  // path — request-shaped so the API helpers never see a primary-targeting
  // null).
  const scopeProfile = useStore($settingsRequestProfile)
  const { addKey, isListed, isStored, rowProps, vars } = useEnvCredentials(scopeProfile)
  const [openKey, setOpenKey] = useState<null | string>(null)
  // A pinned owner (an `agentProfile` deep link) retargets the page without moving `scopeProfile`.
  const owner = useSettingsOwner()
  const ownerKey = owner ? `${owner.connectionId ?? ''}/${owner.profile}` : ''

  useEffect(() => {
    setOpenKey(null)
  }, [ownerKey, scopeProfile, view])

  const entries = useMemo(() => {
    if (!vars) {
      return []
    }

    const cats = VIEW_CATEGORIES[view]

    return Object.entries(vars)
      .filter(
        ([key, info]) =>
          !info.channel_managed &&
          cats.includes(asText(info.category)) &&
          isListed(key)
      )
      .sort(([a], [b]) => a.localeCompare(b))
  }, [isListed, vars, view])

  const renderableKeys = useMemo(() => new Set(entries.map(([key]) => key)), [entries])

  // Names the add-key form must refuse: anything currently in the list,
  // including pending rows added this session (they live in `vars`).
  const existingKeys = useMemo(
    () =>
      new Set(
        Object.keys(vars ?? {}).filter(isListed)
      ),
    [isListed, vars]
  )

  const resolveDeepLink = useCallback((key: string) => {
    setOpenKey(key)
  }, [])

  const deepLinkReady = useCallback((key: string) => renderableKeys.has(key), [renderableKeys])

  // Deep link from ⌘K / Capabilities env-var rows (?tab=keys&key=<ENV_KEY>):
  // scroll the credential card into view, flash it, and expand it. Only
  // consume keys rendered by this sub-view so a stale Tools/Settings pairing
  // cannot keep trying to mount a target this pane never shows.
  useDeepLinkHighlight({
    elementId: credentialElementId,
    onResolve: resolveDeepLink,
    param: 'key',
    ready: deepLinkReady
  })

  if (!vars) {
    return <SettingsSkeleton sections={[{ rows: 5 }]} />
  }

  const renderCard = (rows: [string, EnvVarInfo][]) => (
    <SettingsCard classicClassName="grid gap-2" className="credential-keys-card">
      {rows.map(([key, info]) => {
        const label = credentialRowLabel(key, info)

        return (
          <div
            className={cn('scroll-mt-6', !redesign && 'rounded-[6px]')}
            id={credentialElementId(key)}
            key={key}
          >
            <CredentialKeyCard
              expanded={openKey === key}
              info={info}
              label={label}
              onExpand={() => setOpenKey(key)}
              onToggle={() => setOpenKey(prev => (prev === key ? null : key))}
              placeholder={credentialPlaceholder(key, info, label)}
              rowProps={rowProps}
              stored={isStored(key)}
              varKey={key}
            />
          </div>
        )
      })}
    </SettingsCard>
  )

  return (
    <SettingsContent>
      <SettingsProfileScope className="mb-5" />
      {onViewChange && (
        // The redesign hides the sidebar sub-nav, so the page carries its own sub-view switcher
        // (renders nothing in classic, whose sidebar lists Tools / Settings / Custom).
        <SettingsSubviewTabs
          className="mb-4"
          label={t.settings.nav.apiKeys}
          onChange={onViewChange}
          tabs={[
            { id: 'tools', label: t.settings.nav.keysTools },
            { id: 'settings', label: t.settings.nav.keysSettings },
            { id: 'custom', label: t.settings.nav.keysCustom }
          ]}
          value={view}
        />
      )}
      {view === 'custom' && (
        <>
          <SectionHeading icon={KeyRound} title={t.settings.keys.customTitle} />
          <p className="-mt-1 mb-3 text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
            {t.settings.keys.customHint}
          </p>
        </>
      )}
      {entries.length > 0 ? (
        groupBy ? (
          groupEntries(entries, groupBy).map(([group, rows]) => (
            <section className="credential-keys-group" key={group}>
              <h4>{group}</h4>
              {renderCard(rows)}
            </section>
          ))
        ) : (
          renderCard(entries)
        )
      ) : redesign ? (
        <EmptyState title={t.settings.keys.empty} />
      ) : (
        <div className="rounded-lg border border-dashed border-(--ui-stroke-tertiary) px-4 py-8 text-center text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
          {t.settings.keys.empty}
        </div>
      )}
      {view === 'custom' && <CustomKeyAddForm addKey={addKey} existing={existingKeys} />}
    </SettingsContent>
  )
}

interface KeysSettingsProps {
  view: KeysView
  /** Switches the sub-view from the page itself (the redesign's in-page tabs). */
  onViewChange?: (view: KeysView) => void
  /** Group the keys under labelled cards, lowest `order` first (Tools › Advanced, 895:23456). */
  groupBy?: (info: EnvVarInfo) => KeyGroup
}

export interface KeyGroup {
  label: string
  order: number
}

function groupEntries(entries: [string, EnvVarInfo][], groupBy: (info: EnvVarInfo) => KeyGroup) {
  const groups = new Map<string, { order: number; rows: [string, EnvVarInfo][] }>()

  for (const entry of entries) {
    const { label, order } = groupBy(entry[1])
    const group = groups.get(label) ?? { order, rows: [] }
    group.rows.push(entry)
    groups.set(label, group)
  }

  return [...groups].sort(([, a], [, b]) => a.order - b.order).map(([label, { rows }]) => [label, rows] as const)
}
