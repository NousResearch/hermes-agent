import { useStore } from '@nanostores/react'
import { createContext, type KeyboardEvent, useContext, useEffect, useMemo, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { AgentOrb } from '@/components/ui/agent-orb'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useI18n } from '@/i18n'
import { activeOptionId, useActiveOption } from '@/lib/active-option'
import { ChevronDown, Search } from '@/lib/icons'
import { isImeComposing } from '@/lib/ime'
import { cn } from '@/lib/utils'
import { useLoginOwnerName } from '@/store/connection-names'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $profiles, normalizeProfileKey, profileLabel, refreshProfiles } from '@/store/profile'
import { $connection } from '@/store/session'
import {
  $settingsScopeEditsNonDefault,
  $settingsScopeOverride,
  $settingsScopeProfile,
  setSettingsScope
} from '@/store/settings-scope'
import type { ProfileInfo } from '@/types/hermes'

export interface SettingsOwner {
  connectionId?: string
  profile: string
}

/** An embedded agent editor cannot retarget its controls through the global scope chip. */
export const SettingsOwnerContext = createContext<SettingsOwner | undefined>(undefined)
export const useSettingsOwner = () => useContext(SettingsOwnerContext)

/** An agent whose settings are open while another machine's gateway is the active one: pages that
 *  reach only the active machine's agents (the Capabilities library) are not a way out for it. */
export const settingsOwnerElsewhere = (owner: SettingsOwner | undefined): boolean =>
  Boolean(owner?.connectionId) && owner?.connectionId !== (activeGatewayConnectionId() ?? 'local')

/** The scope a settings control's requests carry: an embedded agent page's owner pins its
 *  connection and profile; otherwise the profile the page was asked to edit (unset → active). */
export function useSettingsRequestScope<T extends null | string | undefined>(requested: T): SettingsOwner | T {
  return useSettingsOwner() ?? requested
}

/** `useSettingsRequestScope` for a page that saves keys, sign-ins or endpoints: the machine is pinned next to the
 *  agent. An agent name alone follows the window, so a key typed for "Hermes" here would save on the machine the
 *  window moved to, which has a "Hermes" too. The value changes with either half; key drafts by it. */
export function useCredentialScope(requested: string | undefined): SettingsOwner | string | undefined {
  const owner = useSettingsOwner()
  const { connectionId, profile: ambient } = useStore($apiRequestScope)
  const profile = requested ?? ambient

  return useMemo(
    () => owner ?? (connectionId && profile ? { connectionId, profile } : requested),
    [connectionId, owner, profile, requested]
  )
}

/** The profile name a settings request scope edits. */
export function settingsScopeProfile<T extends null | string | undefined>(scope: SettingsOwner | T): string | T {
  return typeof scope === 'object' && scope ? scope.profile : (scope as T)
}

// Settings-chip label: the Bot Mode title the Bots roster shows when set
// (ui_meta['hermes-bots'].title), else the app-wide profileLabel
// (display_name → slug). Scoped to this selector on purpose — the profile
// rail and Profiles page keep naming profiles by display_name.
export function settingsScopeLabel(profile: Pick<ProfileInfo, 'bot_title' | 'display_name' | 'name'>): string {
  return (profile.bot_title ?? '').trim() || profileLabel(profile)
}

// One chip per profile; every chip is a concrete profile whose config the page edits.
export function ScopeChip({
  active,
  connectionId,
  label,
  onSelect,
  profileName
}: {
  active: boolean
  connectionId?: null | string
  label: string
  onSelect: () => void
  profileName?: string
}) {
  return (
    <button
      aria-pressed={active}
      className={cn(
        'inline-flex items-center gap-2 rounded-full border px-3 py-1 text-[length:var(--conversation-caption-font-size)] transition',
        active
          ? 'border-(--ui-stroke-secondary) bg-(--ui-bg-tertiary) text-(--ui-text-primary)'
          : 'border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover)'
      )}
      data-slot="scope-chip"
      onClick={onSelect}
      type="button"
    >
      {profileName ? <AgentOrb connectionId={connectionId} profile={profileName} size={18} /> : null}
      <span className="truncate">{label}</span>
    </button>
  )
}

const INLINE_SCOPE_LIMIT = 4
const OVERFLOW_SCOPE_LIMIT = 12
const OVERFLOW_INLINE_COUNT = 3

function AgentScopeSearchList({
  badgeForProfile,
  connectionId,
  listboxLabel,
  onSelect,
  placeholder,
  profiles,
  selected
}: {
  badgeForProfile?: (profileName: string) => string | undefined
  connectionId?: null | string
  listboxLabel: string
  onSelect: (name: string) => void
  placeholder: string
  profiles: readonly ProfileInfo[]
  selected: string
}) {
  const [query, setQuery] = useState('')
  const [highlighted, setHighlighted] = useState(0)
  const needle = query.trim().toLowerCase()
  const filtered = useMemo(
    () =>
      needle
        ? profiles.filter(profile => {
            const label = settingsScopeLabel(profile).toLowerCase()

            return label.includes(needle) || profile.name.toLowerCase().includes(needle)
          })
        : profiles,
    [needle, profiles]
  )
  const activeIndex = filtered.length > 0 ? Math.min(highlighted, filtered.length - 1) : -1

  const { fieldProps, listId } = useActiveOption(true, filtered[activeIndex]?.name)

  function handleKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    // The arrows and Enter of an IME composition belong to its candidate list.
    if (!filtered.length || isImeComposing(event)) {
      return
    }

    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setHighlighted(index => (index + 1) % filtered.length)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setHighlighted(index => (index - 1 + filtered.length) % filtered.length)
    } else if (event.key === 'Enter' && activeIndex >= 0) {
      event.preventDefault()
      onSelect(filtered[activeIndex].name)
    }
  }

  return (
    <div className="portal-scope-popover" data-slot="scope-agent-list">
      <div className="portal-scope-search">
        <Search aria-hidden className="size-3.5 shrink-0 text-(--ui-text-tertiary)" />
        <input
          {...fieldProps}
          aria-expanded
          aria-label={placeholder}
          autoFocus
          className="portal-scope-search-input"
          onChange={event => {
            setQuery(event.target.value)
            setHighlighted(0)
          }}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          role="combobox"
          type="text"
          value={query}
        />
      </div>
      <div aria-label={listboxLabel} className="portal-scope-options" id={listId} role="listbox">
        {filtered.length === 0 ? (
          <p className="portal-scope-empty">No matching agents</p>
        ) : (
          filtered.map((profile, index) => {
            const isActive = normalizeProfileKey(profile.name) === selected
            const badge = badgeForProfile?.(profile.name)

            return (
              <button
                aria-selected={isActive}
                className="portal-scope-option"
                data-active={isActive ? 'true' : undefined}
                data-highlighted={index === activeIndex ? 'true' : undefined}
                id={activeOptionId(listId, profile.name)}
                key={profile.name}
                onClick={() => onSelect(profile.name)}
                onMouseEnter={() => setHighlighted(index)}
                role="option"
                type="button"
              >
                <AgentOrb connectionId={connectionId} profile={profile.name} size={18} />
                <span className="min-w-0 flex-1 truncate">{settingsScopeLabel(profile)}</span>
                {badge ? <span className="portal-scope-badge">{badge}</span> : null}
              </button>
            )
          })
        )}
      </div>
    </div>
  )
}

function OverflowAgentPicker({
  badgeForProfile,
  connectionId,
  listboxLabel,
  profiles,
  selected
}: {
  badgeForProfile?: (profileName: string) => string | undefined
  connectionId?: null | string
  listboxLabel: string
  profiles: readonly ProfileInfo[]
  selected: string
}) {
  const [open, setOpen] = useState(false)
  const inline = profiles.slice(0, OVERFLOW_INLINE_COUNT)
  const overflow = profiles.slice(OVERFLOW_INLINE_COUNT)
  const selectedOverflow = overflow.find(profile => normalizeProfileKey(profile.name) === selected)
  const remainingCount = selectedOverflow ? Math.max(overflow.length - 1, 0) : overflow.length

  return (
    <div className="flex flex-wrap items-center gap-1.5" data-scope-mode="overflow">
      {inline.map(profile => (
        <ScopeChip
          active={normalizeProfileKey(profile.name) === selected}
          connectionId={connectionId}
          key={profile.name}
          label={settingsScopeLabel(profile)}
          onSelect={() => setSettingsScope(profile.name)}
          profileName={profile.name}
        />
      ))}
      <Popover onOpenChange={setOpen} open={open}>
        <PopoverTrigger asChild>
          <button
            aria-expanded={open}
            className={cn(
              'inline-flex items-center gap-2 rounded-full border px-3 py-1 text-[length:var(--conversation-caption-font-size)] transition',
              selectedOverflow
                ? 'border-(--ui-stroke-secondary) bg-(--ui-bg-tertiary) text-(--ui-text-primary)'
                : 'border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover)'
            )}
            data-active={selectedOverflow ? 'true' : undefined}
            data-scope-overflow="true"
            data-slot="scope-chip"
            type="button"
          >
            {selectedOverflow ? (
              <>
                <AgentOrb connectionId={connectionId} profile={selectedOverflow.name} size={18} />
                <span className="truncate">
                  {remainingCount > 0
                    ? `${settingsScopeLabel(selectedOverflow)} (+${remainingCount})`
                    : settingsScopeLabel(selectedOverflow)}
                </span>
              </>
            ) : (
              <span>{`+${overflow.length} more`}</span>
            )}
            <ChevronDown aria-hidden className="size-3.5 shrink-0 opacity-70" />
          </button>
        </PopoverTrigger>
        <PopoverContent align="start" className="w-72 p-0">
          <AgentScopeSearchList
            badgeForProfile={badgeForProfile}
            connectionId={connectionId}
            listboxLabel={listboxLabel}
            onSelect={name => {
              setSettingsScope(name)
              setOpen(false)
            }}
            placeholder={`Search ${overflow.length} agents…`}
            profiles={overflow}
            selected={selected}
          />
        </PopoverContent>
      </Popover>
    </div>
  )
}

function ComboboxAgentPicker({
  badgeForProfile,
  connectionId,
  listboxLabel,
  profiles,
  selected,
  selectedName,
  selectedProfileName
}: {
  badgeForProfile?: (profileName: string) => string | undefined
  connectionId?: null | string
  listboxLabel: string
  profiles: readonly ProfileInfo[]
  selected: string
  selectedName: string
  selectedProfileName: string
}) {
  const [open, setOpen] = useState(false)

  return (
    <div data-scope-mode="combobox">
      <Popover onOpenChange={setOpen} open={open}>
        <PopoverTrigger asChild>
          <button
            aria-expanded={open}
            className="portal-scope-combobox-trigger"
            data-slot="scope-combobox-trigger"
            type="button"
          >
            <AgentOrb connectionId={connectionId} profile={selectedProfileName} size={18} />
            <span className="min-w-0 flex-1 truncate text-left">{selectedName}</span>
            <span className="portal-scope-combobox-count">{`${profiles.length} agents`}</span>
            <ChevronDown aria-hidden className="size-3.5 shrink-0 opacity-70" />
          </button>
        </PopoverTrigger>
        <PopoverContent align="start" className="w-80 p-0">
          <AgentScopeSearchList
            badgeForProfile={badgeForProfile}
            connectionId={connectionId}
            listboxLabel={listboxLabel}
            onSelect={name => {
              setSettingsScope(name)
              setOpen(false)
            }}
            placeholder={`Search ${profiles.length} agents…`}
            profiles={profiles}
            selected={selected}
          />
        </PopoverContent>
      </Popover>
    </div>
  )
}

/** Shared "Applies to" profile selector for the config-backed settings pages
 *  (Model, Workspace, Safety, Memory & Context, Voice, Tools & Keys), Custom
 *  Endpoints, and the Messaging overlay. Backed by one nanostore
 *  ($settingsScopeOverride) so the selection persists across pages. Hidden with
 *  fewer than two profiles, so single-profile users never see it and every
 *  request keeps its unscoped default shape. */
export function SettingsProfileScope({
  badgeForProfile,
  className
}: {
  badgeForProfile?: (profileName: string) => string | undefined
  className?: string
}) {
  const owner = useSettingsOwner()
  const shownConnectionId = useStore($connection)?.connectionId ?? null
  // Saves go where the request scope points, so the page names that machine and no other.
  const activeConnectionId = useStore($apiRequestScope).connectionId ?? shownConnectionId
  const { t } = useI18n()
  const scope = t.settings.profileScope
  const override = useStore($settingsScopeOverride)
  const selected = useStore($settingsScopeProfile)
  const editingNonDefault = useStore($settingsScopeEditsNonDefault)
  const profiles = useStore($profiles)
  // The note names the edit target with the same presentation label as its
  // chip (Bot title → display_name → slug); the slug alone can name a bot the
  // user has never seen called that.
  const selectedLabel = profiles.find(profile => normalizeProfileKey(profile.name) === selected)
  const selectedName = selectedLabel ? settingsScopeLabel(selectedLabel) : selected
  const selectedProfileName = selectedLabel?.name ?? selected
  const severalMachines = useSeveralMachines()
  const qualifiedName = useLoginOwnerName(activeConnectionId, selected)

  // Refresh lazily so a profile created elsewhere shows up; the cached list
  // paints immediately. Best-effort — a failure keeps the cached roster.
  useEffect(() => {
    if (!owner) {
      void refreshProfiles().catch(() => undefined)
    }
  }, [owner])

  if (owner) {
    return null
  }

  if (profiles.length < 2) {
    return severalMachines ? (
      <SettingsTargetNote className={className} connectionId={activeConnectionId} profile={selected} />
    ) : null
  }

  return (
    <div className={cn('grid gap-2', className)} data-slot="settings-profile-scope">
      <div className="text-[length:var(--conversation-caption-font-size)] font-medium text-(--ui-text-secondary)">
        {scope.appliesTo}
      </div>
      {profiles.length <= INLINE_SCOPE_LIMIT ? (
        <div className="flex flex-wrap gap-1.5" data-scope-mode="inline">
          {profiles.map(profile => (
            <ScopeChip
              active={normalizeProfileKey(profile.name) === selected}
              connectionId={activeConnectionId}
              key={profile.name}
              label={settingsScopeLabel(profile)}
              onSelect={() => setSettingsScope(profile.name)}
              profileName={profile.name}
            />
          ))}
        </div>
      ) : profiles.length <= OVERFLOW_SCOPE_LIMIT ? (
        <OverflowAgentPicker
          badgeForProfile={badgeForProfile}
          connectionId={activeConnectionId}
          listboxLabel={scope.appliesTo}
          profiles={profiles}
          selected={selected}
        />
      ) : (
        <ComboboxAgentPicker
          badgeForProfile={badgeForProfile}
          connectionId={activeConnectionId}
          listboxLabel={scope.appliesTo}
          profiles={profiles}
          selected={selected}
          selectedName={selectedName}
          selectedProfileName={selectedProfileName}
        />
      )}
      {/* Note truth table (override × non-default target, per the store's
          $settingsScopeEditsNonDefault): non-default target → loud accented
          note whether or not an override is set (the bot-active misdirect);
          explicit override onto the default → quiet tertiary note; following
          the active DEFAULT profile → no note, unless several machines are
          saved: each has its own default, so the note names the machine too. */}
      {override !== null || editingNonDefault || severalMachines ? (
        <p
          className={cn(
            'text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height)',
            editingNonDefault ? 'font-medium text-(--ui-accent)' : 'text-(--ui-text-tertiary)'
          )}
          data-scope-loud={editingNonDefault ? 'true' : undefined}
          role="status"
        >
          {scope.editsProfile((severalMachines && qualifiedName) || selectedName)}
        </p>
      ) : null}
    </div>
  )
}

const useSeveralMachines = () => (useStore($connectionsRegistry)?.connections.length ?? 0) > 1

/** "Changes on this page apply to research (Studio)", for a page that is pinned to one agent and draws no
 *  selector. Nothing when there is only one agent it could be. */
export function SettingsTargetNote({
  className,
  connectionId,
  profile
}: {
  className?: string
  connectionId: null | string | undefined
  profile: string
}) {
  const { t } = useI18n()
  const severalMachines = useSeveralMachines()
  const profiles = useStore($profiles)
  const qualifiedName = useLoginOwnerName(connectionId, profile)
  const listed = profiles.find(candidate => normalizeProfileKey(candidate.name) === normalizeProfileKey(profile))
  const listedName = profiles.length > 1 ? (listed ? settingsScopeLabel(listed) : profile) : null
  const name = severalMachines ? qualifiedName : listedName

  return name ? (
    <p
      className={cn(
        'text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)',
        className
      )}
      data-slot="settings-target"
      role="status"
    >
      {t.settings.profileScope.editsProfile(name)}
    </p>
  ) : null
}

/** The "Applies to" row a destructive confirm carries, naming the profile the action lands in with
 *  its chip label: an agent page's owner, else the Settings scope. */
export function useScopeConfirmDetails(): { label: string; value: string }[] {
  const { t } = useI18n()
  const owner = useSettingsOwner()
  const selected = useStore($settingsScopeProfile)
  const profiles = useStore($profiles)
  const key = owner ? normalizeProfileKey(owner.profile) : selected
  // $profiles is this window's roster; an agent page's owner may live on another machine.
  const profile = owner ? undefined : profiles.find(candidate => normalizeProfileKey(candidate.name) === key)

  return [{ label: t.settings.profileScope.appliesTo, value: profile ? settingsScopeLabel(profile) : key }]
}
