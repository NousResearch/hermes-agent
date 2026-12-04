import { useStore } from '@nanostores/react'
import { Fragment, useContext, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { Kbd, KbdCombo } from '@/components/ui/kbd'
import { SearchField } from '@/components/ui/search-field'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import {
  $offeredKeybindActions,
  KEYBIND_CATEGORIES,
  KEYBIND_PANEL_ACTION,
  KEYBIND_READONLY,
  type KeybindActionMeta,
  type KeybindReadonly
} from '@/lib/keybinds/actions'
import { formatCombo } from '@/lib/keybinds/combo'
import { arraysEqual } from '@/lib/storage'
import {
  $bindings,
  $capture,
  beginCapture,
  bindingsFor,
  clearBinding,
  conflictsFor,
  endCapture,
  resetAllBindings,
  resetBinding
} from '@/store/keybinds'
import { usePortalShell } from '@/store/shell-variant'

import { HudModifierSettings } from './hud-modifier-settings'
import { SettingsBreadcrumbContext, SettingsContent } from './primitives'
import { ScreenshotSettings } from './screenshot-settings'
import { SettingsCard, SettingsDisclosure, SettingsFooter, SettingsGroup, SettingsOverview } from './settings-card'
import { forHost, useSettingsPagesCopy } from './settings-pages-copy'
import { useSettingDeepLink } from './use-setting-deep-link'

interface KeybindSettingsProps {
  subpage?: string
}

export function KeybindSettings({ subpage }: KeybindSettingsProps = {}) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  useSettingDeepLink('keybinds', page => subpage === undefined || page === subpage)

  if (subpage === 'hud-gesture') {
    return (
      <SettingsContent>
        {redesign ? (
          <SettingsOverview>
            <SettingsGroup title={t.settings.subpages.hudGesture}>
              <SettingsCard>
                <HudModifierSettings />
              </SettingsCard>
            </SettingsGroup>
          </SettingsOverview>
        ) : (
          <HudModifierSettings />
        )}
      </SettingsContent>
    )
  }

  if (subpage === 'screen-capture') {
    return (
      <SettingsContent>
        {redesign ? (
          <SettingsOverview>
            <SettingsGroup title={t.settings.subpages.screenCapture}>
              <SettingsCard>
                <ScreenshotSettings />
              </SettingsCard>
            </SettingsGroup>
          </SettingsOverview>
        ) : (
          <ScreenshotSettings />
        )}
      </SettingsContent>
    )
  }

  return <ShortcutSettings includeScreenshot={subpage === undefined} />
}

function ShortcutSettings({ includeScreenshot }: { includeScreenshot: boolean }) {
  const { t } = useI18n()
  const pages = useSettingsPagesCopy()
  const redesign = usePortalShell()
  const hasBreadcrumb = useContext(SettingsBreadcrumbContext)
  const bindings = useStore($bindings)
  const k = t.keybinds
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(new Set())
  // Live list: follows contributed actions and availability (e.g. a shell flip).
  const allActions = useStore($offeredKeybindActions)
  const primaryActions = redesign ? allActions.filter(action => action.id === 'nav.commandPalette') : []
  const actionList = allActions.filter(action => !primaryActions.includes(action))
  const [query, setQuery] = useState('')

  const openCombo = bindings[KEYBIND_PANEL_ACTION]?.[0]

  const toggleCategory = (category: string) =>
    setCollapsed(prev => {
      const next = new Set(prev)

      if (next.has(category)) {
        next.delete(category)
      } else {
        next.add(category)
      }

      return next
    })

  // Filter actions and readonly shortcuts by label match against the query.
  // When searching, categories auto-expand (collapsed state is ignored).
  const isSearching = query.trim().length > 0

  const filteredActions = useMemo(() => {
    if (!isSearching) {
      return null
    }

    const lower = query.toLowerCase()

    return actionList.filter(action => {
      if (action.id === KEYBIND_PANEL_ACTION) {
        return false
      }

      const label = k.actions[action.id] ?? action.id

      return label.toLowerCase().includes(lower) || action.id.includes(lower)
    })
  }, [actionList, isSearching, query, k.actions])

  const filteredReadonly = useMemo(() => {
    if (!isSearching) {
      return null
    }

    const lower = query.toLowerCase()

    return KEYBIND_READONLY.filter(shortcut => {
      const label = k.actions[shortcut.id] ?? shortcut.id

      return label.toLowerCase().includes(lower) || shortcut.id.includes(lower)
    })
  }, [isSearching, query, k.actions])

  return (
    <SettingsContent>
      <SettingsOverview>
        <div className="flex items-center justify-between gap-3 pb-3">
          <div className="min-w-0">
            {!hasBreadcrumb && <h2 className="text-sm font-semibold text-foreground">{k.title}</h2>}
            <p className="mt-0.5 text-[0.72rem] text-muted-foreground" data-slot="page-description">
              {redesign ? forHost(pages.hostIntro.keybinds) : k.subtitle(openCombo ? formatCombo(openCombo) : '')}
            </p>
          </div>
          {!redesign && (
            <button
              className="flex shrink-0 items-center gap-1 rounded-md text-[0.72rem] text-muted-foreground hover:text-foreground"
              onClick={resetAllBindings}
              type="button"
            >
              <Codicon name="discard" size="0.8125rem" />
              {k.resetAll}
            </button>
          )}
        </div>

        {!redesign &&
          includeScreenshot &&
          (!isSearching || t.settings.screenshot.enabledTitle.toLowerCase().includes(query.toLowerCase())) && (
            <ScreenshotSettings />
          )}

        <SettingsGroup meta={forHost(pages.savedHere)} title={pages.keybinds.bindings}>
          {primaryActions.length > 0 && (
            <SettingsCard className="global-shortcut-primary">
              {primaryActions.map(action => (
                <KeybindRow action={action} key={action.id} />
              ))}
            </SettingsCard>
          )}
          <SettingsDisclosure
            count={actionList.length}
            description={redesign ? pages.keybinds.allDesc : undefined}
            title={redesign ? pages.keybinds.all : k.title}
          >
            <div className="pb-3">
              <SearchField
                aria-label={k.search}
                containerClassName="w-full"
                escapeClears
                onChange={setQuery}
                placeholder={k.search}
                value={query}
              />
            </div>

            {isSearching ? (
              <div className="px-2 py-1.5">
                {filteredActions?.length === 0 && filteredReadonly?.length === 0 ? (
                  <p className="px-2.5 py-4 text-center text-[0.82rem] text-muted-foreground">—</p>
                ) : (
                  <>
                    {filteredActions?.map(action => (
                      <KeybindRow action={action} key={action.id} />
                    ))}
                    {filteredReadonly?.map(shortcut => (
                      <ReadonlyRow key={shortcut.id} shortcut={shortcut} />
                    ))}
                  </>
                )}
              </div>
            ) : (
              <div className="px-2 py-1.5">
                {KEYBIND_CATEGORIES.map(category => {
                  const actions = actionList.filter(
                    action => action.category === category && action.id !== KEYBIND_PANEL_ACTION
                  )

                  const readonly = KEYBIND_READONLY.filter(shortcut => shortcut.category === category)

                  if (actions.length === 0 && readonly.length === 0) {
                    return null
                  }

                  const sectionOpen = !collapsed.has(category)

                  return (
                    <section key={category}>
                      <CategoryHeader
                        label={k.categories[category] ?? category}
                        onToggle={() => toggleCategory(category)}
                        open={sectionOpen}
                      />
                      {sectionOpen && actions.map(action => <KeybindRow action={action} key={action.id} />)}
                      {sectionOpen && readonly.map(shortcut => <ReadonlyRow key={shortcut.id} shortcut={shortcut} />)}
                    </section>
                  )
                })}
              </div>
            )}
          </SettingsDisclosure>
        </SettingsGroup>
        {/* The desktop gestures Figma does not draw (HUD, screenshot) fold under Advanced so the page
            is one destination; classic keeps them as their own subpages. */}
        {/* Both gestures need the desktop bridge; a browser tab has neither, so no empty Advanced. */}
        {redesign && (window.hermesDesktop?.hudModifier || window.hermesDesktop?.screenshot) && (
          <SettingsDisclosure
            description={`${t.settings.subpages.hudGesture} · ${t.settings.subpages.screenCapture}`}
            title={t.settings.sections.advanced}
          >
            <SettingsCard>
              <HudModifierSettings />
              <ScreenshotSettings />
            </SettingsCard>
          </SettingsDisclosure>
        )}
        {/* Figma 856:4318 puts the reset under the bindings, as a quiet footer link. */}
        {redesign && (
          <SettingsFooter>
            <Button onClick={resetAllBindings} size="inline" variant="textStrong">
              {pages.keybinds.reset}
            </Button>
          </SettingsFooter>
        )}
      </SettingsOverview>
    </SettingsContent>
  )
}

function CategoryHeader({ label, onToggle, open }: { label: string; onToggle: () => void; open: boolean }) {
  return (
    <button
      className="group/kbd-cat flex w-fit min-w-0 items-center gap-1 px-2.5 pb-1 pt-3 text-left leading-none"
      onClick={onToggle}
      type="button"
    >
      <span className="min-w-0 truncate text-[0.64rem] font-semibold uppercase tracking-[0.12em] text-muted-foreground/70">
        {label}
      </span>
      <DisclosureCaret
        className="text-(--ui-text-tertiary) opacity-0 transition group-hover/kbd-cat:opacity-100"
        open={open}
        size="0.6875rem"
      />
    </button>
  )
}

function KeybindRow({ action }: { action: KeybindActionMeta }) {
  const { t } = useI18n()
  const k = t.keybinds
  const bindings = useStore($bindings)
  const capture = useStore($capture)

  // bindingsFor resolves stored overrides for late-registered (contributed)
  // actions too — $bindings only carries built-ins, so a raw lookup would show
  // the default instead of the user's rebinding for a plugin/contrib action.
  const combos = bindingsFor(action.id, bindings)
  const capturing = capture === action.id
  const label = k.actions[action.id] ?? action.label ?? action.id
  const isDefault = arraysEqual(combos, [...action.defaults])

  const conflict = combos
    .flatMap(combo => conflictsFor(action.id, combo).map(other => k.actions[other] ?? other))
    .find(Boolean)

  return (
    <div className="group flex items-center gap-2.5 rounded-lg px-2.5 py-1 transition-colors hover:bg-(--chrome-action-hover)">
      <span className="min-w-0 flex-1 truncate text-[0.82rem] text-foreground/90">{label}</span>

      {conflict && (
        <span className="flex size-4 items-center justify-center text-amber-500/90" title={k.conflictWith(conflict)}>
          <Codicon name="warning" size="0.8125rem" />
        </span>
      )}

      {/* Click the caps to rebind — the on-screen editor does the same thing. */}
      <Tip label={k.rebind}>
        <button
          aria-label={k.rebind}
          className="flex shrink-0 items-center gap-1 rounded-lg"
          onClick={() => (capturing ? endCapture() : beginCapture(action.id))}
          type="button"
        >
          {capturing ? (
            <Kbd variant="capturing">{k.pressKey}</Kbd>
          ) : combos.length > 0 ? (
            combos.map((combo, index) => (
              <Fragment key={combo}>
                {index > 0 && (
                  <span aria-hidden className="px-0.5 text-[0.7rem] text-(--ui-text-tertiary)">
                    /
                  </span>
                )}
                <KbdCombo combo={combo} />
              </Fragment>
            ))
          ) : (
            <Kbd variant="ghost">{k.set}</Kbd>
          )}
        </button>
      </Tip>

      {/* Reset shows once a binding diverges from its default. A shipped chord
          (sidebar mod+b) has no reset, so that same slot clears it instead. */}
      {isDefault ? (
        combos.length > 0 ? (
          <Tip label={k.clear}>
            <Button
              aria-label={k.clear}
              className="shrink-0 text-(--ui-text-tertiary) opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
              onClick={() => clearBinding(action.id)}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="close" size="0.8125rem" />
            </Button>
          </Tip>
        ) : (
          <span aria-hidden className="size-6 shrink-0" />
        )
      ) : (
        <Tip label={k.reset}>
          <Button
            aria-label={k.reset}
            className="shrink-0 text-(--ui-text-tertiary) opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
            onClick={() => resetBinding(action.id)}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="discard" size="0.8125rem" />
          </Button>
        </Tip>
      )}
    </div>
  )
}

// Fixed shortcut: same layout as KeybindRow but the caps aren't interactive and
// the trailing reset slot stays empty (spacer keeps the columns aligned).
function ReadonlyRow({ shortcut }: { shortcut: KeybindReadonly }) {
  const { t } = useI18n()
  const k = t.keybinds
  const label = k.actions[shortcut.id] ?? shortcut.id

  return (
    <div className="flex items-center gap-2.5 rounded-lg px-2.5 py-1">
      <span className="min-w-0 flex-1 truncate text-[0.82rem] text-foreground/75">{label}</span>
      <div className="flex shrink-0 items-center gap-1">
        {shortcut.keys.map((key, index) => (
          <Fragment key={key}>
            {index > 0 && (
              <span aria-hidden className="px-0.5 text-[0.7rem] text-(--ui-text-tertiary)">
                /
              </span>
            )}
            <KbdCombo combo={key} />
          </Fragment>
        ))}
      </div>
      <span aria-hidden className="size-6 shrink-0" />
    </div>
  )
}
