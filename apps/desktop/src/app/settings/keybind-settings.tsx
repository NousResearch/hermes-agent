import { useStore } from '@nanostores/react'
import { Fragment, useContext, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { Kbd, KbdCombo } from '@/components/ui/kbd'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import {
  $offeredKeybindActions,
  KEYBIND_CATEGORIES,
  KEYBIND_PANEL_ACTION,
  KEYBIND_READONLY,
  type KeybindActionMeta,
  type KeybindReadonly,
  readonlyKeybindsFor
} from '@/lib/keybinds/actions'
import { formatCombo } from '@/lib/keybinds/combo'
import { arraysEqual } from '@/lib/storage'
import { $composerSendPrefs } from '@/store/composer-prefs'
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

import { ComposerSendSettings } from './composer-send-settings'
import { HudModifierSettings } from './hud-modifier-settings'
import { SettingsBreadcrumbContext, SettingsContent } from './primitives'
import { ScreenshotSettings } from './screenshot-settings'
import { SettingsCard, SettingsDisclosure, SettingsFooter, SettingsGroup, SettingsOverview } from './settings-card'
import { SETTING_IDS, settingSearchTargets } from './settings-manifest'
import { SettingsPageSearchEmpty, SettingsPageSearchField } from './settings-page-search'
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
  const { locale, t } = useI18n()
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
  // When searching, categories auto-expand (collapsed state is ignored) and
  // every matching row is drawn, so the folded lists never hide a hit.
  const isSearching = query.trim().length > 0
  // The composer rows print different keys per send mode, so the map follows
  // the Send behavior section.
  const sendPrefs = useStore($composerSendPrefs)
  const readonlyRows = useMemo(() => readonlyKeybindsFor(sendPrefs), [sendPrefs])
  const searchState = useShortcutSearch({
    actionList,
    includeScreenshot,
    isSearching,
    locale,
    needle: query.trim().toLowerCase(),
    primaryActions,
    readonlyRows,
    redesign,
    t
  })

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

        <SettingsPageSearchField onChange={setQuery} placeholder={k.search} value={query} />

        {!redesign &&
          includeScreenshot &&
          (!isSearching || searchState.screenshotMatches) && <ScreenshotSettings />}

        {(!isSearching || searchState.shortcutMatches) && (
          <ShortcutBindings
            collapsed={collapsed}
            count={actionList.length}
            description={redesign ? pages.keybinds.allDesc : undefined}
            isSearching={isSearching}
            onToggle={toggleCategory}
            title={redesign ? pages.keybinds.all : k.title}
            visible={searchState.visible}
          />
        )}

        {isSearching && !searchState.pageHasMatches && <SettingsPageSearchEmpty query={query} />}

        {/* Sending is a property of this keyboard, so it folds into the page with the other
            shortcut groups rather than owning a subpage: one destination, and the control that
            changes the composer rows sits above them. */}
        <SettingsDisclosure title={t.settings.subpages.sendBehavior}>
          <ComposerSendSettings />
        </SettingsDisclosure>

        {/* The desktop gestures Figma does not draw (HUD, screenshot) fold under Advanced so the page
            is one destination; classic keeps them as their own subpages. A live query opens the card
            when either gesture matches and clears that forced state once the query is empty. */}
        <GestureAdvanced
          description={`${t.settings.subpages.hudGesture} · ${t.settings.subpages.screenCapture}`}
          hudMatches={searchState.hudMatches}
          isSearching={isSearching}
          screenshotMatches={searchState.screenshotMatches}
          visible={searchState.showAdvanced}
        />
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

interface ShortcutMatch {
  actions: readonly KeybindActionMeta[]
  primary: readonly KeybindActionMeta[]
  readonly: readonly KeybindReadonly[]
  /** True when a row inside the folded All shortcuts list matches. */
  nested: boolean
}

function matchShortcuts(
  actionList: KeybindActionMeta[],
  primaryActions: KeybindActionMeta[],
  labels: Record<string, string>,
  needle: string
): ShortcutMatch {
  const matches = (label: string, id: string) =>
    needle.length === 0 || label.toLowerCase().includes(needle) || id.toLowerCase().includes(needle)
  const actions = actionList.filter(
    action =>
      action.id !== KEYBIND_PANEL_ACTION && matches(labels[action.id] ?? action.label ?? action.id, action.id)
  )
  const primary = primaryActions.filter(action =>
    matches(labels[action.id] ?? action.label ?? action.id, action.id)
  )
  const readonly = KEYBIND_READONLY.filter(shortcut => matches(labels[shortcut.id] ?? shortcut.id, shortcut.id))

  return { actions, nested: actions.length > 0 || readonly.length > 0, primary, readonly }
}

/** The desktop gestures live in the redesign's folded Advanced card, not in
 *  the shortcut lists: match their manifest copy and keywords ("HUD",
 *  "screenshot", "modifier", "tap", …) so a hit there is not dropped. */
function gestureSearchMatches(
  targets: ReturnType<typeof settingSearchTargets>,
  needle: string,
  isSearching: boolean
) {
  const matches = (id: string) => {
    if (!isSearching) {
      return true
    }

    const target = targets.find(row => row.id === id)

    return [target?.label, target?.description, target?.id, ...(target?.keywords ?? [])].some(
      text => typeof text === 'string' && text.toLowerCase().includes(needle)
    )
  }

  return { hud: matches(SETTING_IDS.keybinds.hudModifier), screenshot: matches(SETTING_IDS.keybinds.screenshot) }
}

/** Everything the Keyboard Shortcuts page derives from its live query. */
function useShortcutSearch({
  actionList,
  includeScreenshot,
  isSearching,
  locale,
  needle,
  primaryActions,
  readonlyRows,
  redesign,
  t
}: {
  actionList: KeybindActionMeta[]
  includeScreenshot: boolean
  isSearching: boolean
  locale: string
  needle: string
  primaryActions: KeybindActionMeta[]
  readonlyRows: readonly KeybindReadonly[]
  redesign: boolean
  t: Translations
}) {
  const matched = matchShortcuts(actionList, primaryActions, t.keybinds.actions, needle)
  const gestureTargets = useMemo(
    () => settingSearchTargets(t, redesign, locale).filter(target => target.view === 'keybinds'),
    [locale, redesign, t]
  )
  const gesture = gestureSearchMatches(gestureTargets, needle, isSearching)
  // Both gestures need the desktop bridge; a browser tab has neither, so no empty Advanced.
  const showAdvanced = redesign && Boolean(window.hermesDesktop?.hudModifier || window.hermesDesktop?.screenshot)
  const advancedMatches = showAdvanced && (!isSearching || gesture.hud || gesture.screenshot)
  const shortcutMatches = matched.primary.length > 0 || matched.nested
  const pageHasMatches =
    shortcutMatches || advancedMatches || (includeScreenshot && (!isSearching || gesture.screenshot))

  return {
    hudMatches: gesture.hud,
    pageHasMatches,
    screenshotMatches: gesture.screenshot,
    shortcutMatches,
    showAdvanced,
    visible: isSearching ? matched : { actions: actionList, nested: false, primary: primaryActions, readonly: readonlyRows }
  }
}

function ShortcutBindings({
  collapsed,
  count,
  description,
  isSearching,
  onToggle,
  title,
  visible
}: {
  collapsed: ReadonlySet<string>
  count: number
  description?: string
  isSearching: boolean
  onToggle: (category: string) => void
  title: string
  visible: Pick<ShortcutMatch, 'actions' | 'nested' | 'primary' | 'readonly'>
}) {
  const { t } = useI18n()
  const pages = useSettingsPagesCopy()
  const k = t.keybinds

  return (
    <SettingsGroup meta={forHost(pages.savedHere)} title={pages.keybinds.bindings}>
      {visible.primary.length > 0 && (
        <SettingsCard className="global-shortcut-primary">
          {visible.primary.map(action => (
            <KeybindRow action={action} key={action.id} />
          ))}
        </SettingsCard>
      )}
      <SettingsDisclosure
        count={count}
        description={description}
        open={isSearching && visible.nested ? true : undefined}
        title={title}
      >
        <div className="px-2 py-1.5">
          {KEYBIND_CATEGORIES.map(category => {
            const actions = visible.actions.filter(
              action => action.category === category && action.id !== KEYBIND_PANEL_ACTION
            )
            const readonly = visible.readonly.filter(shortcut => shortcut.category === category)

            if (actions.length === 0 && readonly.length === 0) {
              return null
            }

            const sectionOpen = isSearching || !collapsed.has(category)

            return (
              <section key={category}>
                <CategoryHeader
                  label={k.categories[category] ?? category}
                  onToggle={() => onToggle(category)}
                  open={sectionOpen}
                />
                {sectionOpen && actions.map(action => <KeybindRow action={action} key={action.id} />)}
                {sectionOpen && readonly.map(shortcut => <ReadonlyRow key={shortcut.id} shortcut={shortcut} />)}
              </section>
            )
          })}
        </div>
      </SettingsDisclosure>
    </SettingsGroup>
  )
}

function GestureAdvanced({
  description,
  hudMatches,
  isSearching,
  screenshotMatches,
  visible
}: {
  description: string
  hudMatches: boolean
  isSearching: boolean
  screenshotMatches: boolean
  visible: boolean
}) {
  const { t } = useI18n()

  if (!visible) {
    return null
  }

  return (
    <SettingsDisclosure
      description={description}
      open={isSearching && (hudMatches || screenshotMatches) ? true : undefined}
      title={t.settings.sections.advanced}
    >
      <SettingsCard>
        {(!isSearching || hudMatches) && <HudModifierSettings />}
        {(!isSearching || screenshotMatches) && <ScreenshotSettings />}
      </SettingsCard>
    </SettingsDisclosure>
  )
}

function CategoryHeader({ label, onToggle, open }: { label: string; onToggle?: () => void; open: boolean }) {
  const text = (
    <span className="min-w-0 truncate text-[0.64rem] font-semibold uppercase tracking-[0.12em] text-muted-foreground/70">
      {label}
    </span>
  )

  if (!onToggle) {
    return <div className="flex w-fit min-w-0 items-center gap-1 px-2.5 pb-1 pt-3 leading-none">{text}</div>
  }

  return (
    <button
      className="group/kbd-cat flex w-fit min-w-0 items-center gap-1 px-2.5 pb-1 pt-3 text-left leading-none"
      onClick={onToggle}
      type="button"
    >
      {text}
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
        <span className="flex size-4 items-center justify-center text-ds-warning/90" title={k.conflictWith(conflict)}>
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
                {index > 0 && <span aria-hidden className="px-0.5 text-[0.7rem] text-(--ui-text-tertiary)">/</span>}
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
  const label = k.actions[shortcut.labelKey ?? shortcut.id] ?? shortcut.id

  return (
    <div className="flex items-center gap-2.5 rounded-lg px-2.5 py-1">
      <span className="min-w-0 flex-1 truncate text-[0.82rem] text-foreground/75">{label}</span>
      <div className="flex shrink-0 items-center gap-1">
        {shortcut.keys.map((key, index) => (
          <Fragment key={key}>
            {index > 0 && <span aria-hidden className="px-0.5 text-[0.7rem] text-(--ui-text-tertiary)">/</span>}
            <KbdCombo combo={key} />
          </Fragment>
        ))}
      </div>
      <span aria-hidden className="size-6 shrink-0" />
    </div>
  )
}
