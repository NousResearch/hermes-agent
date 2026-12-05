import { useStore } from '@nanostores/react'
import { Fragment, type KeyboardEvent as ReactKeyboardEvent, useEffect, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { DOCS_URL } from '@/lib/docs'
import { openExternalLink } from '@/lib/external-link'
import { IS_MAC } from '@/lib/keybinds/combo'
import { typeToFocusChar } from '@/lib/keybinds/composer-focus-keys'
import { openCommandPalettePage } from '@/store/command-palette'
import { $activeConnectionId } from '@/store/connections'
import { $globalNavEffectiveWidth, $globalSettingsMenuOpen, globalNavProgress } from '@/store/global-nav'
import { $activeGatewayProfile } from '@/store/profile'

import { agentPageHref } from '../agent-settings/landing'
import { useAgentSettingsEditorCopy } from '../agent-settings/settings-copy'
import { agentSettingsHref } from '../agent-settings/settings-routes'
import { SETTINGS_ROUTE } from '../routes'
import { REDESIGN_SETTINGS_SECTIONS, redesignSettingsLabels } from '../settings/redesign-navigation'
import { redesignNavigationCopy } from '../settings/redesign-navigation-copy'

import { $widthClass } from './breakpoints'
import { useRailMenuCollisionPadding } from './portal-status-menu'

interface PortalSettingsMenuProps {
  active: boolean
}

/**
 * The sidebar foot's Settings popover menu (HADESK-265 §5 / Figma 2663:16689):
 * 240px wide, 4px padding, 32px rows, radius 10, opening to the right of the sidebar bottom-aligned
 * with the Settings row. Houses every Settings section — including Usage and System, which the
 * Command Center's panels moved into — then a divider, then Agent settings and Documentation.
 */
export function PortalSettingsMenu({ active }: PortalSettingsMenuProps) {
  const { locale, t } = useI18n()
  const navigate = useNavigate()
  const { pathname, search } = useLocation()
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact
  const open = useStore($globalSettingsMenuOpen)
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const menuRef = useRef<HTMLDivElement>(null)
  const collisionPadding = useRailMenuCollisionPadding()
  const navCopy = redesignNavigationCopy(locale)
  const labels = redesignSettingsLabels(t, navCopy)
  const editorCopy = useAgentSettingsEditorCopy()

  const currentTab =
    pathname === SETTINGS_ROUTE
      ? (new URLSearchParams(search).get('tab') ?? REDESIGN_SETTINGS_SECTIONS[0])
      : null

  // Providers & Keys is an agent page however it is reached: the menu opens the active agent's.
  const providersActive = currentTab === 'providers' || currentTab === 'agent:providers'

  useEffect(() => {
    $globalSettingsMenuOpen.set(false)
  }, [pathname, search])

  useEffect(() => () => $globalSettingsMenuOpen.set(false), [])
  const setOpen = (next: boolean) => $globalSettingsMenuOpen.set(next)

  const openSearch = (seed?: string) => {
    setOpen(false)
    openCommandPalettePage('settings', seed)
  }

  const onMenuKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const items = [...(menuRef.current?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]') ?? [])]

    if (items.length === 0) {
      return
    }

    const index = items.findIndex(item => item === document.activeElement)

    if (event.key === 'ArrowDown') {
      event.preventDefault()
      items[(index + 1) % items.length]?.focus()
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      items[index <= 0 ? items.length - 1 : index - 1]?.focus()
    } else if (event.key === 'Home') {
      event.preventDefault()
      items[0]?.focus()
    } else if (event.key === 'End') {
      event.preventDefault()
      items[items.length - 1]?.focus()
    } else {
      // Type-to-search: the menu is chrome, not a field, so the first printable
      // key hands over to the palette with that character, exactly like typing
      // on a Settings page.
      const char = typeToFocusChar(event.nativeEvent)

      if (char && char !== ' ') {
        event.preventDefault()
        openSearch(char)
      }
    }
  }

  const trigger = (
    <button
      aria-current={active ? 'page' : undefined}
      aria-expanded={open}
      aria-haspopup="menu"
      aria-label={t.commandCenter.settings}
      className="portal-nav-row"
      data-slot="global-nav-settings"
      type="button"
    >
      <span aria-hidden className="portal-nav-row-icon">
        <Codicon name="settings-gear" />
      </span>
      <span className="portal-nav-row-label">{t.commandCenter.settings}</span>
    </button>
  )

  return (
    <Popover onOpenChange={setOpen} open={open}>
      <Tip disabled={!collapsed} label={t.commandCenter.settings} placement="left-rail">
        <PopoverTrigger asChild>{trigger}</PopoverTrigger>
      </Tip>
      <PopoverContent
        align="end"
        aria-label={t.commandCenter.settings}
        className="portal-rail-popover portal-settings-menu-popover"
        collisionPadding={collisionPadding}
        data-slot="portal-settings-menu"
        side="right"
        sideOffset={0}
        variant="menu"
      >
        <div
          aria-label={t.commandCenter.settings}
          className="portal-settings-menu-list"
          onKeyDown={onMenuKeyDown}
          ref={menuRef}
          role="menu"
        >
          <button
            aria-label={t.settings.search.menuLabel}
            className="portal-settings-menu-item portal-settings-menu-search"
            data-slot="portal-settings-menu-search"
            onClick={() => openSearch()}
            role="menuitem"
            type="button"
          >
            <Codicon aria-hidden name="search" />
            <span className="truncate">{t.settings.search.menuPlaceholder}</span>
            <span aria-hidden className="portal-settings-menu-search-hint">
              {IS_MAC ? '⌘K' : 'Ctrl K'}
            </span>
          </button>
          <div className="portal-settings-menu-divider" role="separator" />
            {REDESIGN_SETTINGS_SECTIONS.map(section => {
              const selected = currentTab === section

              return (
                <Fragment key={section}>
                  <button
                    aria-current={selected ? 'page' : undefined}
                    className="portal-settings-menu-item"
                    data-active={selected || undefined}
                    onClick={() => {
                      setOpen(false)
                      void navigate(`${SETTINGS_ROUTE}?tab=${section}`)
                    }}
                    role="menuitem"
                    type="button"
                  >
                    <span className="truncate">{labels[section]}</span>
                  </button>
                  {section === 'billing' && (
                    <button
                      aria-current={providersActive ? 'page' : undefined}
                      className="portal-settings-menu-item"
                      data-active={providersActive || undefined}
                      onClick={() => {
                        setOpen(false)
                        void navigate(
                          agentSettingsHref(
                            { connectionId: activeConnectionId, profile: activeProfile || 'default' },
                            'providers'
                          )
                        )
                      }}
                      role="menuitem"
                      type="button"
                    >
                      <span className="truncate">{editorCopy.providers}</span>
                    </button>
                  )}
                </Fragment>
              )
            })}
            <div className="portal-settings-menu-divider" role="separator" />
            <button
              className="portal-settings-menu-item"
              onClick={() => {
                setOpen(false)
                void navigate(agentPageHref({ connectionId: activeConnectionId || 'local', profile: activeProfile || 'default' }))
              }}
              role="menuitem"
              type="button"
            >
              <span className="truncate">{navCopy.agentSettings}</span>
            </button>
            <button
              className="portal-settings-menu-item"
              onClick={() => {
                setOpen(false)
                void openExternalLink(DOCS_URL)
              }}
              role="menuitem"
              type="button"
            >
              <span className="truncate">{t.catalog.documentation}</span>
              <Codicon aria-hidden className="ms-auto size-3.5 opacity-60" name="link-external" />
            </button>
          </div>
      </PopoverContent>
    </Popover>
  )
}
