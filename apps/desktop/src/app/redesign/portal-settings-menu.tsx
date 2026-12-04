import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type ReactNode, useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { BuyCreditsDialog } from '@/components/billing/buy-credits-dialog'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { DOCS_URL } from '@/lib/docs'
import { openExternalLink } from '@/lib/external-link'
import { cn } from '@/lib/utils'
import { $clerkSession, clerkSessionHost } from '@/store/clerk-session'
import { $activeConnectionId } from '@/store/connections'
import { $globalNavCollapsed, $globalSettingsMenuOpen } from '@/store/global-nav'
import { $activeGatewayProfile } from '@/store/profile'

import { agentPageHref } from '../agent-settings/landing'
import { SETTINGS_ROUTE } from '../routes'
import { billingNavChildren, UNITALK_PRICING_URL } from '../settings/billing-nav'
import { useBillingPortal } from '../settings/billing/use-billing-portal'
import { ORGANIZATION_MEMBERS_PATH } from '../settings/organization-nav'
import { REDESIGN_SETTINGS_SECTIONS, redesignSettingsLabels } from '../settings/redesign-navigation'
import { redesignNavigationCopy } from '../settings/redesign-navigation-copy'

import { useRailMenuCollisionPadding } from './portal-status-menu'

interface PortalSettingsMenuProps {
  active: boolean
  renderStatus?: (close: () => void) => ReactNode
}

/**
 * The sidebar foot's Settings popover menu (HADESK-265 §5 / Figma 2663:16689):
 * 240px wide, 4px padding, 32px rows, radius 10, opening to the right of the sidebar bottom-aligned
 * with the Settings row. Houses all 8 Settings sections, then a divider, then Agent settings,
 * System status (moved from the rail), and Documentation.
 */
export function PortalSettingsMenu({ active, renderStatus }: PortalSettingsMenuProps) {
  const { locale, t } = useI18n()
  const navigate = useNavigate()
  const { pathname, search } = useLocation()
  const collapsed = useStore($globalNavCollapsed)
  const open = useStore($globalSettingsMenuOpen)
  const clerk = useStore($clerkSession)
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  const [statusOpen, setStatusOpen] = useState(false)
  const [buyCreditsOpen, setBuyCreditsOpen] = useState(false)
  const { openPortal } = useBillingPortal(open)
  const menuRef = useRef<HTMLDivElement>(null)
  const collisionPadding = useRailMenuCollisionPadding()
  const navCopy = redesignNavigationCopy(locale)
  const labels = redesignSettingsLabels(t, navCopy)

  const currentTab =
    pathname === SETTINGS_ROUTE ? (new URLSearchParams(search).get('tab') ?? REDESIGN_SETTINGS_SECTIONS[0]) : null

  useEffect(() => {
    $globalSettingsMenuOpen.set(false)
    setStatusOpen(false)
  }, [pathname, search])

  useEffect(() => () => $globalSettingsMenuOpen.set(false), [])
  const setOpen = (next: boolean) => {
    $globalSettingsMenuOpen.set(next)

    if (!next) {
      setStatusOpen(false)
    }
  }

  const onMenuKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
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
    }
  }

  const trigger = collapsed ? (
    <Button
      aria-current={active ? 'page' : undefined}
      aria-expanded={open}
      aria-haspopup="menu"
      aria-label={t.commandCenter.settings}
      className="portal-chrome-button"
      data-slot="global-nav-settings"
      size="icon"
      type="button"
      variant="ghost"
    >
      <Codicon name="settings-gear" />
    </Button>
  ) : (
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

  const billingActions = billingNavChildren({
    billingView: 'overview',
    copy: {
      aiUsage: t.settings.subpages.billingAiUsage,
      buyCredits: t.settings.subpages.billingBuyCredits,
      mySubscription: t.settings.subpages.billingMySubscription,
      plans: t.settings.subpages.billingPlans
    },
    isBillingActive: false,
    onOpenAiUsage: () => void navigate(`${SETTINGS_ROUTE}?tab=billing&bview=spending`),
    onOpenBuyCredits: () => setBuyCreditsOpen(true),
    onOpenPlans: () => void openExternalLink(UNITALK_PRICING_URL),
    onOpenSubscription: openPortal
  })

  return (
    <>
      <Popover onOpenChange={setOpen} open={open}>
        {collapsed ? (
          <Tip label={t.commandCenter.settings} placement="left-rail">
            <PopoverTrigger asChild>{trigger}</PopoverTrigger>
          </Tip>
        ) : (
          <PopoverTrigger asChild>{trigger}</PopoverTrigger>
        )}
        <PopoverContent
          align="end"
          aria-label={statusOpen ? t.commandCenter.sections.system : t.commandCenter.settings}
          className={cn(
            'portal-rail-popover',
            statusOpen
              ? 'w-[21.5rem] max-w-[calc(100vw-1rem)] max-h-[calc(100dvh-2rem)] overflow-y-auto p-0'
              : 'portal-settings-menu-popover'
          )}
          collisionPadding={collisionPadding}
          data-slot={statusOpen ? 'portal-system-status-popover' : 'portal-settings-menu'}
          side="right"
          sideOffset={0}
          variant="menu"
        >
          {statusOpen && renderStatus ? (
            <div className="portal-settings-status-view">
              <div className="portal-settings-status-back">
                <Button onClick={() => setStatusOpen(false)} size="xs" type="button" variant="ghost">
                  <Codicon name="arrow-left" />
                  <span>{t.commandCenter.settings}</span>
                </Button>
              </div>
              {renderStatus(() => setOpen(false))}
            </div>
          ) : (
            <div
              aria-label={t.commandCenter.settings}
              className="portal-settings-menu-list"
              onKeyDown={onMenuKeyDown}
              ref={menuRef}
              role="menu"
            >
              <button
                className="portal-settings-menu-item"
                onClick={() => {
                  setOpen(false)
                  void navigate(`${SETTINGS_ROUTE}?tab=profile`)
                }}
                role="menuitem"
                type="button"
              >
                <span className="truncate">{t.settings.identity.aiCollaborator}</span>
              </button>
              {/* Account & Plan hidden for now */}
              {REDESIGN_SETTINGS_SECTIONS.filter(section => section !== 'billing').map(section => {
                const selected = currentTab === section

                return (
                  <button
                    aria-current={selected ? 'page' : undefined}
                    className="portal-settings-menu-item"
                    data-active={selected || undefined}
                    key={section}
                    onClick={() => {
                      setOpen(false)
                      const billingView = String(section) === 'billing' ? '&bview=spending' : ''
                      void navigate(`${SETTINGS_ROUTE}?tab=${section}${billingView}`)
                    }}
                    role="menuitem"
                    type="button"
                  >
                    <span className="truncate">{labels[section]}</span>
                  </button>
                )
              })}
              <div className="portal-settings-menu-divider" role="separator" />
              {clerk.activeOrganization && (
                <>
                  <button
                    className="portal-settings-menu-item"
                    onClick={() => {
                      setOpen(false)
                      clerkSessionHost.openOrganizationProfile()
                    }}
                    role="menuitem"
                    type="button"
                  >
                    <span className="truncate">
                      {t.settings.nav.organization} — {t.settings.nav.organizationGeneral}
                    </span>
                  </button>
                  <button
                    className="portal-settings-menu-item"
                    onClick={() => {
                      setOpen(false)
                      clerkSessionHost.openOrganizationProfile(ORGANIZATION_MEMBERS_PATH)
                    }}
                    role="menuitem"
                    type="button"
                  >
                    <span className="truncate">
                      {t.settings.nav.organization} — {t.settings.nav.organizationMembers}
                    </span>
                  </button>
                </>
              )}
              {billingActions.map(action => (
                <button
                  className="portal-settings-menu-item"
                  key={action.id}
                  onClick={() => {
                    setOpen(false)
                    action.onSelect()
                  }}
                  role="menuitem"
                  type="button"
                >
                  <span className="truncate">{action.label}</span>
                </button>
              ))}
              <div className="portal-settings-menu-divider" role="separator" />
              <button
                className="portal-settings-menu-item"
                onClick={() => {
                  setOpen(false)
                  void navigate(
                    agentPageHref({ connectionId: activeConnectionId || 'local', profile: activeProfile || 'default' })
                  )
                }}
                role="menuitem"
                type="button"
              >
                <span className="truncate">{navCopy.agentSettings}</span>
              </button>
              {renderStatus && (
                <button
                  className="portal-settings-menu-item"
                  onClick={() => setStatusOpen(true)}
                  role="menuitem"
                  type="button"
                >
                  <span className="truncate">{t.commandCenter.sections.system}</span>
                </button>
              )}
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
          )}
        </PopoverContent>
      </Popover>
      <BuyCreditsDialog onOpenChange={setBuyCreditsOpen} onOpenUrl={openExternalLink} open={buyCreditsOpen} />
    </>
  )
}
