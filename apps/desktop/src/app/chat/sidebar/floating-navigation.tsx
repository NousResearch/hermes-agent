import './floating-navigation.css'

import { useStore } from '@nanostores/react'
import { type ReactNode, useState } from 'react'
import { createPortal } from 'react-dom'

import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { useRootAttribute } from '@/lib/root-attribute'
import { openCommandPalette } from '@/store/command-palette'

import { navigationCopy } from './navigation-copy'
import { $navigationHost } from './navigation-host'

interface FloatingNavigationProps {
  routinesAlert?: string
  unread: number
  children: ReactNode
  footer: ReactNode
  inChats: boolean
  onPin: () => void
}

export function FloatingNavigation({
  routinesAlert,
  unread,
  children,
  footer,
  inChats,
  onPin
}: FloatingNavigationProps) {
  const { locale, t } = useI18n()
  const copy = navigationCopy(locale)
  const alert = unread > 0 ? t.inbox.unreadCount(unread) : routinesAlert
  const host = useStore($navigationHost)
  const [open, setOpen] = useState(false)
  const docked = inChats && host
  useRootAttribute('data-navigation-at-floor', !docked)
  const controls = (
    <div className="portal-quick-nav" data-floating={!docked || undefined}>
      <Popover onOpenChange={setOpen} open={open}>
        <Tip label={copy.open}>
          <PopoverTrigger asChild>
            <button
              aria-description={alert}
              aria-label={copy.open}
              className="portal-nav-row"
              data-slot="navigation-trigger"
              type="button"
            >
              <span aria-hidden className="portal-nav-row-icon">
                <Codicon name="ellipsis" size="1.25rem" />
                {alert && <span data-slot="rail-alert" data-tone="news" />}
              </span>
            </button>
          </PopoverTrigger>
        </Tip>
        <PopoverContent
          align="start"
          aria-label={t.keybinds.categories.navigation}
          className="portal-nav-popover"
          side="top"
          variant="menu"
        >
          <button
            className="portal-nav-row"
            onClick={() => {
              setOpen(false)
              openCommandPalette()
            }}
            type="button"
          >
            <Codicon name="search" /> {t.titlebar.search}
          </button>
          <nav aria-label={t.keybinds.categories.navigation} onClick={() => setOpen(false)}>
            {children}
          </nav>
          <button className="portal-nav-row" onClick={onPin} type="button">
            <Codicon className="-scale-x-100 rtl:scale-x-100" name="layout-sidebar-right" /> {copy.pin}
          </button>
        </PopoverContent>
      </Popover>
      {footer}
    </div>
  )

  return docked ? createPortal(controls, docked) : controls
}
