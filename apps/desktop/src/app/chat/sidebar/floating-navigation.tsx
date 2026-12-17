import './floating-navigation.css'

import type { CSSProperties, ReactNode } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $globalNavHidden } from '@/store/global-nav'

import { navigationCopy } from './navigation-copy'

interface FloatingNavigationProps {
  footer: ReactNode
  hidden: boolean
  navId: string
  railStyle: CSSProperties
  routinesAlert?: string
  unread: number
}

/** One stable control for visibility. Dragging the rail still owns its width. */
export function FloatingNavigation({
  footer,
  hidden,
  navId,
  railStyle,
  routinesAlert,
  unread
}: FloatingNavigationProps) {
  const { locale, t } = useI18n()
  const copy = navigationCopy(locale)
  const label = hidden ? copy.show : copy.hide
  const alert = hidden ? (unread > 0 ? t.inbox.unreadCount(unread) : routinesAlert) : undefined

  return (
    <div className="portal-quick-nav" style={railStyle}>
      <Tip label={label} placement="toolbar">
        <button
          aria-controls={navId}
          aria-description={alert}
          aria-expanded={!hidden}
          aria-label={label}
          className="portal-nav-row"
          data-slot="navigation-toggle"
          onClick={() => $globalNavHidden.set(!hidden)}
          type="button"
        >
          <span aria-hidden className="portal-nav-row-icon">
            <Codicon className="portal-navigation-glyph" name="layout-sidebar-right" />
            {alert && <span data-slot="rail-alert" data-tone="news" />}
          </span>
        </button>
      </Tip>
      {hidden && footer}
    </div>
  )
}
