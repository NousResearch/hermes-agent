import { useLocation, useNavigate } from 'react-router'

import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PageHero } from '../redesign/page-hero'
import { globalSettingsPage, handleSettingsBack } from '../settings/settings-back'

import { type PageFrameKind, PageHeaderSkeleton, usePageFrame } from './page-header-skeleton'
import { Panel } from './panel'

interface PageFrameFallbackProps {
  frame: PageFrameKind
  onClose: () => void
}

/** A routed overlay page while its code loads: the page frame itself (hero + header skeleton),
 *  without a 340px list panel (HADESK-265 §6). Classic keeps its blank wait. */
export function PageFrameFallback({ frame, onClose }: PageFrameFallbackProps) {
  const page = usePageFrame(frame)
  const portal = usePortalShell()

  if (!portal) {
    return null
  }

  return (
    <Panel
      contentClassName={cn('page-frame-fallback page-stage', page.breadcrumb && 'page-frame-breadcrumb')}
      hideClose={frame === 'settings'}
      onClose={onClose}
    >
      {page.hero && <PageHero art={page.hero} />}
      <PageHeaderSkeleton frame={page} />
    </Panel>
  )
}

/** The Settings route serves both the global settings and an agent's page. */
export function SettingsFrameFallback({ onClose }: { onClose: () => void }) {
  const location = useLocation()
  const navigate = useNavigate()

  return globalSettingsPage(location.search) ? (
    <PageFrameFallback frame="settings" onClose={() => handleSettingsBack(navigate, location)} />
  ) : (
    <PageFrameFallback frame="agent" onClose={onClose} />
  )
}

/** The Agents destination always lands on the full-page Agents list (HADESK-265 §6). */
export function AgentsFrameFallback({ onClose }: { onClose: () => void }) {
  return <PageFrameFallback frame="agents" onClose={onClose} />
}
