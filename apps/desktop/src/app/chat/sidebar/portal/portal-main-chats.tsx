import type { ComponentProps } from 'react'

import { RowButton } from '@/components/ui/row-button'
import { useI18n } from '@/i18n'

import { SimplifiedSessionList } from '../simplified-session-list'

import { useMainChatCopy } from './main-chat-copy'
import { PortalSectionHeader } from './portal-section-header'

interface PortalMainChatsProps extends ComponentProps<typeof SimplifiedSessionList> {
  hasMore: boolean
  loading: boolean
  onLoadMore: () => void
}

export function PortalMainChats({ hasMore, loading, onLoadMore, ...list }: PortalMainChatsProps) {
  const copy = useMainChatCopy()
  const { t } = useI18n()

  return (
    <section aria-label={copy.section} className="portal-section" data-slot="main-chat-section">
      <PortalSectionHeader label={copy.section} />
      <div className="portal-section-scroll overflow-y-auto">
        <SimplifiedSessionList {...list} flat />
        {hasMore && (
          <div className="portal-session-more-row">
            <RowButton
              aria-busy={loading || undefined}
              className="portal-session-more"
              data-load-more=""
              disabled={loading}
              onClick={onLoadMore}
            >
              {loading ? t.sidebar.loading : t.sidebar.loadMore}
            </RowButton>
          </div>
        )}
      </div>
    </section>
  )
}
