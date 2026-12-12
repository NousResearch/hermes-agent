import { useStore } from '@nanostores/react'
import { type ComponentProps, useState } from 'react'

import { PlatformAvatar } from '@/app/messaging/platform-icon'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { useI18n } from '@/i18n'
import { $sidebarMessagingOpenIds, toggleSidebarMessagingOpen } from '@/store/layout'
import { notifyError } from '@/store/notifications'

import { FocusedSessionList } from '../focused-session-list'
import type { MessagingSection } from '../messaging-sections'

import { AGENT_CHAT_CAP, AGENT_CHAT_STEP, computeShowMoreStep } from './agent-chat-cap'
import { PortalSectionHeader } from './portal-section-header'

interface PortalMessagingSectionsProps {
  sections: MessagingSection[]
  /** A platform's older chats the list pages in once its loaded ones are all shown (HADESK-268). */
  onLoadMoreMessaging?: (platform: string) => Promise<void> | void
  rowProps: Omit<ComponentProps<typeof FocusedSessionList>, 'cap' | 'sessions'>
}

/** One collapsible section per messaging platform, below the agent lists (classic's messaging
 *  sections): collapsed by default through the persisted open ids, capped rows with Show more, and
 *  the platform's own count from the backend total. */
export function PortalMessagingSections({ sections, onLoadMoreMessaging, rowProps }: PortalMessagingSectionsProps) {
  const { t } = useI18n()
  const openIds = useStore($sidebarMessagingOpenIds)
  const [revealed, setRevealed] = useState<Record<string, number>>({})
  const [pending, setPending] = useState<Record<string, boolean>>({})

  // Reveal another step of loaded rows; true when the step runs past what the backend sent, so the
  // caller also pages the platform in.
  const reveal = (section: MessagingSection) => {
    const extra = revealed[section.sourceId] ?? 0
    const step = computeShowMoreStep(Math.max(0, section.total - (AGENT_CHAT_CAP + extra)))

    setRevealed(current => ({ ...current, [section.sourceId]: (current[section.sourceId] ?? 0) + step }))

    return AGENT_CHAT_CAP + extra + step > section.sessions.length
  }

  // Paging a page in reveals a step past the rows already loaded, as an agent's Load more does:
  // before a platform's total is resolved its section total is only the loaded count, so a step
  // computed from it is zero and the arriving page would stay folded behind the old window.
  const revealLoaded = (section: MessagingSection) => {
    setRevealed(current => ({
      ...current,
      [section.sourceId]:
        Math.max(current[section.sourceId] ?? 0, section.sessions.length - AGENT_CHAT_CAP) + AGENT_CHAT_STEP
    }))
  }

  const fetchMore = (section: MessagingSection) => {
    if (!onLoadMoreMessaging || pending[section.sourceId]) {
      return
    }

    setPending(current => ({ ...current, [section.sourceId]: true }))
    void Promise.resolve()
      .then(() => onLoadMoreMessaging(section.sourceId))
      .catch(error => notifyError(error, t.errors.genericFailure))
      .finally(() => setPending(({ [section.sourceId]: _done, ...rest }) => rest))
  }

  return (
    <FadeScroll
      className="portal-section-scroll portal-messaging-sections"
      /* Pinned caps at 45%; the platform scroller stacks below it, so it takes a tighter cap: a
         long or multi-platform expansion can never squeeze the Agents section to its 6rem floor. */
      maxHeight="40%"
    >
      {sections.map(section => {
        const open = openIds.includes(section.sourceId)
        const extra = revealed[section.sourceId] ?? 0

        return (
          <section
            aria-label={section.label}
            className="portal-section"
            data-open={open}
            data-platform={section.sourceId}
            data-slot="messaging-section"
            key={section.sourceId}
          >
            <PortalSectionHeader
              count={section.total}
              icon={
                <PlatformAvatar
                  className="portal-section-icon"
                  platformId={section.sourceId}
                  platformName={section.label}
                />
              }
              label={section.label}
              onToggle={() => toggleSidebarMessagingOpen(section.sourceId)}
              open={open}
            />
            {open && (
              <FocusedSessionList
                {...rowProps}
                cap={{
                  extra,
                  limit: AGENT_CHAT_CAP,
                  loadMore:
                    section.hasMore && onLoadMoreMessaging
                      ? {
                          loading: Boolean(pending[section.sourceId]),
                          onLoad: () => {
                            revealLoaded(section)
                            fetchMore(section)
                          }
                        }
                      : undefined,
                  onShowLess: () =>
                    setRevealed(current => {
                      const { [section.sourceId]: _dropped, ...rest } = current

                      return rest
                    }),
                  onShowMore: () => {
                    if (reveal(section)) {
                      fetchMore(section)
                    }
                  },
                  onToggle: () => reveal(section),
                  showAll: false
                }}
                sessions={section.sessions}
              />
            )}
          </section>
        )
      })}
    </FadeScroll>
  )
}
