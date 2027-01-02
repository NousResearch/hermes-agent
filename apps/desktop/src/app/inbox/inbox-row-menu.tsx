import { type ReactElement, type ReactNode, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { ActionsContextMenu, ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { $cronJobs, $cronJobsSnapshotScope, $cronJobsUnread } from '@/store/cron'
import { type InboxRow, markInboxItemRead } from '@/store/inbox'
import { notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'

import type { OpenSessionIntent } from '../open-session'
import { CRON_ROUTE } from '../routes'
import { useRoutineAskCopy } from '../routines/routine-ask-copy'
import { normalizeRoutineConnectionId, sameRoutine, selectRoutine } from '../routines/routines-store'

/** The routine that sent `item`, unless the routines already loaded for its agent and machine show it is
 *  gone. With no such list to ask, the Routines page decides: it shows its list for one it cannot find. */
function routineOf(item: InboxRow) {
  const ref = { connectionId: item.connectionId, id: item.job_id, profile: item.profile }
  const [connectionId, profile] = $cronJobsSnapshotScope.get().split('\u0000')

  const listed =
    (profile === 'all' || profile === item.profile) &&
    normalizeRoutineConnectionId(connectionId) === normalizeRoutineConnectionId(item.connectionId) &&
    !$cronJobsUnread.get().includes(item.profile)

  const gone =
    listed &&
    !$cronJobs.get().some(job => sameRoutine({ connection_id: connectionId, id: job.id, profile: job.profile }, ref))

  return item.job_id && !gone ? ref : null
}

interface InboxRowActionsProps {
  /** The row's own button. The menu button sits beside it, never inside. */
  children: ReactElement
  item: InboxRow
  onArchive: (item: InboxRow) => Promise<void>
  onOpen: (item: InboxRow, intent: OpenSessionIntent) => void
}

/** Holds the result a menu was opened for: a routine's card can move on to a newer one under an open menu. */
function MenuResult({ children, item }: { children: (item: InboxRow) => ReactNode; item: InboxRow }) {
  const [opened] = useState(item)

  return children(item.key === opened.key ? item : opened)
}

/** A result's actions: right-click anywhere on the row, or its ellipsis button (the redesign only). */
export function InboxRowActions({ children, item: shown, onArchive, onOpen }: InboxRowActionsProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const portal = usePortalShell()
  const routineCopy = useRoutineAskCopy()
  const row = useRef<HTMLDivElement>(null)
  const label = t.inbox.rowActions(shown.job_name)

  const archive = async (item: InboxRow) => {
    const place = row.current?.closest('li')
    // The only older result of a routine has no neighbour in its fold: go up to the routine's card.
    const neighbour = place?.nextElementSibling ?? place?.previousElementSibling ?? place?.parentElement?.closest('li')

    await onArchive(item)

    // The row left with the keyboard on it: carry on from the next one.
    if (document.activeElement === document.body) {
      neighbour?.querySelector<HTMLElement>('[data-slot=row-button]')?.focus()
    }
  }

  // Built when a menu opens, so it reads the routines of that moment.
  const actions = (kit: MenuKit, item: InboxRow) => {
    const routine = portal ? routineOf(item) : null

    return (
      <>
        {renderActionItem(kit, {
          icon: item.unread ? 'mail-read' : 'mail',
          label: item.unread ? t.sidebar.row.markRead : t.sidebar.row.markUnread,
          onSelect: () =>
            void markInboxItemRead(item, item.unread).catch(error =>
              notifyError(error, item.unread ? t.inbox.markReadFailed : t.sidebar.row.unreadFailed)
            )
        })}
        {renderActionItem(kit, {
          icon: 'browser',
          label: t.sidebar.row.openInNewTab,
          onSelect: () => onOpen(item, 'tab')
        })}
        {routine &&
          renderActionItem(kit, {
            icon: 'clock',
            label: routineCopy.openRoutine,
            onSelect: () => {
              selectRoutine(routine)
              void navigate(CRON_ROUTE)
            }
          })}
        {item.archivable &&
          renderActionItem(kit, {
            icon: 'archive',
            label: t.sidebar.row.archive,
            onSelect: () => void archive(item)
          })}
      </>
    )
  }

  const items = (kit: MenuKit) => <MenuResult item={shown}>{item => actions(kit, item)}</MenuResult>

  return (
    <ActionsContextMenu ariaLabel={label} items={items}>
      <div className="inbox-row group/row relative" ref={row}>
        {children}
        {portal && (
          <ActionsMenu ariaLabel={label} items={items}>
            <Button aria-label={label} className="inbox-row-menu" size="icon-compact" type="button" variant="ghost">
              <Codicon name="ellipsis" size="1rem" />
            </Button>
          </ActionsMenu>
        )}
      </div>
    </ActionsContextMenu>
  )
}
