import { useStore } from '@nanostores/react'
import type { ComponentProps } from 'react'
import { useId, useMemo, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Eye, EyeOff } from '@/lib/icons'
import {
  $portalPinnedSectionHeight,
  $portalPinnedSectionOpen,
  $portalPinnedShowDetails,
  $portalPinnedSortKey,
  type PinnedSortKey
} from '@/store/agent-sidebar-preferences'
import { recordIaAction } from '@/store/ia-metrics'

import { FocusedSessionList } from './focused-session-list'
import type { TurnActivity } from './portal/agent-chat-order'
import { sortPinnedSessions } from './portal/pinned-sort'
import { PortalSectionHeader } from './portal/portal-section-header'
import { SectionResizeHandle } from './portal/section-resize'

interface DetailsToggleProps {
  hideLabel: string
  showLabel: string
}

/** The eye at the end of Pinned's caption: shows or hides each row's agent and machine. It comes
 *  up on hover or focus while details show, and stays in view while they are hidden, so the
 *  shorter rows always point back to the control that shortened them. */
function PinnedDetailsToggle({ hideLabel, showLabel }: DetailsToggleProps) {
  const shown = useStore($portalPinnedShowDetails)
  const label = shown ? hideLabel : showLabel

  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="portal-section-action portal-pinned-details-toggle"
        data-testid="portal-pinned-details-toggle"
        onClick={() => $portalPinnedShowDetails.set(!shown)}
        size="icon-xs"
        variant="ghost"
      >
        {shown ? <Eye aria-hidden /> : <EyeOff aria-hidden />}
      </Button>
    </Tip>
  )
}

const ORDER_ICONS: Record<PinnedSortKey, ComponentProps<typeof Codicon>['name']> = {
  manual: 'list-ordered',
  name: 'case-sensitive',
  updated: 'clock'
}

function PinnedOrderMenu({ ordering }: { ordering: PinnedSortKey }) {
  const { t } = useI18n()
  const f = t.sidebar.filter

  return (
    <DropdownMenu>
      <Tip label={f.ordering}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={f.ordering}
            className="portal-section-action"
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon aria-hidden name={ORDER_ICONS[ordering]} size="0.875rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end">
        <DropdownMenuRadioGroup
          onValueChange={value => $portalPinnedSortKey.set(value as PinnedSortKey)}
          value={ordering}
        >
          <DropdownMenuRadioItem value="manual">{f.manual}</DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="updated">{f.updated}</DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="name">{f.name}</DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

interface PinnedSessionsProps extends ComponentProps<typeof FocusedSessionList> {
  turnActivity?: TurnActivity
}

/** Pinned is drawn only while it holds rows (HADESK-132); an empty one is the sidebar's own drop
 *  shelf (see PortalPinnedShelf). */
export function SimplifiedPinnedSessions({ turnActivity, ...props }: PinnedSessionsProps) {
  const { locale, t } = useI18n()
  const ordering = useStore($portalPinnedSortKey)
  // Explicit sidebar sorts supply already ranked rows, without a manual reorder callback.
  const sortKey = props.onReorder ? ordering : 'manual'
  const manual = sortKey === 'manual'
  const sessions = useMemo(
    () => (manual ? props.sessions : sortPinnedSessions(props.sessions, sortKey, { locale, turns: turnActivity })),
    [locale, manual, props.sessions, sortKey, turnActivity]
  )
  const pinsOpen = useStore($portalPinnedSectionOpen)
  const height = useStore($portalPinnedSectionHeight)
  const showDetails = useStore($portalPinnedShowDetails)
  const sectionRef = useRef<HTMLElement | null>(null)
  const sectionId = useId()
  const resized = pinsOpen && height !== null

  return (
    <section
      aria-label={t.sidebar.pinned}
      className="portal-section"
      data-details-hidden={showDetails ? undefined : ''}
      data-many={pinsOpen && sessions.length > 2 ? '' : undefined}
      data-open={pinsOpen}
      data-resized={resized ? '' : undefined}
      data-session-pin-drop=""
      data-slot="pinned-section"
      id={sectionId}
      ref={sectionRef}
      // A dragged height replaces the stock 45% cap; the column's flexbox still shrinks it when
      // the window gets shorter than what was dragged.
      style={resized ? { maxHeight: height } : undefined}
    >
      <PortalSectionHeader
        action={
          pinsOpen && (
            <>
              {props.onReorder && sessions.length > 1 && <PinnedOrderMenu ordering={sortKey} />}
              <PinnedDetailsToggle hideLabel={t.sidebar.hidePinnedDetails} showLabel={t.sidebar.showPinnedDetails} />
            </>
          )
        }
        label={t.sidebar.pinned}
        onToggle={() => {
          recordIaAction(pinsOpen ? 'ia.section.pinned_collapsed' : 'ia.section.pinned_expanded')
          $portalPinnedSectionOpen.set(!pinsOpen)
        }}
        open={pinsOpen}
      />
      {pinsOpen && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          <FocusedSessionList
            {...props}
            agentDetails={showDetails}
            onReorder={manual ? props.onReorder : undefined}
            preserveRootOrder={manual}
            sessions={sessions}
            showAgent
          />
        </FadeScroll>
      )}
      {pinsOpen && (
        <SectionResizeHandle
          atom={$portalPinnedSectionHeight}
          className="portal-pinned-resize"
          heldSelector="group-chats-section"
          label={t.sidebar.resizePinned}
          sectionId={sectionId}
          sectionRef={sectionRef}
          testId="portal-pinned-resize"
        />
      )}
    </section>
  )
}
