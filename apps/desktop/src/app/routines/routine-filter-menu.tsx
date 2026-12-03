import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'

import { $routineFilters, resetRoutineFilters, setRoutineFilter } from './routine-filters'
import { routineFiltersActive } from './routine-model'
import { useRoutinesCopy } from './routines-copy'

// The menu stays open while filters are composed, as the chat sidebar's does (portal-filter-menu.tsx).
const keepOpen = (event: Event) => event.preventDefault()

/** The Routines list's filter: hide paused routines, hide hourly and daily ones, so the weekly and
 *  monthly routines stand out. The choice persists; `RoutineGroups` says how many it leaves out. */
export function RoutineFilterMenu() {
  const copy = useRoutinesCopy()
  const filters = useStore($routineFilters)
  const active = routineFiltersActive(filters)

  return (
    <DropdownMenu>
      <Tip label={copy.filters.label}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={copy.filters.label}
            className="routines-filter-toggle"
            data-active={active ? 'true' : undefined}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Codicon aria-hidden name="list-filter" size="1rem" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>

      <DropdownMenuContent align="end" className="min-w-56">
        <DropdownMenuGroup>
          <DropdownMenuLabel>{copy.filters.label}</DropdownMenuLabel>
          <DropdownMenuCheckboxItem
            checked={filters.hidePaused}
            onSelect={event => {
              keepOpen(event)
              setRoutineFilter('hidePaused', !filters.hidePaused)
            }}
          >
            {copy.filters.hidePaused}
          </DropdownMenuCheckboxItem>
          <DropdownMenuCheckboxItem
            checked={filters.hideFrequent}
            onSelect={event => {
              keepOpen(event)
              setRoutineFilter('hideFrequent', !filters.hideFrequent)
            }}
          >
            {copy.filters.hideFrequent}
          </DropdownMenuCheckboxItem>
        </DropdownMenuGroup>

        <DropdownMenuSeparator />
        <p className="routines-filter-hint">{copy.filters.attentionStays}</p>

        {active ? (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={resetRoutineFilters}>{copy.filters.showAll}</DropdownMenuItem>
          </>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
