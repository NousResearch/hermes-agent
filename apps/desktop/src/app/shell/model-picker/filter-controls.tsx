import './model-picker-filters.css'

import type { ModelOptionProvider } from '@hermes/shared'
import { Check, ChevronDown, ListFilter } from 'lucide-react'
import {
  type KeyboardEvent,
  type MouseEvent,
  type RefObject,
  useEffect,
  useId,
  useRef,
  useState
} from 'react'

import { DropdownMenuSearch } from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'

import { BenchmarkHelpPopover } from './benchmark-help-popover'
import type { ModelPickerCopy } from './copy'
import {
  describeProviderFilter,
  describeTaskFilter,
  isProviderFilterApplied,
  isTaskFilterApplied,
  type ModelPickerFilterState
} from './filter-state'
import { type PickerInputMethod, trackModelPickerControlActivated } from './telemetry'

const MENU_NAV_KEYS: Record<string, true> = {
  ArrowDown: true,
  ArrowUp: true,
  Enter: true,
  Escape: true,
  Tab: true
}

interface ModelPickerFilterBarProps {
  copy: ModelPickerCopy
  onFilterStateChange: (next: ModelPickerFilterState, inputMethod?: PickerInputMethod) => void
  onSearchChange: (value: string) => void
  onSearchKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void
  pickerOpenId: string
  placeholder: string
  providers: readonly ModelOptionProvider[]
  search: string
  searchLabel: string
  searchRef: RefObject<HTMLInputElement | null>
  state: ModelPickerFilterState
}

function inputMethodOf(event: MouseEvent<HTMLElement>) {
  return event.detail === 0 ? 'keyboard' : 'pointer'
}

/**
 * The menu's search header. Portal renders the filter row; Classic keeps the
 * original DropdownMenuSearch untouched (same props, same behaviour).
 */
export function ModelPickerHeaderControls({ portal, ...props }: ModelPickerFilterBarProps & { portal: boolean }) {
  if (!portal) {
    return (
      <DropdownMenuSearch
        aria-label={props.searchLabel}
        onKeyDown={props.onSearchKeyDown}
        onValueChange={props.onSearchChange}
        placeholder={props.placeholder}
        ref={props.searchRef}
        value={props.search}
      />
    )
  }

  return <ModelPickerFilterBar {...props} />
}

/** Portal-only search + filter row. Classic keeps DropdownMenuSearch untouched. */
export function ModelPickerFilterBar({
  copy,
  onFilterStateChange,
  onSearchChange,
  onSearchKeyDown,
  pickerOpenId,
  placeholder,
  providers,
  search,
  searchLabel,
  searchRef,
  state
}: ModelPickerFilterBarProps) {
  const filterMenuId = useId()
  const filterDescriptionId = useId()
  const providerMenuId = useId()
  const providerDescriptionId = useId()
  const [filterOpen, setFilterOpen] = useState(false)
  const [providerOpen, setProviderOpen] = useState(false)
  const filterWrapperRef = useRef<HTMLDivElement>(null)
  const filterTriggerRef = useRef<HTMLButtonElement>(null)
  const providerWrapperRef = useRef<HTMLDivElement>(null)
  const providerTriggerRef = useRef<HTMLButtonElement>(null)
  const selectedProvider = providers.find(provider => provider.slug === state.providerId) ?? null

  const closeFilter = (restoreFocus: boolean) => {
    setFilterOpen(false)
    if (restoreFocus) {
      filterTriggerRef.current?.focus()
    }
  }

  const closeProvider = (restoreFocus: boolean) => {
    setProviderOpen(false)
    if (restoreFocus) {
      providerTriggerRef.current?.focus()
    }
  }

  useEffect(() => {
    if (!filterOpen) {
      return
    }

    const onPointerDown = (event: PointerEvent) => {
      if (!filterWrapperRef.current?.contains(event.target as Node)) {
        closeFilter(false)
      }
    }

    document.addEventListener('pointerdown', onPointerDown, true)

    return () => document.removeEventListener('pointerdown', onPointerDown, true)
  }, [filterOpen])

  useEffect(() => {
    if (!providerOpen) {
      return
    }

    const onPointerDown = (event: PointerEvent) => {
      if (!providerWrapperRef.current?.contains(event.target as Node)) {
        closeProvider(false)
      }
    }

    document.addEventListener('pointerdown', onPointerDown, true)

    return () => document.removeEventListener('pointerdown', onPointerDown, true)
  }, [providerOpen])

  return (
    <div className="mp-bar" data-slot="model-picker-filter-bar">
      <div className="mp-search" data-slot="dropdown-menu-search">
        <input
          aria-label={searchLabel}
          autoFocus
          className="mp-search-input"
          onChange={event => onSearchChange(event.target.value)}
          onKeyDown={event => {
            if (!MENU_NAV_KEYS[event.key]) {
              event.stopPropagation()
            }

            onSearchKeyDown(event)
          }}
          placeholder={placeholder}
          ref={searchRef}
          spellCheck={false}
          type="text"
          value={search}
        />
      </div>

      <div
        className="mp-anchor"
        onKeyDownCapture={event => {
          // Help owns its Escape; the filter menu stays exactly as it was.
          if (event.target instanceof Element && event.target.closest('[data-slot="benchmark-help"]')) {
            return
          }

          if (event.key !== 'Escape' || !filterOpen) {
            return
          }

          event.preventDefault()
          event.stopPropagation()
          closeFilter(true)
        }}
        ref={filterWrapperRef}
      >
        <button
          aria-controls={filterMenuId}
          aria-describedby={filterDescriptionId}
          aria-expanded={filterOpen}
          aria-haspopup="dialog"
          className="mp-control mp-filter-trigger"
          data-applied={isTaskFilterApplied(state)}
          data-state={filterOpen ? 'open' : 'closed'}
          onClick={event => {
            trackModelPickerControlActivated({
              control: 'filter',
              inputMethod: inputMethodOf(event),
              pickerOpenId
            })
            setFilterOpen(open => !open)
          }}
          ref={filterTriggerRef}
          type="button"
        >
          <ListFilter aria-hidden size={16} />
          <span>{copy.filter}</span>
        </button>
        <span className="sr-only" id={filterDescriptionId}>
          {describeTaskFilter(state, copy)}
        </span>

        {filterOpen ? (
          <div
            aria-label={copy.filterMenuLabel}
            aria-modal="false"
            className="mp-menu"
            data-slot="model-picker-filter-menu"
            id={filterMenuId}
            role="dialog"
          >
            <div className="mp-section">
              <div className="mp-section-label" id={`${filterMenuId}-show`}>
                {copy.show}
              </div>
              <button
                aria-checked={state.favoritesOnly}
                className="mp-option mp-option-check"
                onClick={event =>
                  onFilterStateChange({ ...state, favoritesOnly: !state.favoritesOnly }, inputMethodOf(event))
                }
                role="checkbox"
                type="button"
              >
                <span className="mp-checkbox" data-checked={state.favoritesOnly}>
                  {state.favoritesOnly ? <Check aria-hidden size={10} strokeWidth={3} /> : null}
                </span>
                <span className="mp-option-label">{copy.favoritesOnly}</span>
              </button>
            </div>

            <div aria-label={copy.sortBy} className="mp-sort-groups" role="radiogroup">
              <div className="mp-section">
                <div className="mp-section-label" id={`${filterMenuId}-sort`}>
                  {copy.sortBy}
                </div>
                <SortOption
                  checked={state.sort === 'recent'}
                  label={copy.mostRecentlyUsed}
                  onSelect={inputMethod => onFilterStateChange({ ...state, sort: 'recent' }, inputMethod)}
                />
                <SortOption
                  checked={state.sort === 'alphabetical'}
                  label={copy.alphabetical}
                  onSelect={inputMethod => onFilterStateChange({ ...state, sort: 'alphabetical' }, inputMethod)}
                />
              </div>

              <div className="mp-section">
                <div className="mp-section-label-row">
                  <span className="mp-section-label" id={`${filterMenuId}-best`}>
                    {copy.bestFor}
                  </span>
                  <BenchmarkHelpPopover copy={copy} pickerOpenId={pickerOpenId} />
                </div>
                <SortOption
                  checked={state.sort === 'coding'}
                  label={copy.codingTasks}
                  onSelect={inputMethod => onFilterStateChange({ ...state, sort: 'coding' }, inputMethod)}
                />
                <SortOption
                  checked={state.sort === 'everyday'}
                  label={copy.everydayTasks}
                  onSelect={inputMethod => onFilterStateChange({ ...state, sort: 'everyday' }, inputMethod)}
                />
              </div>
            </div>
          </div>
        ) : null}
      </div>

      {providers.length > 1 ? (
        <div
          className="mp-anchor"
          onKeyDownCapture={event => {
            if (event.key !== 'Escape' || !providerOpen) {
              return
            }

            event.preventDefault()
            event.stopPropagation()
            closeProvider(true)
          }}
          ref={providerWrapperRef}
        >
          <button
            aria-controls={providerMenuId}
            aria-describedby={providerDescriptionId}
            aria-expanded={providerOpen}
            aria-haspopup="dialog"
            className="mp-control mp-provider-trigger"
            data-applied={isProviderFilterApplied(state)}
            data-state={providerOpen ? 'open' : 'closed'}
            onClick={event => {
              trackModelPickerControlActivated({
                control: 'provider_selector',
                inputMethod: inputMethodOf(event),
                pickerOpenId
              })
              setProviderOpen(open => !open)
            }}
            ref={providerTriggerRef}
            type="button"
          >
            <span className="mp-provider-label">{selectedProvider?.name ?? copy.allProviders}</span>
            <ChevronDown aria-hidden className="mp-provider-caret" size={14} />
          </button>
          <span className="sr-only" id={providerDescriptionId}>
            {describeProviderFilter(state, providers, copy)}
          </span>

          {providerOpen ? (
            <div
              aria-label={copy.providerMenuLabel}
              aria-modal="false"
              className="mp-menu mp-provider-menu"
              id={providerMenuId}
              role="menu"
            >
              <button
                aria-checked={state.providerId === null}
                className="mp-option"
                onClick={event => {
                  onFilterStateChange({ ...state, providerId: null }, inputMethodOf(event))
                  closeProvider(true)
                }}
                role="menuitemradio"
                type="button"
              >
                <span className="mp-option-label">{copy.allProviders}</span>
                {state.providerId === null ? <Check aria-hidden className="mp-option-check" size={14} /> : null}
              </button>
              {providers.map(provider => {
                const checked = state.providerId === provider.slug

                return (
                  <button
                    aria-checked={checked}
                    className="mp-option"
                    key={provider.slug}
                    onClick={event => {
                      onFilterStateChange({ ...state, providerId: provider.slug }, inputMethodOf(event))
                      closeProvider(true)
                    }}
                    role="menuitemradio"
                    type="button"
                  >
                    <span className="mp-option-label">{provider.name}</span>
                    {checked ? <Check aria-hidden className="mp-option-check" size={14} /> : null}
                  </button>
                )
              })}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

function SortOption({
  checked,
  label,
  onSelect
}: {
  checked: boolean
  label: string
  onSelect: (inputMethod: PickerInputMethod) => void
}) {
  return (
    <button
      aria-checked={checked}
      className={cn('mp-option', checked && 'mp-option-selected')}
      onClick={event => onSelect(inputMethodOf(event))}
      role="radio"
      type="button"
    >
      <span className="mp-option-label">{label}</span>
      {checked ? <Check aria-hidden className="mp-option-check" size={14} /> : null}
    </button>
  )
}