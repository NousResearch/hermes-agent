import './model-picker-filters.css'

import type { ModelOptionProvider } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { Check, ChevronDown, ListFilter, Search } from 'lucide-react'
import {
  type ComponentProps,
  type KeyboardEvent,
  type MouseEvent,
  type RefObject,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState
} from 'react'

import { DropdownMenuItem, DropdownMenuSearch } from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { layoutRect, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { layoutQuery } from '@/lib/layout-scale'
import { $touchPointer } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'

import { BenchmarkHelpPopover } from './benchmark-help-popover'
import type { ModelPickerCopy } from './copy'
import {
  describeProviderFilter,
  describeTaskFilter,
  isProviderFilterApplied,
  isTaskFilterApplied,
  type ModelPickerFilterChange,
  type ModelPickerFilterState,
  providerDisplayName
} from './filter-state'
import { ModelPickerPortal } from './portal-layer'
import { type PickerInputMethod, trackModelPickerControlActivated } from './telemetry'

const MENU_NAV_KEYS: Record<string, true> = {
  ArrowDown: true,
  ArrowUp: true,
  Enter: true,
  Escape: true,
  Tab: true
}

const COMPACT_PICKER_MAX_WIDTH = 360
// Content-box <= 360px when border (2px) + content padding (8px) + viewport gutters (32px) = 42px.
const COMPACT_VIEWPORT_FALLBACK_QUERY = '(max-width: 402px)'

function matchesNarrowViewport() {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? window.matchMedia(layoutQuery(COMPACT_VIEWPORT_FALLBACK_QUERY)).matches
    : false
}

function useCompactPickerBar(barRef: RefObject<HTMLDivElement | null>): boolean {
  const [compact, setCompact] = useState(matchesNarrowViewport)

  useLayoutEffect(() => {
    const bar = barRef.current

    if (!bar) {
      return
    }

    const target = bar.closest<HTMLElement>('[data-slot="dropdown-menu-content"]') ?? bar
    const update = (measuredWidth?: number) => {
      // Measure the container's content-box inline size in CSS layout pixels so JS matches
      // `@container model-picker (max-width: 360px)` exactly, including under Webapp CSS zoom.
      const width = measuredWidth ?? layoutRect(bar).width

      if (width > 0) {
        setCompact(width <= COMPACT_PICKER_MAX_WIDTH)
      } else {
        setCompact(matchesNarrowViewport())
      }
    }

    update()

    const unsubscribeZoom = onBrowserZoomSettled(() => update())

    if (typeof ResizeObserver === 'undefined') {
      return unsubscribeZoom
    }

    const observer = new ResizeObserver(entries => {
      const width = entries[0]?.contentBoxSize?.[0]?.inlineSize ?? entries[0]?.contentRect.width

      update(width)
    })

    observer.observe(target)

    return () => {
      unsubscribeZoom()
      observer.disconnect()
    }
  }, [barRef])

  return compact
}

interface ModelPickerFilterBarProps {
  copy: ModelPickerCopy
  onFilterStateChange: (change: ModelPickerFilterChange, inputMethod?: PickerInputMethod) => void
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
  const [helpOpen, setHelpOpen] = useState(false)
  const barRef = useRef<HTMLDivElement>(null)
  const compact = useCompactPickerBar(barRef)
  const touchPointer = useStore($touchPointer)
  const filterWrapperRef = useRef<HTMLDivElement>(null)
  const filterTriggerRef = useRef<HTMLButtonElement>(null)
  const filterMenuRef = useRef<HTMLDivElement>(null)
  const providerWrapperRef = useRef<HTMLDivElement>(null)
  const providerTriggerRef = useRef<HTMLButtonElement>(null)
  const providerMenuRef = useRef<HTMLDivElement>(null)
  const lastLayerRef = useRef<'filter' | 'provider' | null>(null)
  const selectedProvider = providers.find(provider => provider.slug === state.providerId) ?? null
  const effectivePlaceholder = compact && placeholder === searchLabel ? copy.compactSearchPlaceholder : placeholder
  const closeFilter = (restoreFocus: boolean) => {
    setFilterOpen(false)
    setHelpOpen(false)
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
      const target = event.target as Node | null

      // Help owns its own clicks; never close Filter before the link's click.
      if (target instanceof Element && target.closest('[data-model-picker-layer="help"]')) {
        return
      }

      if (!filterWrapperRef.current?.contains(target) && !filterMenuRef.current?.contains(target)) {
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
      const target = event.target as Node | null

      if (!providerWrapperRef.current?.contains(target) && !providerMenuRef.current?.contains(target)) {
        closeProvider(false)
      }
    }

    document.addEventListener('pointerdown', onPointerDown, true)

    return () => document.removeEventListener('pointerdown', onPointerDown, true)
  }, [providerOpen])

  // Radix binds its Escape on `document` in the capture phase. Window capture
  // runs first and owns the topmost layer so the parent picker stays open.
  useEffect(() => {
    if (!filterOpen && !providerOpen) {
      return
    }

    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) {
        return
      }

      // Help always takes precedence while its Filter parent is open.
      if (filterOpen && (helpOpen || document.querySelector('[data-model-picker-layer="help"]'))) {
        return
      }

      const layer =
        providerOpen && (!filterOpen || lastLayerRef.current === 'provider')
          ? 'provider'
          : filterOpen
            ? 'filter'
            : null

      if (!layer) {
        return
      }

      event.preventDefault()
      event.stopImmediatePropagation()
      event.stopPropagation()

      if (layer === 'provider') {
        closeProvider(true)
      } else {
        closeFilter(true)
      }
    }

    window.addEventListener('keydown', onKeyDown, true)

    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [filterOpen, helpOpen, providerOpen])

  return (
    <div className="mp-bar" data-compact={compact ? 'true' : undefined} data-slot="model-picker-filter-bar" ref={barRef}>
      <div className="mp-search" data-slot="dropdown-menu-search">
        <Search aria-hidden="true" className="mp-search-icon" size={16} />
        <input
          aria-label={searchLabel}
          // Touch: no autofocus. Focusing raises the on-screen keyboard, which
          // resizes the page under the menu; tap the field to search.
          autoFocus={!touchPointer}
          className="mp-search-input"
          onChange={event => onSearchChange(event.target.value)}
          onKeyDown={event => {
            if (!MENU_NAV_KEYS[event.key]) {
              event.stopPropagation()
            }

            onSearchKeyDown(event)
          }}
          placeholder={effectivePlaceholder}
          ref={searchRef}
          spellCheck={false}
          type="text"
          value={search}
        />
      </div>

      <div
        className="mp-anchor"
        ref={filterWrapperRef}
      >
        <Tip disabled={!compact || filterOpen} label={copy.filterMenuLabel} side="top">
          <button
            aria-controls={filterMenuId}
            aria-describedby={filterDescriptionId}
            aria-expanded={filterOpen}
            aria-haspopup="dialog"
            aria-label={compact ? copy.filterMenuLabel : undefined}
            className="mp-control mp-filter-trigger"
            data-applied={isTaskFilterApplied(state)}
            data-state={filterOpen ? 'open' : 'closed'}
            onClick={event => {
              trackModelPickerControlActivated({
                control: 'filter',
                inputMethod: inputMethodOf(event),
                pickerOpenId
              })
              lastLayerRef.current = 'filter'
              const next = !filterOpen

              if (next) {
                setProviderOpen(false)
              } else {
                setHelpOpen(false)
              }

              setFilterOpen(next)
            }}
            ref={filterTriggerRef}
            type="button"
          >
            <ListFilter aria-hidden="true" size={16} />
            <span className="mp-filter-label">{copy.filter}</span>
          </button>
        </Tip>
        <span className="sr-only" id={filterDescriptionId}>
          {describeTaskFilter(state, copy)}
        </span>

        <ModelPickerPortal
          anchorRef={filterTriggerRef}
          aria-label={copy.filterMenuLabel}
          aria-modal="false"
          className="mp-menu"
          data-slot="model-picker-filter-menu"
          id={filterMenuId}
          layer="filter"
          onKeyDown={event => {
            if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
              event.stopPropagation()
            }
          }}
          open={filterOpen}
          panelRef={filterMenuRef}
          role="dialog"
          variant="menu"
        >
            <div className="mp-section">
              <div className="mp-section-label" id={`${filterMenuId}-show`}>
                {copy.show}
              </div>
              <button
                aria-checked={state.favoritesOnly}
                className="mp-option mp-option-checkbox"
                onClick={event => onFilterStateChange({ favoritesOnly: !state.favoritesOnly }, inputMethodOf(event))}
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
                  onSelect={inputMethod => onFilterStateChange({ sort: 'recent' }, inputMethod)}
                />
                <SortOption
                  checked={state.sort === 'alphabetical'}
                  label={copy.alphabetical}
                  onSelect={inputMethod => onFilterStateChange({ sort: 'alphabetical' }, inputMethod)}
                />
              </div>

              <div className="mp-section">
                <div className="mp-section-label-row">
                  <span className="mp-section-label" id={`${filterMenuId}-best`}>
                    {copy.bestFor}
                  </span>
                  <BenchmarkHelpPopover copy={copy} onOpenChange={setHelpOpen} pickerOpenId={pickerOpenId} />
                </div>
                <SortOption
                  checked={state.sort === 'coding'}
                  label={copy.codingTasks}
                  onSelect={inputMethod => onFilterStateChange({ sort: 'coding' }, inputMethod)}
                />
                <SortOption
                  checked={state.sort === 'everyday'}
                  label={copy.everydayTasks}
                  onSelect={inputMethod => onFilterStateChange({ sort: 'everyday' }, inputMethod)}
                />
              </div>
            </div>
        </ModelPickerPortal>
      </div>

      {providers.length > 1 ? (
        <div
          className="mp-anchor"
          ref={providerWrapperRef}
        >
          <button
            aria-controls={providerMenuId}
            aria-describedby={providerDescriptionId}
            aria-expanded={providerOpen}
            aria-haspopup="menu"
            aria-label={selectedProvider ? providerDisplayName(selectedProvider.name) : copy.allProviders}
            className="mp-control mp-provider-trigger"
            data-applied={isProviderFilterApplied(state)}
            data-state={providerOpen ? 'open' : 'closed'}
            onClick={event => {
              trackModelPickerControlActivated({
                control: 'provider_selector',
                inputMethod: inputMethodOf(event),
                pickerOpenId
              })
              lastLayerRef.current = 'provider'
              const next = !providerOpen

              if (next) {
                setFilterOpen(false)
                setHelpOpen(false)
              }

              setProviderOpen(next)
            }}
            ref={providerTriggerRef}
            type="button"
          >
            <span className="mp-provider-label">
              {selectedProvider
                ? providerDisplayName(selectedProvider.name)
                : compact
                  ? copy.compactProviders
                  : copy.allProviders}
            </span>
            <ChevronDown aria-hidden="true" className="mp-provider-caret" size={12} />
          </button>
          <span className="sr-only" id={providerDescriptionId}>
            {describeProviderFilter(state, providers, copy)}
          </span>

          <ModelPickerPortal
            anchorRef={providerTriggerRef}
            aria-label={copy.providerMenuLabel}
            className="mp-menu mp-provider-menu"
            data-slot="model-picker-provider-menu"
            id={providerMenuId}
            layer="provider"
            onKeyDown={event => {
              if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
                event.stopPropagation()
              }
            }}
            open={providerOpen}
            panelRef={providerMenuRef}
            role="menu"
            variant="menu"
          >
              <button
                aria-checked={state.providerId === null}
                className="mp-option"
                data-selected={state.providerId === null}
                onClick={event => {
                  onFilterStateChange({ providerId: null }, inputMethodOf(event))
                  closeProvider(true)
                }}
                role="menuitemradio"
                type="button"
              >
                <span className="mp-option-label">{copy.allProviders}</span>
                {state.providerId === null ? <Check aria-hidden className="mp-option-check-icon" size={14} /> : null}
              </button>
              {providers.map(provider => {
                const checked = state.providerId === provider.slug

                return (
                  <button
                    aria-checked={checked}
                    className="mp-option"
                    data-selected={checked}
                    key={provider.slug}
                    onClick={event => {
                      onFilterStateChange({ providerId: provider.slug }, inputMethodOf(event))
                      closeProvider(true)
                    }}
                    role="menuitemradio"
                    type="button"
                  >
                    <span className="mp-option-label">{providerDisplayName(provider.name)}</span>
                    {checked ? <Check aria-hidden className="mp-option-check-icon" size={14} /> : null}
                  </button>
                )
              })}
          </ModelPickerPortal>
        </div>
      ) : null}
    </div>
  )
}

/** Names the filter that shortens the list, a remembered one included, and clears it in one click or key press. */
export function HiddenModelsRow({
  className,
  onShowAll,
  reason,
  ...rowProps
}: ComponentProps<typeof DropdownMenuItem> & { onShowAll: () => void; reason: string }) {
  const showAll = useI18n().t.assistant.tool.showAllOutput

  return reason ? (
    <DropdownMenuItem
      {...rowProps}
      className={cn('justify-between gap-3 text-(--ui-text-tertiary)', className)}
      onSelect={event => {
        event.preventDefault()
        onShowAll()
      }}
    >
      <span className="min-w-0 truncate">{reason}</span>
      <span className="shrink-0 underline underline-offset-2">{showAll}</span>
    </DropdownMenuItem>
  ) : null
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
      className="mp-option"
      data-selected={checked}
      onClick={event => onSelect(inputMethodOf(event))}
      role="radio"
      type="button"
    >
      <span className="mp-option-label">{label}</span>
      {checked ? <Check aria-hidden className="mp-option-check-icon" size={14} /> : null}
    </button>
  )
}