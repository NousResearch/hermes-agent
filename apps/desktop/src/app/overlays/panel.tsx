import './panel.css'

import { type ReactNode, useCallback, useLayoutEffect, useRef, useState } from 'react'

import { ActionsContextMenu, ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { EmptyState } from '@/components/ui/empty-state'
import { RowButton } from '@/components/ui/row-button'
import { SearchField } from '@/components/ui/search-field'
import { Tip } from '@/components/ui/tooltip'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { translateNow, useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { PageHeader } from '../redesign/page-header'

import { OVERLAY_TOP_CLEARANCE, OverlayView } from './overlay-view'

// Overlay "panel" primitive — the centered, capped card + framed chrome lifted
// straight from the trace / agents overlay so every non-settings overlay (cron,
// profiles, …) speaks the same visual language: tight type scale, muted
// opacities, NO container borders (rows separate via the row-hover/active bg
// vars + gaps, exactly like the trace waterfall labels).
//
// Compose it as:
//   <Panel onClose>
//     <PanelHeader title subtitle actions={…} />
//     <PanelBody>                 // master/detail row
//       <PanelList>…</PanelList>
//       <PanelDetail>…</PanelDetail>
//     </PanelBody>
//   </Panel>
//
// Single-column views drop their content straight after the header.

interface PanelProps {
  children: ReactNode
  // Root layout override (the card already fills the equidistant inset).
  className?: string
  closeLabel?: string
  contentClassName?: string
  hideClose?: boolean
  onClose: () => void
}

export function Panel({
  children,
  className,
  closeLabel = translateNow('common.close'),
  contentClassName,
  hideClose = false,
  onClose
}: PanelProps) {
  return (
    <OverlayView
      closeLabel={closeLabel}
      // Header title rides up next to the floating close button — see
      // OVERLAY_TOP_CLEARANCE, the shared clearance every overlay column uses.
      contentClassName={cn(
        'management-panel flex h-full min-h-0 flex-col px-4 pb-4 sm:px-5',
        OVERLAY_TOP_CLEARANCE,
        contentClassName
      )}
      hideClose={hideClose}
      onClose={onClose}
      rootClassName={cn('flex h-full w-full flex-col', className)}
    >
      {children}
    </OverlayView>
  )
}

interface PanelHeaderProps {
  // Right-aligned controls (search, "+ New", segmented control, …).
  actions?: ReactNode
  subtitle?: ReactNode
  title: ReactNode
  simplifiedTitle?: ReactNode
  /** Classic empty states omit chrome; V2 pages keep their heading. */
  hideInClassic?: boolean
  /** A quiet count or status at the heading row's end ("3 schedules"), never jammed under the H1. */
  meta?: ReactNode
}

export function PanelHeader({ actions, meta, subtitle, title, simplifiedTitle, hideInClassic }: PanelHeaderProps) {
  const simplified = usePortalShell()

  if (simplified) {
    return (
      <PageHeader
        actions={
          (meta || actions) && (
            <>
              {meta && <span className="panel-header-meta">{meta}</span>}
              {actions}
            </>
          )
        }
        description={subtitle}
        title={simplifiedTitle ?? title}
      />
    )
  }

  if (hideInClassic) {
    return null
  }

  return (
    // The overlay's close (X) is absolutely positioned at right-3 and costs no
    // layout space, so header actions would otherwise slide right up against it.
    // Reserve clearance (button footprint from the card edge + a small gap) on
    // the right whenever actions are present.
    <header
      className={cn('panel-header mb-3 flex shrink-0 items-start justify-between gap-3', actions ? 'pr-8' : undefined)}
    >
      <div className="min-w-0">
        <h2 className="text-sm font-semibold text-foreground">{title}</h2>
        {subtitle ? <p className="truncate text-xs text-muted-foreground/80">{subtitle}</p> : null}
      </div>
      {meta ? <span className="panel-header-meta">{meta}</span> : null}
      {actions ? (
        // The header rides up under the classic overlay's titlebar drag band;
        // its controls carve themselves out (they never scroll here).
        <div className="flex shrink-0 items-center gap-1.5 [-webkit-app-region:no-drag]">{actions}</div>
      ) : null}
    </header>
  )
}

export function PanelBody({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cn(
        // Side-by-side master/detail on a wide card; once it narrows (same
        // threshold the other overlays collapse at) stack the list above the
        // detail so the detail keeps full width instead of being squished.
        'flex min-h-0 flex-1 flex-col gap-4 overflow-hidden min-[47.5rem]:flex-row min-[47.5rem]:gap-5',
        className
      )}
    >
      {children}
    </div>
  )
}

interface PanelListProps {
  children: ReactNode
  className?: string
  // Pass an onSearchChange to bake a full-bleed filter field in above the items
  // (pinned; the rows scroll under it). Controlled via searchValue.
  onSearchChange?: (value: string) => void
  searchLabel?: string
  searchPlaceholder?: string
  /** Data-derived rotating placeholder nudges (see SearchField.hints). */
  searchHints?: string[]
  searchValue?: string
}

// Left master list. Dense + borderless, like the trace waterfall's label tree:
// single-line rows that touch, separated from the detail only by the body gap.
// An optional search field pins to the top, full-bleed, above the scroll.
export function PanelList({
  children,
  className,
  onSearchChange,
  searchLabel,
  searchPlaceholder,
  searchHints,
  searchValue
}: PanelListProps) {
  const redesign = usePortalShell()

  return (
    // Full-width and height-capped when stacked (narrow); a fixed 13rem rail
    // beside the detail when wide.
    <div
      className={cn('panel-list flex w-full shrink-0 flex-col max-[47.5rem]:max-h-[40%] min-[47.5rem]:w-52', className)}
    >
      {onSearchChange ? (
        <SearchField
          aria-label={searchLabel ?? searchPlaceholder ?? ''}
          containerClassName="mb-1 w-full shrink-0"
          hints={searchHints}
          onChange={onSearchChange}
          placeholder={searchPlaceholder ?? ''}
          value={searchValue ?? ''}
          // The redesign's page search is the 36px boxed field (877:5952), as on Library and Capabilities.
          variant={redesign ? 'box' : undefined}
        />
      ) : null}
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain">{children}</div>
    </div>
  )
}

interface PanelListRowProps {
  active: boolean
  // Leading status dot color class (e.g. 'bg-ds-success'); omit for none.
  dotClassName?: string
  // Leading codicon glyph name (used when there's no lead/dot).
  icon?: string
  // Custom leading element (colored swatch, avatar, …). Wins over dot/icon.
  lead?: ReactNode
  // Per-row actions. Pass `menuItems` to get BOTH the hover kebab and a matching
  // right-click menu from one array (preferred). `menu` takes a raw node for the
  // rare custom trigger; it gets no right-click parity.
  menu?: ReactNode
  menuItems?: PanelMenuItem[]
  // aria/tooltip label for the kebab + right-click menu built from `menuItems`.
  menuLabel?: string
  // Short always-visible trailing meta (a tag/time, like the trace label's duration).
  meta?: ReactNode
  onSelect: () => void
  rowKey?: string
  title: ReactNode
}

// A row is a container (not a <button>) so it can host both the select target
// and a kebab menu without nesting interactive elements. Hover/active bg lives
// on the wrapper so the whole row highlights as one. When `menuItems` is passed,
// the whole row also answers right-click with the same actions as its kebab.
export function PanelListRow({
  active,
  dotClassName,
  icon,
  lead,
  menu,
  menuItems,
  menuLabel,
  meta,
  onSelect,
  rowKey,
  title
}: PanelListRowProps) {
  const row = (
    <div
      className={cn(
        'panel-row group/row row-hover relative flex h-7 w-full items-center rounded-md text-[0.78rem] hover:text-foreground',
        active ? 'bg-(--ui-row-active-background) text-foreground' : 'text-(--ui-text-secondary)'
      )}
      data-panel-row={rowKey}
    >
      <RowButton
        aria-current={active || undefined}
        className="flex h-full min-w-0 flex-1 items-center gap-2 rounded-md pl-2 pr-1 text-left"
        onClick={onSelect}
      >
        {lead ??
          (dotClassName ? (
            <span aria-hidden="true" className={cn('size-1.5 shrink-0 rounded-full', dotClassName)} />
          ) : icon ? (
            <Codicon className="shrink-0 text-muted-foreground/55" name={icon} size="0.85rem" />
          ) : null)}
        <span className="min-w-0 flex-1 truncate font-medium text-foreground/85">{title}</span>
      </RowButton>
      {meta ? (
        <span className="panel-row-meta shrink-0 pr-2 text-[0.62rem] tabular-nums text-muted-foreground/45">
          {meta}
        </span>
      ) : null}
      {menuItems ? (
        <div className="shrink-0 pr-1">
          <PanelRowMenu items={menuItems} label={menuLabel} />
        </div>
      ) : menu ? (
        <div className="shrink-0 pr-1">{menu}</div>
      ) : null}
    </div>
  )

  // Right-click parity: same items as the kebab. `disabled` (no actionable
  // items) renders the row bare.
  return menuItems ? (
    <ActionsContextMenu
      ariaLabel={menuLabel}
      contentClassName="w-40"
      disabled={menuItems.length === 0}
      items={renderPanelMenuItems(menuItems)}
    >
      {row}
    </ActionsContextMenu>
  ) : (
    row
  )
}

export interface PanelMenuItem {
  disabled?: boolean
  icon?: string
  label: string
  onSelect: () => void
  tone?: 'danger' | 'default'
}

// Bridge PanelMenuItem[] → the shared actions-menu render fn, so a panel row's
// kebab and its right-click menu render from one source.
export function renderPanelMenuItems(items: PanelMenuItem[]) {
  return (kit: MenuKit) =>
    items.map(item =>
      renderActionItem(kit, {
        disabled: item.disabled,
        icon: item.icon,
        key: item.label,
        label: item.label,
        onSelect: item.onSelect,
        variant: item.tone === 'danger' ? 'destructive' : 'default'
      })
    )
}

// Per-row "⋮" actions menu — mirrors the sidebar session row's settled pattern
// (size-5 ghost trigger + kebab-vertical codicon + w-40 content). Hidden until
// the row is hovered/focused (or the menu is open). Returns null with no items
// (e.g. the default profile, which can't be renamed/deleted).
export function PanelRowMenu({ items, label = 'Actions' }: { items: PanelMenuItem[]; label?: string }) {
  if (items.length === 0) {
    return null
  }

  return (
    <ActionsMenu ariaLabel={label} contentClassName="w-40" items={renderPanelMenuItems(items)}>
      <Button
        aria-label={label}
        className="size-5 rounded-[4px] bg-transparent text-(--ui-text-tertiary) opacity-0 transition-colors duration-100 hover:bg-(--ui-control-active-background) hover:text-foreground focus-visible:opacity-100 group-hover/row:opacity-100 data-[state=open]:bg-(--ui-control-active-background) data-[state=open]:text-foreground data-[state=open]:opacity-100 [&_svg]:size-3.5!"
        size="icon"
        variant="ghost"
      >
        <Codicon name="kebab-vertical" size="0.875rem" />
      </Button>
    </ActionsMenu>
  )
}

// Scrolling detail region. Fills the column (no right rail here, unlike the
// trace inspector), so the content stretches the full available width.
export function PanelDetail({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn('panel-detail min-h-0 flex-1 overflow-y-auto overscroll-contain', className)}>
      <div className="space-y-4 pb-6 pl-1 pr-2">{children}</div>
    </div>
  )
}

interface PanelEmptyProps {
  action?: ReactNode
  description?: ReactNode
  // Codicon glyph name (e.g. 'hubot', 'warning', 'loading~spin').
  icon?: string
  title?: ReactNode
}

export function PanelEmpty({ action, description, icon = 'inbox', title }: PanelEmptyProps) {
  const redesign = usePortalShell()

  // The redesign's one empty card, at the top of the content instead of floating mid-page.
  if (redesign) {
    return (
      <div className="panel-empty">
        <EmptyState action={action} description={description} title={title} />
      </div>
    )
  }

  return (
    <div className="grid flex-1 place-items-center px-6 py-10 text-center">
      <div className="flex flex-col items-center gap-2">
        <Codicon className="text-muted-foreground/50" name={icon} size="1.25rem" />
        {title ? <p className="text-sm font-medium text-foreground/90">{title}</p> : null}
        {description ? (
          <p className="max-w-sm text-xs leading-relaxed text-muted-foreground/70">{description}</p>
        ) : null}
        {action ? <div className="mt-2">{action}</div> : null}
      </div>
    </div>
  )
}

export function PanelSectionLabel({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cn(
        'panel-section-label text-[0.6rem] font-medium uppercase tracking-wider text-muted-foreground/50',
        className
      )}
    >
      {children}
    </div>
  )
}

// Inspector-style key/value grid (mirrors the trace span inspector's <dl>).
export interface PanelMetaRow {
  label: ReactNode
  value: ReactNode
}

export function PanelMeta({ className, rows }: { className?: string; rows: PanelMetaRow[] }) {
  return (
    <dl className={cn('panel-meta grid grid-cols-[5rem_1fr] gap-x-2 gap-y-1 text-[0.7rem]', className)}>
      {rows.map((row, i) => (
        <div className="contents" key={typeof row.label === 'string' ? row.label : i}>
          <dt className="truncate text-muted-foreground/55">{row.label}</dt>
          <dd className="min-w-0 break-words text-foreground/85">{row.value}</dd>
        </div>
      ))}
    </dl>
  )
}

// Monospace content block (job prompt, etc.) — mirrors the inspector's
// input/output <pre> blocks: subtle bg, no border. A block taller than its
// collapsed frame gets an Expand/Collapse control instead of leaving its tail
// trapped behind an inner scroll (HADESK-575); short prompts render whole.
export function PanelBlock({ children, className }: { children: ReactNode; className?: string }) {
  const { t } = useI18n()
  const [expanded, setExpanded] = useState(false)
  const [overflowing, setOverflowing] = useState(false)
  const blockRef = useRef<HTMLPreElement>(null)
  const expandedRef = useRef(expanded)
  expandedRef.current = expanded
  const renderedChildren = useRef(children)

  // Only the collapsed frame exposes real overflow: expanded is at natural
  // height, where scrollHeight === clientHeight and would read as "fits". A
  // re-measure therefore waits for the next collapsed layout, and the layout
  // effect below runs it whenever the prompt or expanded state changes.
  const measure = useCallback(() => {
    const element = blockRef.current

    if (!element || expandedRef.current) {
      return
    }

    setOverflowing(element.scrollHeight > element.clientHeight + 1)
  }, [])

  useResizeObserver(measure, blockRef)

  // Both callers keep one block mounted while the selected job changes, so a
  // new prompt must reopen collapsed and re-measure. Layout effects run before
  // paint, so the previous job's expanded frame never flashes.
  useLayoutEffect(() => {
    if (renderedChildren.current !== children) {
      renderedChildren.current = children
      setExpanded(false)
    }

    measure()
  }, [children, expanded, measure])

  const showToggle = overflowing || expanded

  return (
    <div className="min-w-0">
      <pre
        className={cn(
          'panel-block whitespace-pre-wrap break-words rounded bg-foreground/5 p-2.5 text-[0.68rem] leading-relaxed text-foreground/80',
          // `overflow-x-auto` stays on when expanded so a caller that does not
          // wrap cannot bleed past the panel's inline edge; with no height cap
          // there is nothing to scroll vertically.
          expanded ? 'max-h-none overflow-x-auto' : 'max-h-48 overflow-auto',
          className
        )}
        ref={blockRef}
      >
        {children}
      </pre>
      {showToggle && (
        <Button
          aria-expanded={expanded}
          className="mt-1"
          onClick={() => setExpanded(value => !value)}
          size="inline"
          variant="textStrong"
        >
          {expanded ? t.common.collapse : t.common.expand}
        </Button>
      )}
    </div>
  )
}

export type PanelPillTone = 'bad' | 'good' | 'muted' | 'warn'

const PILL_TONE: Record<PanelPillTone, string> = {
  bad: 'bg-destructive/10 text-destructive',
  good: 'bg-primary/10 text-primary',
  muted: 'bg-foreground/10 text-muted-foreground',
  warn: 'bg-ds-warning/10 text-ds-warning'
}

export function PanelPill({ children, tone = 'muted' }: { children: ReactNode; tone?: PanelPillTone }) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full px-1.5 py-0.5 text-[0.62rem] font-medium capitalize',
        PILL_TONE[tone]
      )}
    >
      {children}
    </span>
  )
}

// Self-describing centered "+" that sits as the LAST item in a PanelList. The
// label rides aria/title only — no visible text.
export function PanelAddButton({
  icon = 'add',
  label,
  onClick
}: {
  icon?: string
  label: string
  onClick: () => void
}) {
  return (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="h-7 w-full shrink-0 justify-center text-muted-foreground/70 hover:bg-(--ui-row-hover-background) hover:text-foreground"
        onClick={onClick}
        size="sm"
        variant="ghost"
      >
        <Codicon name={icon} size="0.875rem" />
      </Button>
    </Tip>
  )
}

// Visible action for a detail header (cron pause/resume/trigger, …). Ghost by
// default; `primary` promotes the header's main action to a filled button.
export function PanelAction({
  children,
  disabled,
  icon,
  onClick,
  primary,
  size = 'sm',
  spinning
}: {
  children: ReactNode
  disabled?: boolean
  icon: string
  onClick: () => void
  primary?: boolean
  /** `lg` is the page heading's 36px control (a redesign stage heading). */
  size?: 'lg' | 'sm'
  spinning?: boolean
}) {
  return (
    <Button
      aria-busy={spinning || undefined}
      className={cn(
        'gap-1.5',
        !primary && 'text-muted-foreground hover:bg-(--ui-row-hover-background) hover:text-foreground'
      )}
      disabled={disabled}
      onClick={onClick}
      size={size}
      variant={primary ? 'default' : 'ghost'}
    >
      <Codicon name={icon} size="0.875rem" spinning={spinning} />
      {children}
    </Button>
  )
}
