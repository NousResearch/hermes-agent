import { type ChangeEvent, type KeyboardEvent, useId } from 'react'

import { Button } from '@/components/ui/button'
import { FieldLabelProvider } from '@/components/ui/field-label'
import { Input } from '@/components/ui/input'
import { translateNow, useI18n } from '@/i18n'
import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-open'
import { ChevronDown, ExternalLink, Eye, EyeOff, Loader2, Save, Trash2 } from '@/lib/icons'
import { isSubmitEnter } from '@/lib/ime'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'
import type { EnvVarInfo } from '@/types/hermes'

import { CONTROL_TEXT } from './constants'
import { credentialPreview, prettyName, withoutKey } from './helpers'
import { LIST_ROW_COLUMNS, ListRow } from './primitives'
import type { EnvRowProps } from './types'

export type KeyRowProps = Omit<EnvRowProps, 'info' | 'varKey'>

/** Matches Advanced / config field controls (ListRow + Input). */
export const CREDENTIAL_CONTROL_CLASS = cn('h-8', CONTROL_TEXT)

// Classic only: the resting credential field reads as plain subtext (chrome stripped, zero box when
// stacked). The redesign keeps every credential field on the one Portal field contract, so this is
// never applied there — see the bare branch in KeyField.
const CRED_BARE = 'border-0! bg-transparent! shadow-none! h-auto! p-0! @2xl:h-8! @2xl:px-2.5! @2xl:py-1.5!'

export const isKeyVar = (key: string, info: EnvVarInfo) => info.is_password || /(?:_API_KEY|_TOKEN|_KEY)$/.test(key)

export const friendlyFieldLabel = (key: string, info: EnvVarInfo) =>
  info.description?.trim() ||
  key
    .replace(/_/g, ' ')
    .toLowerCase()
    .replace(/\b\w/g, c => c.toUpperCase())

export const credentialPlaceholder = (key: string, info: EnvVarInfo, label: string): string =>
  isKeyVar(key, info)
    ? translateNow('settings.credentials.pasteLabelKey', label)
    : /URL$/i.test(key)
      ? 'https://…'
      : translateNow('settings.credentials.optional')

// A single credential field: a set key shows as a filled read-only input
// (redacted value) that edits in place on click. Save appears once typed; a
// stored key also offers Remove, and Esc cancels without closing the overlay.
// `revealable` adds an eye toggle that swaps the mask for the stored value.
export function KeyField({
  expanded = false,
  info,
  placeholder,
  removeControl = true,
  revealable = false,
  rowProps,
  stored = info.is_set,
  varKey,
  editKey = varKey
}: {
  editKey?: string
  /** Classic collapses an idle, collapsed field to plain subtext; the redesign never does. */
  expanded?: boolean
  info: EnvVarInfo
  placeholder?: string
  /**
   * Whether this field renders its own trailing Remove control. A row that already shows a Remove
   * for the same key (ProviderKeyRows' name row) passes `false`, so a configured key offers exactly
   * one trash icon instead of two.
   */
  removeControl?: boolean
  revealable?: boolean
  rowProps: KeyRowProps
  /** Whether the key exists on disk, so Remove has something to delete. A stored custom `NAME=`
   * is unset (empty value) yet stored. */
  stored?: boolean
  varKey: string
}) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const { edits, onClear, onSave, saving, setEdits } = rowProps
  const editing = edits[editKey] !== undefined
  const bare = !redesign && !editing && !expanded
  const draft = edits[editKey] ?? ''
  const dirty = draft.trim().length > 0
  const busy = saving === varKey
  const masked = credentialPreview(info.redacted_value) ?? '••••••••'
  const startEdit = () => setEdits(c => ({ ...c, [editKey]: '' }))
  const cancel = () => setEdits(c => withoutKey(c, editKey))
  const update = (e: ChangeEvent<HTMLInputElement>) => setEdits(c => ({ ...c, [editKey]: e.target.value }))

  const keydown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (isSubmitEnter(e) && dirty) {
      void onSave(varKey, editKey)
    } else if (e.key === 'Escape' && editing) {
      e.preventDefault()
      e.stopPropagation()
      cancel()
    }
  }

  const editType = info.is_password ? 'password' : 'text'

  if (info.is_set && !editing) {
    return (
      <StoredKeyValue
        className={cn(CREDENTIAL_CONTROL_CLASS, bare && CRED_BARE, 'cursor-pointer text-muted-foreground')}
        masked={masked}
        onEdit={startEdit}
        revealable={revealable}
        rowProps={rowProps}
        varKey={varKey}
      />
    )
  }

  return (
    <div className="flex items-center gap-2">
      <Input
        autoFocus={editing}
        className={cn(CREDENTIAL_CONTROL_CLASS, 'min-w-0 flex-1', bare && CRED_BARE)}
        data-key-field=""
        onChange={update}
        onFocus={() => {
          if (!editing) {
            startEdit()
          }
        }}
        onKeyDown={keydown}
        placeholder={placeholder ?? t.settings.credentials.pasteKey}
        type={editType}
        value={draft}
      />
      {/* Inline trailing controls — mirrors SearchField's inline clear button.
          No floating hint row that reflows the grid or overlaps the card body;
          Esc still cancels via keydown. */}
      {editing && (dirty || (stored && removeControl)) && (
        <div className="flex shrink-0 items-center gap-1">
          {stored && removeControl && (
            <Button
              aria-label={t.settings.credentials.remove}
              className="text-muted-foreground hover:text-destructive"
              disabled={busy}
              onClick={() => void onClear(varKey, editKey)}
              size="icon-xs"
              type="button"
              variant="ghost"
            >
              <Trash2 />
            </Button>
          )}
          {dirty && (
            <Button className="h-8" disabled={busy} onClick={() => void onSave(varKey, editKey)} size="sm">
              {busy ? <Loader2 className="animate-spin" /> : <Save />}
              {busy ? t.settings.credentials.saving : t.common.save}
            </Button>
          )}
        </div>
      )}
    </div>
  )
}

/** A stored key at rest: the mask (or, once revealed, the value) that edits in place on focus. */
function StoredKeyValue({
  className,
  masked,
  onEdit,
  revealable,
  rowProps,
  varKey
}: {
  className: string
  masked: string
  onEdit: () => void
  revealable: boolean
  rowProps: KeyRowProps
  varKey: string
}) {
  const { t } = useI18n()
  const revealedValue = revealable ? rowProps.revealed[varKey] : undefined
  // A revealed value stays put on focus so it can be selected and copied; Hide returns the
  // field to its click-to-replace mask.
  const stored = (
    <Input
      className={cn(className, revealable && 'pe-(--key-field-eye-room,2rem)! @2xl:pe-(--key-field-eye-room,2rem)!')}
      data-key-field=""
      onFocus={revealedValue === undefined ? onEdit : undefined}
      readOnly
      value={revealedValue ?? masked}
    />
  )

  if (!revealable) {
    return stored
  }

  const shown = revealedValue !== undefined

  return (
    <div className="relative">
      {stored}
      <Button
        aria-label={shown ? t.settings.envActions.hideValue : t.settings.envActions.revealValue}
        aria-pressed={shown}
        className="absolute inset-y-0 end-1 my-auto text-muted-foreground"
        onClick={() => rowProps.onReveal(varKey)}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        {shown ? <EyeOff /> : <Eye />}
      </Button>
    </div>
  )
}

function CredentialDocsLink({ href }: { href: string }) {
  const { t } = useI18n()

  return (
    <a
      className="inline-flex w-fit items-center gap-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary) underline-offset-4 transition-colors hover:text-foreground hover:underline"
      href={href}
      onAuxClick={event => {
        event.stopPropagation()
        handleExternalAnchorAuxClick(event, href)
      }}
      onClick={event => {
        event.stopPropagation()
        handleExternalAnchorClick(event, href)
      }}
      rel="noreferrer"
      target="_blank"
    >
      {t.settings.credentials.getKey}
      <ExternalLink className="size-3" />
    </a>
  )
}

/** One credential row — collapsible; description and docs link expand on click. */
export function CredentialKeyCard({
  expanded,
  info,
  label,
  onExpand,
  onToggle,
  placeholder,
  rowProps,
  stored,
  varKey
}: CredentialKeyCardProps) {
  const labelId = useId()
  const redesign = usePortalShell()
  const docsUrl = info.url?.trim()
  const description = info.description?.trim()
  const expandable = Boolean(description || docsUrl)
  // Nothing to expand (a custom key has no description or docs link) means no expanded state:
  // an open ring with no way to collapse it would stick to the row.
  const open = expandable && expanded

  return (
    <div
      className={cn(
        '@container group/card transition-colors',
        redesign
          ? cn('portal-credential-row', expandable && 'cursor-pointer portal-row-bleed-hover')
          : cn(
              'rounded-[6px] p-3',
              expandable && 'cursor-pointer',
              expandable && !open && 'row-hover',
              open && 'bg-(--ui-bg-quaternary) ring-1 ring-(--ui-stroke-secondary)'
            )
      )}
      data-expanded={open ? '' : undefined}
      data-setting=""
      onClick={expandable ? onToggle : undefined}
      onKeyDown={
        expandable
          ? e => {
              // Only the card's own focus toggles it — ignore Enter/Space
              // bubbling up from the inputs/buttons inside (Enter saves a key,
              // Space types a space) so keyboard editing never collapses the card.
              if (e.target !== e.currentTarget) {
                return
              }

              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                onToggle()
              }
            }
          : undefined
      }
      role={expandable ? 'button' : undefined}
      tabIndex={expandable ? 0 : undefined}
    >
      {/* One CSS grid: 1 col stacked, 2 cols at @2xl. p-3 card padding = gap-3
          row/col gaps, everything top-left aligned (items-start), no indents.
          The label row is h-8 to line up with the input row beside it. */}
      <div className={cn('grid grid-cols-1 items-start gap-x-3 gap-y-1.5 @2xl:gap-y-3', LIST_ROW_COLUMNS)}>
        <div className="flex h-8 min-w-0 items-center gap-2">
          <span
            className={cn('size-2 shrink-0 rounded-full', info.is_set ? 'bg-primary' : 'bg-(--ui-stroke-secondary)')}
          />

          <span
            className="min-w-0 truncate text-[length:var(--conversation-text-font-size)] font-medium text-foreground"
            id={labelId}
          >
            {label}
          </span>

          {expandable && (
            <ChevronDown
              className={cn(
                'size-3.5 shrink-0 text-muted-foreground transition',
                open ? 'rotate-180 opacity-100' : 'opacity-0 group-hover/card:opacity-100'
              )}
            />
          )}
        </div>

        <div
          className="min-w-0"
          onClick={e => e.stopPropagation()}
          onFocus={() => {
            if (expandable && !expanded) {
              onExpand()
            }
          }}
        >
          <FieldLabelProvider value={labelId}>
            <KeyField
              expanded={open}
              info={info}
              placeholder={placeholder}
              revealable
              rowProps={rowProps}
              stored={stored}
              varKey={varKey}
            />
          </FieldLabelProvider>
        </div>

        {open && (
          <div className="grid gap-3 @2xl:col-span-2" onClick={e => e.stopPropagation()}>
            {description && (
              <p className="text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
                {description}
              </p>
            )}

            {docsUrl && <CredentialDocsLink href={docsUrl} />}
          </div>
        )}
      </div>
    </div>
  )
}

/** Provider API key group — collapsible card; description, docs link, and advanced fields expand on click. */
export function ProviderKeyRows({ expanded, group, onExpand, onToggle, rowProps }: ProviderKeyRowsProps) {
  const { t } = useI18n()
  const labelId = useId()
  const redesign = usePortalShell()
  const docsUrl = group.docsUrl?.trim()
  const description = group.description?.trim()
  const editKey = `${group.name}:${group.primary[0]}`
  const primarySet = Boolean(group.primary[1].is_set)
  const busy = rowProps.saving === group.primary[0]
  // Every provider card opens its configuration: the row itself used to be
  // inert when the catalog carried no description/docs/advanced metadata, which
  // is common for a provider configured only in a non-default profile. Opening
  // the card also puts its primary key into edit mode, so the remove control is
  // reachable from the row instead of a hidden in-field state.
  const open = () => {
    if (!expanded) {
      rowProps.setEdits(current => (current[editKey] === undefined ? { ...current, [editKey]: '' } : current))
    }

    onToggle()
  }

  return (
    <div
      aria-expanded={expanded}
      className={cn(
        '@container group/card transition-colors',
        redesign
          ? cn('portal-credential-row cursor-pointer portal-row-bleed-hover')
          : cn(
              'rounded-[6px] p-3',
              'cursor-pointer',
              !expanded && 'row-hover',
              expanded && 'bg-(--ui-bg-quaternary) ring-1 ring-(--ui-stroke-secondary)'
            )
      )}
      data-expanded={expanded ? '' : undefined}
      data-setting=""
      onClick={open}
      onKeyDown={e => {
        // Only the card's own focus toggles it — ignore Enter/Space
        // bubbling up from the inputs/buttons inside (Enter saves a key,
        // Space types a space) so keyboard editing never collapses the card.
        if (e.target !== e.currentTarget) {
          return
        }

        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          open()
        }
      }}
      role="button"
      tabIndex={0}
    >
      {/* Same grid as CredentialKeyCard: 1 col stacked, 2 cols at @2xl, p-3 =
          gap-3, items-start, label row h-8 to line up with the input row. */}
      <div className={cn('grid grid-cols-1 items-start gap-x-3 gap-y-1.5 @2xl:gap-y-3', LIST_ROW_COLUMNS)}>
        <div className="flex h-8 min-w-0 items-center gap-2">
          <span
            className={cn(
              'size-2 shrink-0 rounded-full',
              group.hasAnySet ? 'bg-primary' : 'bg-(--ui-stroke-secondary)'
            )}
          />

          <span
            className="min-w-0 truncate text-[length:var(--conversation-text-font-size)] font-medium text-foreground"
            id={labelId}
          >
            {group.name}
          </span>

          <ChevronDown
            className={cn(
              'size-3.5 shrink-0 text-muted-foreground transition',
              expanded ? 'rotate-180 opacity-100' : 'opacity-0 group-hover/card:opacity-100'
            )}
          />

          {primarySet && (
            <Button
              aria-label={`${t.common.remove} ${group.name}`}
              className="ms-auto shrink-0 text-muted-foreground hover:text-destructive"
              disabled={busy}
              onClick={e => {
                e.stopPropagation()
                void rowProps.onClear(group.primary[0], editKey)
              }}
              size="icon-xs"
              type="button"
              variant="ghost"
            >
              {busy ? <Loader2 className="size-3 animate-spin" /> : <Trash2 className="size-3" />}
            </Button>
          )}
        </div>

        <div
          className="min-w-0"
          onClick={e => e.stopPropagation()}
          onFocus={() => {
            if (!expanded) {
              onExpand()
            }
          }}
        >
          <FieldLabelProvider value={labelId}>
            <KeyField
              editKey={`${group.name}:${group.primary[0]}`}
              expanded={expanded}
              info={group.primary[1]}
              placeholder={
                !primarySet && group.primary[1].in_credential_pool
                  ? t.settings.credentials.addedWithAuthAdd
                  : t.settings.credentials.pasteLabelKey(group.name)
              }
              // The row's name line already carries the Remove button for this key; a second one
              // trailing the field put two trash icons on the same row.
              removeControl={false}
              rowProps={rowProps}
              varKey={group.primary[0]}
            />
          </FieldLabelProvider>
        </div>

        {expanded && (
          <div className="grid gap-3 @2xl:col-span-2" onClick={e => e.stopPropagation()}>
            {description && (
              <p className="text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
                {description}
              </p>
            )}

            {group.advanced.map(([key, info]) => {
              const fieldLabel = isKeyVar(key, info)
                ? prettyName(key.replace(/(?:_API_KEY|_TOKEN|_KEY)$/i, ''))
                : friendlyFieldLabel(key, info)

              return (
                <ListRow
                  action={
                    <KeyField
                      editKey={`${group.name}:${key}`}
                      expanded={expanded}
                      info={info}
                      placeholder={credentialPlaceholder(key, info, fieldLabel)}
                      rowProps={rowProps}
                      varKey={key}
                    />
                  }
                  key={key}
                  title={fieldLabel}
                />
              )
            })}

            {docsUrl && <CredentialDocsLink href={docsUrl} />}
          </div>
        )}
      </div>
    </div>
  )
}

export function credentialRowLabel(varKey: string, info: EnvVarInfo): string {
  // A custom key has no catalog entry to name it: its env var name is the only identity, and
  // prettifying it merges MY_X_API_KEY / MY_X_TOKEN / MY_X into one label (or blanks `_TOKEN`).
  if (info.category === 'custom') {
    return varKey
  }

  if (isKeyVar(varKey, info)) {
    return prettyName(varKey.replace(/(?:_API_KEY|_TOKEN|_KEY)$/i, ''))
  }

  return prettyName(varKey)
}

interface CredentialKeyCardProps {
  expanded: boolean
  info: EnvVarInfo
  label: string
  onExpand: () => void
  onToggle: () => void
  placeholder: string
  rowProps: KeyRowProps
  /** See KeyField `stored`; defaults to `info.is_set`. */
  stored?: boolean
  varKey: string
}

interface ProviderKeyRowsProps {
  expanded: boolean
  group: ProviderKeyRowGroup
  onExpand: () => void
  onToggle: () => void
  rowProps: KeyRowProps
}

export interface ProviderKeyRowGroup {
  advanced: [string, EnvVarInfo][]
  description?: string
  docsUrl?: string
  hasAnySet: boolean
  name: string
  primary: [string, EnvVarInfo]
}
