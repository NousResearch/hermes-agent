import { compactNumber } from '@hermes/shared'
import { useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { ChevronRight, Search, X } from '@/lib/icons'
import { cn } from '@/lib/utils'

import {
  type CategoryCheckState,
  categoryCheckState,
  categoryKey,
  type SkillCategory,
  type SkillCategoryGroup,
  type SkillCategoryGrouping
} from './skills-category-groups'

interface CatalogCategoryGroupsProps {
  grouping: SkillCategoryGrouping
  selected: string[]
  onToggle: (values: string[]) => void
  onClear: () => void
}

const Checkbox = ({ state }: { state: CategoryCheckState }) => (
  <span
    aria-hidden
    className={
      state === 'unchecked'
        ? 'flex size-4 shrink-0 items-center justify-center rounded-[4px] border-[1.5px] border-input bg-transparent'
        : 'flex size-4 shrink-0 items-center justify-center rounded-[4px] border-[1.5px] border-primary bg-primary text-primary-foreground'
    }
  >
    {state === 'checked' && <Codicon name="check" size="0.75rem" />}
    {state === 'mixed' && <span className="h-0.5 w-2 rounded-full bg-primary-foreground" />}
  </span>
)

function CategoryRow({
  category,
  checked,
  onToggle,
  className
}: {
  category: SkillCategory
  checked: boolean
  onToggle: () => void
  className?: string
}) {
  return (
    <button
      aria-checked={checked}
      aria-label={category.label}
      className={cn(
        'flex h-8 w-full items-center gap-2.5 rounded-md px-2 py-1.5 text-start transition-colors hover:bg-(--chrome-action-hover)',
        className
      )}
      onClick={onToggle}
      role="checkbox"
      type="button"
    >
      <Checkbox state={checked ? 'checked' : 'unchecked'} />
      <span className="min-w-0 flex-1 truncate text-sm font-medium leading-5">{category.label}</span>
      <span className="shrink-0 font-mono text-xs leading-4 text-(--ui-text-tertiary)">
        {compactNumber(category.count)}
      </span>
    </button>
  )
}

function SearchRow({
  category,
  checked,
  onToggle
}: {
  category: SkillCategory
  checked: boolean
  onToggle: () => void
}) {
  return (
    <button
      aria-checked={checked}
      aria-label={category.label}
      className="flex min-h-11 w-full items-center gap-2.5 rounded-md px-2 py-1 text-start transition-colors hover:bg-(--chrome-action-hover)"
      onClick={onToggle}
      role="checkbox"
      type="button"
    >
      <span aria-hidden className="size-4 shrink-0" />
      <Checkbox state={checked ? 'checked' : 'unchecked'} />
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="truncate text-sm font-medium leading-5">{category.label}</span>
        <span className="truncate text-xs leading-4 text-(--ui-text-tertiary)">{category.parent}</span>
      </span>
      <span className="shrink-0 font-mono text-xs leading-4 text-(--ui-text-tertiary)">
        {compactNumber(category.count)}
      </span>
    </button>
  )
}

function GroupSection({
  expanded,
  group,
  onToggleCategory,
  onToggleExpand,
  onToggleParent,
  selected
}: {
  expanded: boolean
  group: SkillCategoryGroup
  onToggleCategory: (category: SkillCategory) => void
  onToggleExpand: () => void
  onToggleParent: () => void
  selected: string[]
}) {
  const { t } = useI18n()
  const [showAll, setShowAll] = useState(false)
  const state = categoryCheckState(group.values, selected)
  const visible = showAll ? group.categories : group.categories.slice(0, 5)

  return (
    <div>
      <div className="flex h-8 items-center gap-2.5 rounded-md px-2 py-1.5 hover:bg-(--chrome-action-hover)">
        <button
          aria-expanded={expanded}
          aria-label={group.label}
          className="grid size-4 shrink-0 place-items-center rounded-sm text-(--ui-text-tertiary) transition-colors hover:text-(--ui-text-primary)"
          onClick={onToggleExpand}
          onKeyDown={event => {
            if (event.key === 'ArrowRight' && !expanded) {
              event.preventDefault()
              onToggleExpand()
            } else if (event.key === 'ArrowLeft' && expanded) {
              event.preventDefault()
              onToggleExpand()
            }
          }}
          type="button"
        >
          <ChevronRight className={cn('size-3.5 transition-transform', expanded && 'rotate-90')} />
        </button>
        <button
          aria-checked={state === 'checked' ? true : state === 'mixed' ? 'mixed' : false}
          aria-label={group.label}
          className={
            state === 'unchecked'
              ? 'grid size-4 shrink-0 place-items-center rounded-[4px] border-[1.5px] border-input bg-transparent'
              : 'grid size-4 shrink-0 place-items-center rounded-[4px] border-[1.5px] border-primary bg-primary text-primary-foreground'
          }
          onClick={onToggleParent}
          role="checkbox"
          type="button"
        >
          {state === 'checked' && <Codicon name="check" size="0.75rem" />}
          {state === 'mixed' && <span className="h-0.5 w-2 rounded-full bg-primary-foreground" />}
        </button>
        <button
          className="flex min-w-0 flex-1 items-center gap-2.5 text-start"
          onClick={onToggleExpand}
          type="button"
        >
          <span className={cn('min-w-0 flex-1 truncate text-sm leading-5', expanded ? 'font-semibold' : 'font-medium')}>
            {group.label}
          </span>
          <span className="shrink-0 font-mono text-xs leading-4 text-(--ui-text-tertiary)">
            {compactNumber(group.count)}
          </span>
        </button>
      </div>
      {expanded && (
        <div className="flex flex-col">
          {visible.map(category => (
            <CategoryRow
              category={category}
              checked={categoryCheckState(category.values, selected) === 'checked'}
              className="ps-10"
              key={category.key}
              onToggle={() => onToggleCategory(category)}
            />
          ))}
          {!showAll && group.categories.length > visible.length && (
            <Button
              className="h-8 justify-start ps-[66px] pe-2 text-[13px] font-semibold leading-[18px]"
              onClick={() => setShowAll(true)}
              size="inline"
              variant="link"
            >
              {t.catalog.showAllCategories(group.categories.length)}
            </Button>
          )}
        </div>
      )}
    </div>
  )
}

export interface CategoryChipRow {
  value: string
  label: string
  values: readonly string[]
}

/** The Filters-menu Category group: grouped/searchable for long skills lists, chips otherwise. */
export function CatalogCategoryFacet({
  grouping,
  onCategory,
  rows,
  selected
}: {
  grouping: SkillCategoryGrouping | null
  onCategory: (value: string | readonly string[] | null) => void
  rows: CategoryChipRow[]
  selected: string[]
}) {
  const { t } = useI18n()

  if (grouping && grouping.total > 10) {
    return (
      <CatalogCategoryGroups
        grouping={grouping}
        onClear={() => onCategory(null)}
        onToggle={values => onCategory(values)}
        selected={selected}
      />
    )
  }

  if (!rows.length) {
    return null
  }

  return (
    <div className="flex flex-col gap-2">
      <span className="text-xs text-(--ui-text-tertiary)">{t.catalog.category}</span>
      <div className="flex flex-wrap gap-1.5">
        {rows.map(row => {
          const active = row.values.every(value => selected.includes(value))

          return (
            <Button
              aria-pressed={active}
              key={row.value}
              onClick={() => onCategory(row.values)}
              size="xs"
              variant={active ? 'default' : 'outline'}
            >
              {row.label}
            </Button>
          )
        })}
      </div>
    </div>
  )
}

/** Grouped skills categories with inline search, shown only for long category lists. */
export function CatalogCategoryGroups({ grouping, selected, onToggle, onClear }: CatalogCategoryGroupsProps) {
  const { t } = useI18n()
  const c = t.catalog
  const [query, setQuery] = useState('')
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set())

  const matches = useMemo(() => {
    const needle = categoryKey(query)

    if (!needle) {
      return []
    }

    return grouping.categories.filter(
      category =>
        categoryKey(category.label).includes(needle) ||
        category.values.some(value => categoryKey(value).includes(needle))
    )
  }, [grouping, query])

  const selectCategory = (category: SkillCategory) => onToggle(category.values)
  const toggleGroup = (group: SkillCategoryGroup) => {
    setExpanded(current => {
      const next = new Set(current)
      if (next.has(group.label)) {
        next.delete(group.label)
      } else {
        next.add(group.label)
      }
      return next
    })
  }

  return (
    <div className="flex flex-col gap-2" data-catalog-category-groups>
      <div className="flex items-center justify-between gap-3">
        <span className="text-[13px] font-medium leading-[18px] text-(--ui-text-tertiary)">{c.category}</span>
        {selected.length > 0 && (
          <Button onClick={onClear} size="inline" variant="link">
            {t.common.clear}
          </Button>
        )}
      </div>
      {grouping.total > 10 && (
        <div className="flex h-9 items-center gap-2 rounded-lg border border-input bg-transparent px-2.5 py-1.5 focus-within:ring-2 focus-within:ring-ring/50">
          <Search aria-hidden className="size-4 shrink-0 text-(--ui-text-tertiary)" />
          <input
            aria-label={c.searchCategories}
            className="min-w-0 flex-1 bg-transparent text-sm leading-5 outline-none placeholder:text-(--ui-text-tertiary)"
            onChange={event => setQuery(event.target.value)}
            placeholder={c.searchCategories}
            value={query}
          />
          {query.length > 0 && (
            <button
              aria-label={c.clearSearch}
              className="grid size-4 shrink-0 place-items-center rounded-sm text-(--ui-text-tertiary) hover:text-(--ui-text-primary)"
              onClick={() => setQuery('')}
              type="button"
            >
              <X className="size-3.5" />
            </button>
          )}
        </div>
      )}
      {query.trim() ? (
        matches.length > 0 ? (
          <div className="flex flex-col gap-0.5">
            {matches.map(category => (
              <SearchRow
                category={category}
                checked={categoryCheckState(category.values, selected) === 'checked'}
                key={category.key}
                onToggle={() => selectCategory(category)}
              />
            ))}
          </div>
        ) : (
          <p className="px-2 py-3 text-sm leading-5 text-(--ui-text-tertiary)">
            {c.noCategoryMatches(query.trim())}{' '}
            <Button onClick={() => setQuery('')} size="inline" variant="link">
              {c.clearSearch}
            </Button>
          </p>
        )
      ) : (
        <div className="flex flex-col gap-0.5">
          {grouping.groups.map(group => (
            <GroupSection
              expanded={expanded.has(group.label)}
              group={group}
              key={group.label}
              onToggleCategory={selectCategory}
              onToggleExpand={() => toggleGroup(group)}
              onToggleParent={() => onToggle(group.values)}
              selected={selected}
            />
          ))}
        </div>
      )}
    </div>
  )
}
