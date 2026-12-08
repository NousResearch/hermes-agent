import type { ReactNode } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, dropdownMenuRow, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'

interface ModelCatalogFooterProps {
  addCustomModelAction: string
  editModels: string
  footer: ReactNode
  onAddCustomModel: () => void
  onEditModels: () => void
  slugEntry: boolean
}

/**
 * The catalog's trailing rows. Curation belongs to the catalog, not one host:
 * wherever you can pick a model you can say which models you want, and the
 * shortlist is the same everywhere because it is one stored preference.
 */
export function ModelCatalogFooter({
  addCustomModelAction,
  editModels,
  footer,
  onAddCustomModel,
  onEditModels,
  slugEntry
}: ModelCatalogFooterProps) {
  return (
    <>
      <DropdownMenuSeparator className="mx-0" />
      {footer}
      <DropdownMenuItem
        className={cn(dropdownMenuRow, 'text-(--ui-text-tertiary)', slugEntry && 'text-foreground')}
        onSelect={event => {
          event.preventDefault()
          onAddCustomModel()
        }}
      >
        <Codicon name="add" size="0.75rem" />
        {addCustomModelAction}
      </DropdownMenuItem>
      <DropdownMenuItem className={cn(dropdownMenuRow, 'text-(--ui-text-tertiary)')} onSelect={onEditModels}>
        <Codicon name="settings-gear" size="0.75rem" />
        {editModels}
      </DropdownMenuItem>
    </>
  )
}
