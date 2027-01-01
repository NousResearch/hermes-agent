import { atom } from 'nanostores'
import type { MouseEvent } from 'react'

import { Button } from '@/components/ui/button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Tip } from '@/components/ui/tooltip'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { useLibrarySourceCopy } from './library-source-copy'

/** The item whose details are open, in the Library's item-source-dialog.tsx. */
export const $sourceItem = atom<ArtifactRecord | null>(null)

/** "Details" for one item, on any row or preview of any kind. */
export function ItemSourceButton({ className, item }: { className?: string; item: ArtifactRecord }) {
  const copy = useLibrarySourceCopy()

  return (
    <Tip label={copy.details}>
      <Button
        aria-label={copy.detailsOf(item.label)}
        className={className}
        onClick={(event: MouseEvent) => {
          event.stopPropagation()
          $sourceItem.set(item)
        }}
        size="icon-xs"
        variant="ghost"
      >
        <PixelIcon name="circle-info" />
      </Button>
    </Tip>
  )
}
