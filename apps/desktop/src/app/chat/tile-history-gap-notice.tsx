import { Button } from '@/components/ui/button'
import type { SessionTile } from '@/store/session-states'
import { recoverTileSnapshot, type TileHistoryGap } from '@/store/tile-history-gap'

import { useTileHistoryGapCopy } from './tile-history-gap-copy'

/**
 * Shown over a tile whose replay-gap snapshot could not be fetched: its
 * transcript may be missing events while the chat still looks live. Offers a
 * snapshot reload in place; never moves focus or resends anything.
 */
export function TileHistoryGapNotice({ gap, tile }: { gap: TileHistoryGap; tile: SessionTile }) {
  const copy = useTileHistoryGapCopy()

  return (
    <div
      className="absolute inset-x-2 top-2 z-10 flex items-center justify-between gap-2 rounded-lg border border-(--ui-stroke-secondary) bg-(--ui-chat-surface-background) px-2 py-1 shadow-sm"
      data-slot="tile-history-gap"
      role="status"
    >
      <div className="min-w-0 text-[0.7rem] text-muted-foreground">{copy.notice}</div>
      <Button
        className="h-6 shrink-0 rounded-md px-2 text-[0.68rem]"
        disabled={gap.retrying}
        onClick={() => void recoverTileSnapshot(tile)}
        type="button"
        variant="outline"
      >
        {gap.retrying ? copy.reloading : copy.reload}
      </Button>
    </div>
  )
}
