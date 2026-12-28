import { useEffect } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { desktopFsRequestRouteKey } from '@/lib/desktop-fs'
import { Clock } from '@/lib/icons'
import { isSamePath } from '@/lib/path-compare'
import { cn } from '@/lib/utils'
import { $restoredFile, openFileHistory } from '@/store/file-history'

interface FileHistoryButtonProps {
  className?: string
  filePath: string
  sessionId?: string
}

/** Opens the version history of the previewed file. */
export function FileHistoryButton({ className, filePath, sessionId }: FileHistoryButtonProps) {
  const label = useI18n().t.preview.versionHistory.title

  return (
    <Tip label={label}>
      <button
        aria-label={label}
        className={cn(
          'grid size-5 shrink-0 cursor-pointer place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring',
          className
        )}
        data-testid="file-history-trigger"
        onClick={() => openFileHistory({ path: filePath, storedId: sessionId })}
        type="button"
      >
        <Clock className="size-3.5" />
      </button>
    </Tip>
  )
}

/** Reads the file again after a restore, the way a disk change does: an open editor keeps its draft. */
export function useRestoredFileRefresh(filePath: string, sessionId: string | undefined, refresh: () => void): void {
  useEffect(
    () =>
      $restoredFile.listen(file => {
        if (
          file &&
          isSamePath(file.path, filePath) &&
          file.routeKey === desktopFsRequestRouteKey({ sessionScope: { sessionId } })
        ) {
          refresh()
        }
      }),
    [filePath, refresh, sessionId]
  )
}
