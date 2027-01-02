import type { ReactNode } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { useLocalFile, useTranscriptOrigin } from '@/hooks/use-local-file'
import { useI18n } from '@/i18n'
import { FolderOpen } from '@/lib/icons'
import type { FileOrigin, LocalFile } from '@/lib/local-file'
import { pickRevealLabel } from '@/lib/reveal-label'
import { cn } from '@/lib/utils'
import { revealFile } from '@/store/file-actions'

/** "Show in Explorer" / "Show in Finder" / "Open containing folder", by this computer's OS. */
export function useRevealLabel(): string {
  const { fileMenu } = useI18n().t

  return pickRevealLabel(fileMenu.revealFinder, fileMenu.revealExplorer, fileMenu.revealFileManager)
}

interface ShowInFolderProps {
  className?: string
  /** Drawn instead of the folder icon (a labelled button). */
  children?: (label: string) => ReactNode
  path: string
}

function RevealButton({ children, className, file }: Omit<ShowInFolderProps, 'path'> & { file: LocalFile | null }) {
  const label = useRevealLabel()

  if (!file) {
    return null
  }

  const button = (
    <button
      aria-label={label}
      className={cn(
        'shrink-0 cursor-pointer text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring',
        !children && 'grid size-6 place-items-center rounded-md hover:bg-accent/55',
        className
      )}
      data-slot="show-in-folder"
      onClick={event => {
        event.preventDefault()
        event.stopPropagation()
        void revealFile(file.path)
      }}
      // A zoomed image pans on pointerdown.
      onPointerDown={event => event.stopPropagation()}
      type="button"
    >
      {children ? children(label) : <FolderOpen className="size-3.5" />}
    </button>
  )

  return children ? button : <Tip label={label}>{button}</Tip>
}

/** Shows a transcript file in the OS file manager. Draws nothing unless the file is on this computer. */
export function ShowInFolder({ path, ...props }: ShowInFolderProps) {
  return <RevealButton {...props} file={useLocalFile(path, useTranscriptOrigin())} />
}

/** The same button outside a transcript (Library, preview pane), where the caller knows the file's chat. */
export function ShowInFolderFrom({ origin, path, ...props }: ShowInFolderProps & { origin: FileOrigin }) {
  return <RevealButton {...props} file={useLocalFile(path, origin)} />
}
