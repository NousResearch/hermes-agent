import { type ReactNode, useMemo } from 'react'

import { useRevealLabel } from '@/components/chat/show-in-folder'
import { ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { useLocalFile } from '@/hooks/use-local-file'
import { FolderOpen } from '@/lib/icons'
import { isArtifactFilePath } from '@/lib/media'
import { revealFile } from '@/store/file-actions'
import type { IndexedChat } from '@/store/library-items'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { downloadItem, itemOrigin, openFileItem } from './library-actions'
import { type LibraryCopy, useLibraryCopy } from './library-copy'

interface RowMenuProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  onOpenChat: (item: ArtifactRecord) => void
}

/** "Show in Finder" for a file on this computer. The lookup runs only while the menu is open. */
function RevealItem({ chat, item, kit }: Omit<RowMenuProps, 'onOpenChat'> & { kit: MenuKit }) {
  const origin = useMemo(() => itemOrigin(item, chat), [chat, item])
  const file = useLocalFile(item.value, origin)
  const label = useRevealLabel()

  return file
    ? renderActionItem(kit, {
        iconNode: <FolderOpen className="size-3.5" />,
        label,
        onSelect: () => void revealFile(file.path)
      })
    : null
}

function fileItems(kit: MenuKit, copy: LibraryCopy, item: ArtifactRecord, chat: IndexedChat | undefined): ReactNode {
  return (
    <>
      {renderActionItem(kit, {
        iconNode: <PixelIcon name="external-link" />,
        label: copy.openFile,
        onSelect: () => void openFileItem(item, chat)
      })}
      {renderActionItem(kit, {
        iconNode: <PixelIcon name="download" />,
        label: copy.download,
        onSelect: () => void downloadItem(item, chat)
      })}
    </>
  )
}

/** A compact row's actions. The location column has no room there, so the menu is headed by the
 *  item's whole path and holds what that column's buttons do. */
export function LibraryRowMenu({ chat, item, onOpenChat }: RowMenuProps) {
  const copy = useLibraryCopy()
  const label = copy.itemActions(item.label)

  const items = (kit: MenuKit) => (
    <>
      <kit.Label>
        <span className="library-row-menu-location">{item.value}</span>
      </kit.Label>
      <kit.Separator />
      <CopyButton appearance={kit.copyAppearance} label={copy.copyPath} text={item.value} />
      {fileItems(kit, copy, item, chat)}
      {renderActionItem(kit, {
        iconNode: <PixelIcon name="message" />,
        label: copy.openChat,
        onSelect: () => onOpenChat(item)
      })}
      {/* Last: it appears once the file is found, and must not move a row under the finger. */}
      {isArtifactFilePath(item.value) && <RevealItem chat={chat} item={item} kit={kit} />}
    </>
  )

  return (
    <ActionsMenu ariaLabel={label} contentClassName="library-row-menu" items={items}>
      <Button aria-label={label} className="library-row-menu-trigger" size="icon-sm" type="button" variant="ghost">
        <Codicon name="ellipsis" size="1rem" />
      </Button>
    </ActionsMenu>
  )
}
