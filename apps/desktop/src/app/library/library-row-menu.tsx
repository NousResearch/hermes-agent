import { type ReactNode, useContext, useMemo } from 'react'

import { useRevealLabel } from '@/components/chat/show-in-folder'
import { ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { useLocalFile } from '@/hooks/use-local-file'
import { useI18n } from '@/i18n'
import { LinkPaneContext, openLink, urlSlugTitleLabel, useLinkTitle } from '@/lib/external-link'
import { Clock, FolderOpen } from '@/lib/icons'
import { isArtifactFilePath } from '@/lib/media'
import { revealFile } from '@/store/file-actions'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { downloadItem, itemOrigin, openFileItem } from './library-actions'
import { type LibraryCopy, useLibraryCopy } from './library-copy'
import { itemHasHistory, openItemHistory } from './library-versions'
import { useLibraryKeepContext } from './use-library-keep'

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
 *  item's whole path or URL and holds what that column's buttons do. */
export function LibraryRowMenu({ chat, item, onOpenChat }: RowMenuProps) {
  const copy = useLibraryCopy()
  const historyTitle = useI18n().t.preview.versionHistory.title
  const pane = useContext(LinkPaneContext)
  const keep = useLibraryKeepContext()
  const link = item.kind === 'link'
  const title = useLinkTitle(link ? item.href : null)
  const label = copy.itemActions(link ? title || urlSlugTitleLabel(item.href) : item.label)

  const items = (kit: MenuKit) => (
    <>
      <kit.Label>
        <span className="library-row-menu-location">{item.value}</span>
      </kit.Label>
      <kit.Separator />
      <CopyButton appearance={kit.copyAppearance} label={link ? copy.copyUrl : copy.copyPath} text={item.value} />
      {link
        ? renderActionItem(kit, {
            iconNode: <PixelIcon name="external-link" />,
            label: copy.openLink,
            onSelect: () => {
              keep?.noteOpened(item)
              openLink(item.href, { pane })
            }
          })
        : fileItems(kit, copy, item, chat)}
      {/* The location column's History button is hidden below 640, so the menu carries it. */}
      {itemHasHistory(item, chat) &&
        renderActionItem(kit, {
          iconNode: <Clock className="size-3.5" />,
          label: historyTitle,
          onSelect: () => openItemHistory(item, chat)
        })}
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
