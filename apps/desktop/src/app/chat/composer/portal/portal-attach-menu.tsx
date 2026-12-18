import { useState } from 'react'

import { composerPanelCard } from '@/components/chat/composer-dock'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { FileText, FolderOpen, Link, MessageSquareText } from '@/lib/icons'
import { formatCombo } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { DESKTOP_BUTTON_ACTIONS, recordAction } from '@/store/desktop-metrics'

import { PromptSnippetsDialog } from '../context-menu'
import { useComposerAttachmentProviders } from '../contrib'
import { GHOST_ICON_BTN } from '../control-classes'
import { usePaneGatedMenu } from '../use-pane-gated-menu'

import { PORTAL_TIP_DELAY } from './tip'

interface PortalAttachMenuProps {
  advanced: boolean
  disabled: boolean
  onInsertText: (text: string) => void
  onOpenUrlDialog: () => void
  onPickFiles?: () => void
  onPickFilesOrPhotos?: () => void
  onPickFolders?: () => void
  onPickImages?: () => void
}

/**
 * The `+` menu. Simple mode offers what most people use — files/photos and a link — with the
 * drag-or-paste hint; Advanced adds the working folder and the directive tip. Plugin attachment
 * providers still contribute their rows, so folding the old menu never hides a capability.
 * Prompt snippets open the same dialog as the classic menu and append to the current draft.
 */
export function PortalAttachMenu({
  advanced,
  disabled,
  onInsertText,
  onOpenUrlDialog,
  onPickFiles,
  onPickFilesOrPhotos,
  onPickFolders,
  onPickImages
}: PortalAttachMenuProps) {
  const { t } = useI18n()
  const c = t.composer
  const providers = useComposerAttachmentProviders()
  const menu = usePaneGatedMenu()
  const pickFilesOrPhotos = onPickFilesOrPhotos ?? onPickFiles ?? onPickImages
  // Any row that can still do something keeps the menu open: Link never needs the OS picker, and
  // plugin providers and Advanced's Folder do not either, so a missing picker must not lock them.
  const anyAction = Boolean(pickFilesOrPhotos || onOpenUrlDialog || (advanced && onPickFolders) || providers.length)
  const [snippetsOpen, setSnippetsOpen] = useState(false)

  return (
    <>
      <DropdownMenu
        onOpenChange={open => {
          menu.setOpen(open)

          if (open && menu.paneVisible) {
            recordAction(DESKTOP_BUTTON_ACTIONS.composerAttach, 'click')
          }
        }}
        open={menu.open}
      >
        <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.addFilesOrLinks} placement="control">
          <DropdownMenuTrigger asChild>
            <Button
              aria-label={c.addFilesOrLinks}
              className={cn(GHOST_ICON_BTN, 'portal-composer-attach')}
              disabled={disabled || !anyAction}
              size="icon"
              type="button"
              variant="ghost"
            >
              <Codicon name="add" size="1rem" />
            </Button>
          </DropdownMenuTrigger>
        </Tip>
        <DropdownMenuContent
          align="start"
          className={cn('w-60', composerPanelCard)}
          onCloseAutoFocus={event => {
            if (!menu.paneVisible) {
              event.preventDefault()
            }
          }}
          side="top"
          sideOffset={6}
        >
          <DropdownMenuLabel className="px-2 pb-0.5 pt-0.5 text-ds-micro font-semibold uppercase tracking-wider text-(--ui-text-tertiary)">
            {c.attachLabel}
          </DropdownMenuLabel>
          <DropdownMenuItem disabled={!pickFilesOrPhotos} onSelect={pickFilesOrPhotos}>
            <FileText />
            <span>{c.filesAndPhotos}</span>
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={onOpenUrlDialog}>
            <Link />
            <span>{c.link}</span>
          </DropdownMenuItem>
          {advanced && (
            <DropdownMenuItem disabled={!onPickFolders} onSelect={onPickFolders}>
              <FolderOpen />
              <span>{c.folder}</span>
            </DropdownMenuItem>
          )}
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => setSnippetsOpen(true)}>
            <MessageSquareText />
            <span>{c.promptSnippets}</span>
          </DropdownMenuItem>
          {providers.length > 0 && <DropdownMenuSeparator />}
          {providers.map(provider => (
            <DropdownMenuItem key={provider.key} onSelect={() => void provider.run({ insertText: onInsertText })}>
              <Codicon name={provider.icon ?? 'plug'} size="0.875rem" />
              <span>{provider.label}</span>
            </DropdownMenuItem>
          ))}
          <DropdownMenuSeparator />
          <div className="px-2 py-1 text-ds-caption text-(--ui-text-secondary)" data-slot="portal-composer-attach-tip">
            {advanced ? c.attachTipAdvanced : c.attachTipSimple(formatCombo('mod+v'))}
          </div>
        </DropdownMenuContent>
      </DropdownMenu>
      <PromptSnippetsDialog onInsertText={onInsertText} onOpenChange={setSnippetsOpen} open={snippetsOpen} />
    </>
  )
}
