import type { MutableRefObject, ReactNode } from 'react'

import { Slot as ContribSlot } from '@/contrib/react/slot'
import { cn } from '@/lib/utils'
import type { ComposerAttachment } from '@/store/composer'

import { AttachmentList } from '../attachments'
import { type CompactControlsSheetState, ComposerCompactKeyboardControlsButton } from '../compact-controls-sheet'
import { COMPOSER_AREAS } from '../contrib'
import { ComposerModelRow } from '../controls'

interface ClassicComposerBodyProps {
  attachments: ComposerAttachment[]
  busy: boolean
  compactDisabled: boolean
  clearDraft: () => void
  compactSheet: CompactControlsSheetState
  contextMenu: ReactNode
  controls: ReactNode
  cwd?: null | string
  disabled: boolean
  draftRef: MutableRefObject<string>
  guidedChat: boolean
  input: ReactNode
  inputRowClass: string
  model: Parameters<typeof ComposerModelRow>[0]['model']
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  onRemoveAttachment?: (id: string) => void
  onRestorePastedText?: (attachment: ComposerAttachment) => Promise<void>
  profile?: null | string
  redesigned: boolean
  sessionId?: null | string
}

/**
 * Classic's composer body, lifted out of ChatBar so the Portal branch does not grow the already
 * long function. It is the SAME tree in the SAME order as before the redesign split.
 */
export function ClassicComposerBody({
  attachments,
  busy,
  compactDisabled,
  clearDraft,
  compactSheet,
  contextMenu,
  controls,
  cwd,
  disabled,
  draftRef,
  guidedChat,
  input,
  inputRowClass,
  model,
  onChangeCwd,
  onRemoveAttachment,
  onRestorePastedText,
  profile,
  redesigned,
  sessionId
}: ClassicComposerBodyProps) {
  return (
    <>
      <ComposerModelRow
        busy={busy}
        clearDraft={clearDraft}
        compactSheet={compactSheet}
        cwd={cwd}
        disabled={disabled}
        draftRef={draftRef}
        guidedChat={guidedChat}
        model={model}
        onChangeCwd={onChangeCwd}
        profile={profile}
        redesigned={redesigned}
        sessionId={sessionId}
      />
      {attachments.length > 0 && <AttachmentList attachments={attachments} onRemove={onRemoveAttachment} onRestorePastedText={onRestorePastedText} />}
      <div className={inputRowClass}>
        <div
          className={cn(
            'flex gap-(--composer-control-gap) [grid-area:menu]',
            redesigned ? 'items-center self-center' : 'translate-y-[3px] items-start self-start'
          )}
          data-slot="composer-leading-actions"
        >
          {contextMenu}
          <ComposerCompactKeyboardControlsButton
            active={compactSheet.enabled}
            disabled={compactDisabled}
            onOpen={compactSheet.openSheet}
            profile={profile}
          />
          <ContribSlot area={COMPOSER_AREAS.leading} />
        </div>
        <div className="min-w-0 [grid-area:input]">{input}</div>
        <div
          className="flex min-w-0 items-center justify-end gap-(--composer-control-gap) [grid-area:controls]"
          data-slot="composer-trailing-actions"
        >
          <ContribSlot area={COMPOSER_AREAS.actions} />
          {controls}
        </div>
      </div>
      <ContribSlot area={COMPOSER_AREAS.bottom} />
    </>
  )
}
