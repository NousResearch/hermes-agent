import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { chatOfItem } from './library-actions'
import { itemTypeTag } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { FileBody, type FileViewMode } from './library-file-body'
import { filePreviewKind, hasSourceView } from './library-file-kind'
import { useLibraryPreviewCopy } from './library-preview-copy'
import { BesideToggle, PreviewMeta, type PreviewSteps, StepButtons, stepKeys } from './library-preview-parts'

interface FilePreviewViewProps extends PreviewSteps {
  chats: Record<string, IndexedChat>
  backLabel: string
  onBack: () => void
  onDownload: (item: ArtifactRecord) => void
  onOpenChat: (item: ArtifactRecord) => void
  onOpenExternal: (item: ArtifactRecord) => void
}

/** A file shown in the Library (HADESK-96), with the image preview's header, steps and details. A
 *  document that is also text (Markdown, a web page, a table) switches between the two. */
export function FilePreviewView(props: FilePreviewViewProps) {
  const { backLabel, chats, index, items, onBack, onDownload, onIndex, onOpenChat, onOpenExternal } = props
  const copy = useLibraryCopy()
  const previewCopy = useLibraryPreviewCopy()
  const item = items[index]!
  const chat = chatOfItem(chats, item)
  const kind = filePreviewKind(item)
  const titleRef = useRef<HTMLHeadingElement>(null)
  const [mode, setMode] = useState<FileViewMode>('rendered')

  useEffect(() => titleRef.current?.focus({ preventScroll: true }), [])

  return (
    <div
      className="library-preview"
      data-slot={kind === 'markdown' ? 'library-markdown-preview' : 'library-file-preview'}
      onKeyDown={event => {
        if (event.key !== 'Escape') {
          stepKeys(event, props)
        } else if (!event.defaultPrevented && isTopEscapeLayer(ESCAPE_PRIORITY.overlay)) {
          event.preventDefault()
          onBack()
        }
      }}
      tabIndex={-1}
    >
      <div className="library-preview-head">
        <Button className="library-back" onClick={onBack} size="sm" variant="secondary">
          <PixelIcon name="chevron-left" />
          {backLabel}
        </Button>
        <div className="library-preview-title">
          <h1 className="library-preview-name" ref={titleRef} tabIndex={-1}>
            {item.label}
          </h1>
          <p>
            {itemTypeTag(item).toUpperCase()} · {copy.position(index + 1, items.length)}
          </p>
        </div>
        <div className="library-preview-steps">
          {hasSourceView(kind) && (
            <SegmentedControl<FileViewMode>
              onChange={setMode}
              options={[
                { id: 'rendered', label: previewCopy.rendered },
                { id: 'source', label: previewCopy.source }
              ]}
              value={mode}
            />
          )}
          <BesideToggle />
          <StepButtons
            index={index}
            items={items}
            next={previewCopy.nextFile}
            onIndex={onIndex}
            previous={previewCopy.previousFile}
          />
        </div>
      </div>

      {kind && (
        <FileBody chat={chat} item={item} key={item.id} kind={kind} mode={mode} onOpenExternal={onOpenExternal} />
      )}

      <PreviewMeta
        chat={chat}
        item={item}
        onDownload={onDownload}
        onOpenChat={onOpenChat}
        onOpenExternal={onOpenExternal}
      />
    </div>
  )
}
