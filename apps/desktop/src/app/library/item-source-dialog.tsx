import './item-source.css'

import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  preventCloseButtonAutoFocus
} from '@/components/ui/dialog'
import { Skeleton } from '@/components/ui/skeleton'
import { ExternalLink, hostPathLabel } from '@/lib/external-link'
import { fmtDateTime } from '@/lib/time'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { type ItemSource, loadItemSource } from './item-source'
import { openItemSource, reuseItemRequest } from './item-source-actions'
import { $sourceItem } from './item-source-button'
import { chatOfItem, openItemChat } from './library-actions'
import { ItemThumb, itemTypeTag } from './library-collections'
import { useLibraryCopy } from './library-copy'
import { useLibrarySourceCopy } from './library-source-copy'

type SourceState = { source: ItemSource | null; status: 'failed' | 'loading' | 'ready' }

const LOADING: SourceState = { source: null, status: 'loading' }

function useItemSource(item: ArtifactRecord, chat: IndexedChat | undefined) {
  const [state, setState] = useState(LOADING)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()

    setState(LOADING)
    loadItemSource(item, chat, controller.signal).then(
      source => !controller.signal.aborted && setState({ source, status: 'ready' }),
      () => !controller.signal.aborted && setState({ source: null, status: 'failed' })
    )

    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the item and its owner, so a background index refresh does not read the chat again.
  }, [attempt, chat?.connectionId, chat?.profile, item.id])

  return { ...state, retry: () => setAttempt(count => count + 1) }
}

interface RelatedItemProps {
  chat: IndexedChat | undefined
  item: ArtifactRecord
  onOpen: (item: ArtifactRecord) => void
}

function RelatedItem({ chat, item, onOpen }: RelatedItemProps) {
  const body = (
    <>
      {item.kind === 'image' ? (
        <ItemThumb chat={chat} className="library-source-thumb" item={item} />
      ) : (
        <span className="library-source-tag">
          <span className="library-tag">{itemTypeTag(item)}</span>
        </span>
      )}
      <span className="library-source-name">{item.kind === 'link' ? hostPathLabel(item.value) : item.label}</span>
    </>
  )

  return (
    <li>
      {item.kind === 'link' ? (
        <ExternalLink className="library-source-item" href={item.href} title={item.value}>
          {body}
        </ExternalLink>
      ) : (
        <button className="library-source-item" onClick={() => onOpen(item)} type="button">
          {body}
        </button>
      )}
    </li>
  )
}

function Quote({ label, text }: { label: string; text: string }) {
  return (
    <section>
      <h3>{label}</h3>
      {/* Long messages scroll here, so the keyboard has to reach the box. */}
      <blockquote aria-label={label} dir="auto" role="region" tabIndex={0}>
        {text}
      </blockquote>
    </section>
  )
}

function SourceBody({ chat, onOpen, source }: Omit<RelatedItemProps, 'item'> & { source: ItemSource }) {
  const copy = useLibrarySourceCopy()

  return (
    <>
      {source.request?.text ? (
        <Quote label={copy.request} text={source.request.text} />
      ) : (
        <p className="library-source-note">{copy.noRequest}</p>
      )}
      {source.reply?.text && <Quote label={copy.reply} text={source.reply.text} />}
      <section>
        <h3>{copy.together}</h3>
        {source.related.length ? (
          <ul>
            {source.related.map(item => (
              <RelatedItem chat={chat} item={item} key={item.id} onOpen={onOpen} />
            ))}
          </ul>
        ) : (
          <p className="library-source-note">{copy.alone}</p>
        )}
      </section>
      {source.request?.text && (
        <p className="library-source-note">
          {copy.reuseHint}
          {source.request.hasAttachments && ` ${copy.reuseNoFiles}`}
        </p>
      )}
    </>
  )
}

interface ItemSourceContentProps extends RelatedItemProps {
  onClose: () => void
}

function ItemSourceContent({ chat, item, onClose, onOpen }: ItemSourceContentProps) {
  const copy = useLibrarySourceCopy()
  const library = useLibraryCopy()
  const navigate = useNavigate()
  const { retry, source, status } = useItemSource(item, chat)
  const request = source?.request?.text

  const leave = (action: () => void) => () => {
    onClose()
    action()
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle className="library-source-title">{item.label}</DialogTitle>
        <DialogDescription>
          {copy.from(chat?.title ?? item.sessionTitle, fmtDateTime.format(new Date(item.timestamp)))}
          {source?.toolName && ` · ${copy.tool(source.toolName)}`}
        </DialogDescription>
      </DialogHeader>
      <div className="library-source-body">
        {status === 'loading' ? (
          <div aria-busy="true" aria-label={copy.loading} className="library-source-loading" role="status">
            <Skeleton className="h-3 w-1/4" />
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-3 w-1/3" />
          </div>
        ) : status === 'failed' ? (
          <div className="library-source-failed" role="alert">
            <p>{copy.failed}</p>
            <Button onClick={retry} size="sm" variant="secondary">
              {library.retry}
            </Button>
          </div>
        ) : source ? (
          <SourceBody chat={chat} onOpen={other => leave(() => onOpen(other))()} source={source} />
        ) : (
          <p className="library-source-note">{copy.missing}</p>
        )}
      </div>
      <DialogFooter className="library-source-actions">
        {request && (
          <Button onClick={leave(() => void reuseItemRequest(item, chat, request))} variant="secondary">
            {copy.reuse}
          </Button>
        )}
        {source ? (
          <Button onClick={leave(() => void openItemSource(item, chat, source, navigate))}>{copy.goToMessage}</Button>
        ) : (
          <Button onClick={leave(() => openItemChat(item, chat, navigate))}>{library.openChat}</Button>
        )}
      </DialogFooter>
    </>
  )
}

interface ItemSourceDialogProps {
  chats: Record<string, IndexedChat>
  /** Open a related file or image from the Library. */
  onOpen: (item: ArtifactRecord) => void
}

/** Where one Library item came from: its request, the reply that delivered it and what else that
 *  request made, with the way to the original message and a draft of the same request. */
export function ItemSourceDialog({ chats, onOpen }: ItemSourceDialogProps) {
  const item = useStore($sourceItem)
  const close = () => $sourceItem.set(null)

  useEffect(() => close, [])

  return (
    <Dialog onOpenChange={open => !open && close()} open={item !== null}>
      {item && (
        <DialogContent className="library-source" onOpenAutoFocus={preventCloseButtonAutoFocus}>
          <ItemSourceContent chat={chatOfItem(chats, item)} item={item} key={item.id} onClose={close} onOpen={onOpen} />
        </DialogContent>
      )}
    </Dialog>
  )
}
