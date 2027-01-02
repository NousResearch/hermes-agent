import { useRef } from 'react'
import { flushSync } from 'react-dom'

import { Button } from '@/components/ui/button'
import { PathText } from '@/components/ui/path-text'
import { PixelIcon } from '@/components/ui/pixel-icon'

import type { ArtifactFilter } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'
import { PageCard, PageSection, PageSectionHeader } from '../redesign/page-section'

import { chatOfItem } from './library-actions'
import { useLibraryTextCopy } from './library-text-copy'
import type { TextHit } from './library-text-search'
import type { LibraryTextSearch } from './use-library-text-search'

/** A result's own return key: the same file can also be a row in the list below, and a chat copied to
 *  another machine or profile lists the same path under the same id there. */
export const textHitKey = (hit: TextHit) => `text:${hit.machine}\n${hit.profile}\n${hit.item.id}`

interface LibraryTextResultsProps {
  chats: Record<string, IndexedChat>
  onOpen: (hit: TextHit) => void
  search: LibraryTextSearch
  tab: ArtifactFilter
}

/** Under a typed search on All and Files: the button that looks inside the listed text files, then
 *  its progress, what it found and what it could not search. */
export function LibraryTextResults({ chats, onOpen, search, tab }: LibraryTextResultsProps) {
  const copy = useLibraryTextCopy()
  const { available, phrase, scan } = search
  const actionRef = useRef<HTMLButtonElement>(null)

  const begin = () => {
    // The pressed button is replaced by the results' own; keep a keyboard user's place on it. Render
    // first so focus moves within the press, never a frame later when it could land on the page.
    flushSync(() => search.start())
    actionRef.current?.focus({ preventScroll: true })
  }

  if (!phrase || (tab !== 'all' && tab !== 'file') || (!available && !scan)) {
    return null
  }

  if (!scan) {
    return (
      <div className="library-text-bar">
        <Button onClick={begin} size="sm" variant="secondary">
          <PixelIcon name="search" />
          {copy.start(available)}
        </Button>
        <span>{copy.hint}</span>
      </div>
    )
  }

  const running = scan.status === 'running'
  const unsearched = scan.total - scan.done

  return (
    <PageSection aria-label={copy.title} className="library-section">
      <PageSectionHeader
        action={
          <Button onClick={running ? search.stop : search.start} ref={actionRef} size="sm" variant="secondary">
            {running ? copy.stop : copy.again}
          </Button>
        }
        title={
          <>
            {copy.title} <span className="library-section-count">{scan.hits.length}</span>
          </>
        }
      />
      <div className="library-text-bar">
        {/* Spoken once per state; the running count beside it is not. */}
        <span role="status">
          {running
            ? copy.running
            : scan.status === 'stopped'
              ? copy.stopped(scan.done, scan.total)
              : scan.hits.length
                ? copy.done(scan.done)
                : copy.none(phrase, scan.done)}
        </span>
        {running && <span className="tabular-nums">{copy.progress(scan.done, scan.total)}</span>}
        {scan.status === 'done' && unsearched > 0 && <span>{copy.limited(unsearched)}</span>}
      </div>
      {scan.hits.length > 0 && (
        <PageCard className="library-text-hits">
          <ul>
            {scan.hits.map(hit => (
              <li key={textHitKey(hit)}>
                <button
                  className="library-text-hit"
                  data-library-id={textHitKey(hit)}
                  onClick={() => onOpen(hit)}
                  type="button"
                >
                  <span className="library-text-hit-name">{hit.item.label}</span>
                  <span className="library-text-hit-excerpt" dir="auto">
                    {hit.excerpt.before}
                    <mark>{hit.excerpt.match}</mark>
                    {hit.excerpt.after}
                  </span>
                  <span className="library-text-hit-source">
                    <span className="library-text-hit-chat">
                      {chatOfItem(chats, hit.item)?.title ?? hit.item.sessionTitle}
                    </span>
                    <span aria-hidden>·</span>
                    <PathText path={hit.item.value} />
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </PageCard>
      )}
      {scan.problems.length > 0 && (
        <details className="library-text-problems">
          <summary>{copy.problems(scan.problems.length)}</summary>
          <ul>
            {scan.problems.map(({ item, reason }) => (
              <li key={item.id}>
                <PathText path={item.value} />
                <span>{copy.reasons[reason]}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </PageSection>
  )
}
