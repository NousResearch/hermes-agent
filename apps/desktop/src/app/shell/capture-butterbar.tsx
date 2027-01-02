import { useStore } from '@nanostores/react'
import { type CSSProperties, useMemo } from 'react'
import { useNavigate } from 'react-router'

import { captureIcon } from '@/app/chat/right-rail/preview-capture-button'
import { showPreviewTab } from '@/app/chat/right-rail/show-preview-tab'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { type ButterbarItem, useButterbar } from '@/store/butterbar'
import { $unseenCaptures, type PageCapture } from '@/store/preview-captures'

const BUTTON = 'h-5 shrink-0 px-1.5 text-[0.6875rem] text-(--bb-link) hover:bg-(--bb-hover) hover:text-(--bb-link)'

function CaptureNotice({ capture: { site, stop, tabId, use } }: { capture: PageCapture }) {
  const copy = useI18n().t.preview.web
  const navigate = useNavigate()

  return (
    <li className="flex shrink-0 items-center gap-1" title={copy.captureAway[use](site)}>
      <Codicon className="shrink-0" name={captureIcon(use)} size="0.8125rem" />
      <span className="max-w-(--site-width) truncate">{copy.captureAway[use](site)}</span>
      <Button
        aria-label={`${copy.captureShow}: ${site}`}
        className={BUTTON}
        onClick={() => showPreviewTab(tabId, navigate)}
        size="sm"
        type="button"
        variant="ghost"
      >
        {copy.captureShow}
      </Button>
      <Button
        aria-label={`${copy.captureEnd}: ${site}`}
        className={BUTTON}
        onClick={stop}
        size="sm"
        type="button"
        variant="ghost"
      >
        {copy.captureEnd}
      </Button>
    </li>
  )
}

/** The pages in a call that the user left on: named, with the way back and the way to end it, on
 *  every page of the app. Not closeable, and no other notice takes its place. */
export function CaptureButterbar() {
  const captures = useStore($unseenCaptures)

  const item = useMemo<ButterbarItem | null>(
    () =>
      captures.length
        ? {
            holds: true,
            id: 'page-capture',
            node: (
              // The names give way first. When the buttons alone no longer fit, the row scrolls to them.
              <ul
                className="flex min-w-0 items-center gap-4 overflow-x-auto [scrollbar-width:none]"
                data-slot="page-captures"
                onWheel={event => event.currentTarget.scrollBy({ left: event.deltaY })}
                style={{ '--site-width': `max(5rem, calc(100vw / ${captures.length} - 14rem))` } as CSSProperties}
              >
                {captures.map(capture => (
                  <CaptureNotice capture={capture} key={capture.tabId} />
                ))}
              </ul>
            ),
            tone: 'danger'
          }
        : null,
    [captures]
  )

  useButterbar(item)

  return null
}
