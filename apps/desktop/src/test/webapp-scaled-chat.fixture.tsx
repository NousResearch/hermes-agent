import '@/app/redesign/tokens/index.css'
import '@/styles.css'
import '@/components/assistant-ui/thread/redesign.css'
import '@/app/redesign/portal-composer.css'

import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { useLayoutEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'

import { useComposerMetrics } from '@/app/chat/composer/hooks/use-composer-metrics'
import { ScrollToBottomButton } from '@/app/chat/scroll-to-bottom-button'
import { useStickyPromptClip } from '@/components/assistant-ui/thread/use-sticky-prompt-clip'
import { createBrowserZoom } from '@/lib/browser-zoom'
import { setThreadAtBottom } from '@/store/thread-scroll'

document.documentElement.dataset.shell = 'portal'
document.documentElement.classList.add('dark')
document.documentElement.style.setProperty('--dt-foreground', '#eef0f8')
document.documentElement.style.setProperty('--dt-background', '#0f1024')
document.documentElement.style.setProperty('--dt-card', '#171933')
document.documentElement.style.setProperty('--dt-border', 'rgba(255, 255, 255, 0.14)')

const params = new URLSearchParams(window.location.search)
const initialScale = Number(params.get('scale'))
const initialScroll = Number(params.get('scroll'))

const zoom = createBrowserZoom('/webapp-scaled-chat-test')

if (Number.isFinite(initialScale) && initialScale > 0) {
  zoom.setPercent(initialScale)
}

const SESSION_ID = 'scaled-chat'
setThreadAtBottom(false, SESSION_ID)

Object.assign(window, {
  hermesDesktop: { zoom },
  setTestZoom: zoom.setPercent
})

const LINES = Array.from({ length: 120 }, (_, index) => index + 1)

function ScaledChatStage() {
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const contentRef = useRef<HTMLDivElement | null>(null)
  const edgeRef = useRef<HTMLDivElement | null>(null)
  const composerDockRef = useRef<HTMLDivElement | null>(null)
  const composerRef = useRef<HTMLFormElement | null>(null)
  const composerSurfaceRef = useRef<HTMLDivElement | null>(null)
  const editorRef = useRef<HTMLDivElement | null>(null)

  useLayoutEffect(() => {
    const viewport = scrollRef.current

    if (viewport && Number.isFinite(initialScroll) && initialScroll > 0) {
      viewport.scrollTop = initialScroll
    }
  }, [])

  useStickyPromptClip({ contentRef, edgeRef, paneVisible: true, rows: 'fixture', scrollRef })
  const fit = useComposerMetrics({ composerDockRef, composerRef, composerSurfaceRef, editorRef, poppedOut: false })

  return (
    <div
      className="relative isolate flex h-full min-w-0 flex-col overflow-hidden bg-(--ui-chat-surface-background)"
      data-chat-surface=""
      data-fit-minimal={String(fit.minimal)}
    >
      <div
        className="relative min-h-0 max-w-full flex-1 overflow-hidden contain-[layout_paint]"
        data-slot="composer-bounds"
      >
        <div
          className="relative min-h-0 max-w-full overflow-hidden contain-[layout_paint]"
          style={{ height: 'var(--thread-viewport-height)' }}
        >
          <div className="size-full overflow-x-hidden overflow-y-auto" data-slot="aui_thread-viewport" ref={scrollRef}>
            <div
              className="mx-auto flex min-h-full w-full max-w-(--composer-width) flex-col px-6"
              data-slot="aui_thread-content"
              ref={contentRef}
            >
              <div className="flex min-w-0 flex-col" data-slot="aui_message-group">
                <div className="relative flex flex-col gap-4" data-slot="aui_turn-pair">
                  <div style={{ display: 'contents' }}>
                    <div
                      className="sticky z-40 flex flex-col self-end"
                      data-role="user"
                      data-slot="aui_user-message-root"
                    >
                      <div className="composer-human-message rounded-md px-3 py-2 text-sm text-foreground">
                        Synthetic user prompt for scaled chat verification.
                      </div>
                    </div>
                  </div>
                  <div className="flex min-w-0 flex-col gap-3" data-slot="aui_response-group">
                    {LINES.map(line => (
                      <p className="text-sm text-foreground" data-testid={`reply-line-${line}`} key={line}>
                        Synthetic response line {line}: verifying sticky clip alignment across UI scales.
                      </p>
                    ))}
                  </div>
                </div>
              </div>
              <div aria-hidden="true" className="shrink-0" style={{ height: 'var(--thread-last-message-clearance)' }} />
            </div>
          </div>
          <div
            aria-hidden="true"
            className="aui-sticky-prompt-edge hidden"
            data-slot="aui_sticky-prompt-edge"
            ref={edgeRef}
          />
        </div>
        <ScrollToBottomButton sessionId={SESSION_ID} />
      </div>
      <div
        className="pointer-events-none absolute bottom-0 left-1/2 z-30 -translate-x-1/2"
        data-redesigned-composer=""
        data-slot="composer-dock"
        ref={composerDockRef}
      >
        <form className="pointer-events-auto" data-slot="composer-root" ref={composerRef}>
          <div
            className="rounded-xl border border-border bg-card p-3"
            data-slot="composer-surface"
            ref={composerSurfaceRef}
            style={{ height: '140px' }}
          >
            <div ref={editorRef} style={{ minHeight: '28px' }}>
              Synthetic composer input
            </div>
          </div>
        </form>
      </div>
    </div>
  )
}

function FixtureApp() {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ScaledChatStage />
    </AssistantRuntimeProvider>
  )
}

createRoot(document.getElementById('root')!).render(<FixtureApp />)
