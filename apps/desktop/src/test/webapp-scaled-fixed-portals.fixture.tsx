import '@/styles.css'
import '@/app/chat/sidebar/portal/portal-sidebar-indicators.css'
import '@/app/shell/model-picker/model-picker-filters.css'

import { QueryClientProvider } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { ComposerDirectiveActions } from '@/app/chat/composer/directive-actions'
import { refChipElement } from '@/app/chat/composer/rich-editor'
import { ComposerTriggerPopover } from '@/app/chat/composer/trigger-popover'
import {
  PortalSubagentPopoverHost,
  scheduleSubagentPopoverOpen,
  subagentPopoverIdFor
} from '@/app/chat/sidebar/portal/portal-subagent-popover'
import { ModelPickerPortal } from '@/app/shell/model-picker/portal-layer'
import { GithubPrLink } from '@/components/assistant-ui/github-pr-link'
import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { FanMenu } from '@/components/ui/fan-menu'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { createBrowserZoom } from '@/lib/browser-zoom'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { GithubPrPreview } from '@/lib/github-pr-links'
import { queryClient } from '@/lib/query-client'
import { $sessions } from '@/store/session'
import { publishSessionState } from '@/store/session-states'
import { $subagentsBySession } from '@/store/subagents'
import { makeCwdSession } from '@/test/session-info'

const SUBAGENT_SESSION_ID = 'scaled-subagent-session'

const zoom = createBrowserZoom('/webapp-scaled-fixed-portals-test')

function previewData(number: number): GithubPrPreview {
  return {
    additions: 148,
    author: 'BearHuddleston',
    baseRef: 'main',
    bodyExcerpt: 'Fixes custom fixed-position portals under Webapp CSS zoom.',
    changedFiles: 8,
    deletions: 24,
    draft: false,
    headRef: 'fix/webapp-zoom-fixed-portals',
    isPrivate: false,
    merged: true,
    number,
    owner: 'NousResearch',
    repo: 'hermes-agent',
    state: 'merged',
    title: `PR #${number}: keep fixed portals anchored at every UI scale`,
    updatedAt: '2026-12-06T20:00:00Z',
    url: `https://github.com/NousResearch/hermes-agent/pull/${number}`
  }
}

Object.assign(window, {
  hermesDesktop: {
    api: async ({ path }: { path: string }) => {
      if (path.startsWith('/api/git/github-pr')) {
        const number = Number(new URLSearchParams(path.split('?')[1]).get('number')) || 165129

        return previewData(number)
      }

      throw new Error(`unhandled: ${path}`)
    },
    zoom
  },
  setTestZoom: zoom.setPercent
})

$sessions.set([makeCwdSession('/repo', { id: SUBAGENT_SESSION_ID, title: 'Delegating session' })])
publishSessionState(`rt-${SUBAGENT_SESSION_ID}`, {
  ...createClientSessionState(SUBAGENT_SESSION_ID),
  busy: true
})
$subagentsBySession.set({
  [`rt-${SUBAGENT_SESSION_ID}`]: [
    {
      filesRead: [],
      filesWritten: [],
      goal: 'Audit custom fixed portals across Blink and Gecko scales',
      id: 'sa-1',
      parentId: null,
      startedAt: 1,
      status: 'running',
      stream: [],
      taskCount: 1,
      taskIndex: 0,
      updatedAt: 2
    }
  ]
})

const TRIGGER_ITEMS = [
  { id: '/help', label: 'help', metadata: { command: '/help', display: '/help', group: 'Commands' }, type: 'slash' },
  {
    id: '/compact',
    label: 'compact',
    metadata: { command: '/compact', display: '/compact', group: 'Commands' },
    type: 'slash'
  },
  { id: '/clear', label: 'clear', metadata: { command: '/clear', display: '/clear', group: 'Commands' }, type: 'slash' }
]

const FAN_ITEMS = [
  { icon: <span>W</span>, id: 'wake', label: 'Wake word', onSelect: () => {} },
  { icon: <span>R</span>, id: 'read', label: 'Read aloud', onSelect: () => {} }
]

const FAN_HUB = { icon: <span>M</span>, id: 'mic', label: 'Voice', onSelect: () => {} }

function DirectiveEditorFixture() {
  const editorRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const editor = editorRef.current

    if (!editor || editor.querySelector('[data-ref-kind]')) {
      return
    }

    editor.replaceChildren(refChipElement('url', '`https://example.com/scaled`'))
  }, [])

  return (
    <div className="relative flex items-center gap-2 rounded border border-(--ui-stroke-tertiary) px-3 py-2">
      <div
        className="min-w-40"
        contentEditable
        data-testid="directive-editor"
        ref={editorRef}
        suppressContentEditableWarning
      />
      <ComposerDirectiveActions editorRef={editorRef} />
    </div>
  )
}

function ModelPickerFixture() {
  const pageAnchorRef = useRef<HTMLButtonElement | null>(null)
  const dialogAnchorRef = useRef<HTMLButtonElement | null>(null)
  const [pageOpen, setPageOpen] = useState(false)
  const [dialogOpen, setDialogOpen] = useState(false)
  const [dialogPortalOpen, setDialogPortalOpen] = useState(false)

  return (
    <div className="flex items-center gap-3">
      <button
        className="rounded border border-(--ui-stroke-secondary) px-2 py-1 text-xs"
        data-testid="mp-page-anchor"
        onClick={() => setPageOpen(open => !open)}
        ref={pageAnchorRef}
        type="button"
      >
        Page filter
      </button>
      <ModelPickerPortal
        anchorRef={pageAnchorRef}
        className="mp-menu"
        data-testid="mp-page-portal"
        layer="filter"
        open={pageOpen}
        variant="menu"
      >
        <div>Page filter menu</div>
      </ModelPickerPortal>

      <button
        className="rounded border border-(--ui-stroke-secondary) px-2 py-1 text-xs"
        data-testid="mp-open-dialog"
        onClick={() => setDialogOpen(true)}
        type="button"
      >
        Open ModelPicker Dialog
      </button>
      <Dialog
        onOpenChange={next => {
          setDialogOpen(next)

          if (!next) {
            setDialogPortalOpen(false)
          }
        }}
        open={dialogOpen}
      >
        <DialogContent>
          <DialogTitle>ModelPicker Portal Dialog</DialogTitle>
          <div className="py-3">
            <button
              className="rounded border border-(--ui-stroke-secondary) px-2 py-1 text-xs"
              data-testid="mp-dialog-anchor"
              onClick={() => setDialogPortalOpen(open => !open)}
              ref={dialogAnchorRef}
              type="button"
            >
              Dialog filter
            </button>
            <ModelPickerPortal
              anchorRef={dialogAnchorRef}
              className="mp-menu"
              data-testid="mp-dialog-portal"
              layer="filter"
              open={dialogPortalOpen}
              variant="menu"
            >
              <div>Dialog filter menu</div>
            </ModelPickerPortal>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  )
}

function Fixture() {
  const subagentRowRef = useRef<HTMLButtonElement | null>(null)
  const [triggerOpen, setTriggerOpen] = useState(false)

  return (
    <QueryClientProvider client={queryClient}>
      <I18nProvider configClient={null} initialLocale="en">
        <MemoryRouter>
          <RootTooltipProvider>
            <div className="flex h-full w-full bg-(--ui-chat-surface-background) text-foreground">
              <aside
                className="portal-sidebar flex w-60 shrink-0 flex-col border-r border-(--ui-stroke-tertiary) p-3"
                data-testid="sidebar"
              >
                <button
                  className="mt-20 rounded border border-(--ui-stroke-secondary) px-2 py-1.5 text-left text-xs"
                  data-testid="subagent-row"
                  onClick={() => {
                    if (subagentRowRef.current) {
                      scheduleSubagentPopoverOpen(
                        {
                          anchorEl: subagentRowRef.current,
                          popoverId: subagentPopoverIdFor(SUBAGENT_SESSION_ID),
                          sessionId: SUBAGENT_SESSION_ID
                        },
                        true
                      )
                    }
                  }}
                  ref={subagentRowRef}
                  type="button"
                >
                  Delegating session
                </button>
                <PortalSubagentPopoverHost />
              </aside>

              {/* CSS container-type: inline-size replicates the real chat column where Blink lags zoom. */}
              <main
                className="flex min-w-0 flex-1 flex-col justify-between p-6"
                style={{ containerType: 'inline-size' }}
              >
                <div className="flex items-center justify-between gap-4 pt-6">
                  <div data-testid="pr-link-mid">
                    See{' '}
                    <GithubPrLink
                      href="https://github.com/NousResearch/hermes-agent/pull/165129"
                      label="https://github.com/NousResearch/hermes-agent/pull/165129"
                      prRef={{
                        fragment: '',
                        number: 165129,
                        owner: 'NousResearch',
                        repo: 'hermes-agent',
                        subpath: ''
                      }}
                    />
                  </div>
                  <div data-testid="pr-link-edge">
                    <GithubPrLink
                      href="https://github.com/NousResearch/hermes-agent/pull/165130"
                      label="https://github.com/NousResearch/hermes-agent/pull/165130"
                      prRef={{
                        fragment: '',
                        number: 165130,
                        owner: 'NousResearch',
                        repo: 'hermes-agent',
                        subpath: ''
                      }}
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between gap-4">
                  <DirectiveEditorFixture />
                  <ModelPickerFixture />
                </div>

                <div className="flex items-end justify-between gap-4 pb-4">
                  <div
                    className="relative flex w-96 items-center justify-between rounded border border-(--ui-stroke-tertiary) px-3 py-2"
                    data-testid="trigger-anchor-block"
                  >
                    <button
                      className="rounded border border-(--ui-stroke-secondary) px-2 py-1 text-xs"
                      data-testid="toggle-trigger"
                      onClick={() => setTriggerOpen(open => !open)}
                      type="button"
                    >
                      Toggle completions
                    </button>
                    {triggerOpen ? (
                      <ComposerTriggerPopover
                        activeIndex={0}
                        items={TRIGGER_ITEMS}
                        kind="/"
                        listId="completions"
                        loading={false}
                        onHover={() => {}}
                        onPick={() => {}}
                      />
                    ) : null}
                  </div>

                  <div className="pr-2" data-testid="fan-holder">
                    <FanMenu direction="vertical" gap={4} hub={FAN_HUB} items={FAN_ITEMS} label="Voice controls" />
                  </div>
                </div>
              </main>
            </div>
          </RootTooltipProvider>
        </MemoryRouter>
      </I18nProvider>
    </QueryClientProvider>
  )
}

createRoot(window.document.getElementById('root')!).render(<Fixture />)
