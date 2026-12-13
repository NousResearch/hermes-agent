import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/components/assistant-ui/thread/redesign.css'

import {
  AssistantRuntimeProvider,
  MessagePrimitive,
  type ThreadMessage,
  ThreadPrimitive,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { atom } from 'nanostores'
import { createRoot } from 'react-dom/client'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { MESSAGE_PARTS_COMPONENTS } from '@/components/assistant-ui/thread/message-parts'
import { DelegateTool } from '@/components/assistant-ui/tool/delegate'
import { ToolRecordViewContext } from '@/components/assistant-ui/tool/fallback'
import { toolEntryDisclosureId } from '@/components/assistant-ui/tool/fallback-model'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { $displayTimestamps } from '@/store/display-timestamps'
import { $activeSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { upsertSubagent } from '@/store/subagents'
import { $toolDisclosureStates } from '@/store/tool-view'
import { portalTheme } from '@/themes/portal'

const params = new URLSearchParams(window.location.search)
const themeMode = params.get('theme') === 'light' ? 'light' : 'dark'
const shell = params.get('shell') === 'classic' ? 'classic' : 'portal'
const showTimestamps = params.get('timestamps') === '1'

if (shell === 'portal') {
  document.documentElement.dataset.shell = 'portal'
  $shellChoice.set(true)
} else {
  delete document.documentElement.dataset.shell
  $shellChoice.set(false)
}

document.documentElement.classList.toggle('dark', themeMode === 'dark')

const palette = (themeMode === 'dark' ? portalTheme.darkColors : portalTheme.colors) ?? portalTheme.colors
const rootStyle = document.documentElement.style
rootStyle.setProperty('--theme-foreground', palette.foreground)
rootStyle.setProperty('--theme-primary', palette.primary)
rootStyle.setProperty('--theme-secondary', palette.secondary)
rootStyle.setProperty('--theme-accent-soft', palette.accent)
rootStyle.setProperty('--theme-background-seed', palette.background)
rootStyle.setProperty('--theme-card-seed', palette.card)
rootStyle.setProperty('--theme-elevated-seed', palette.popover)
rootStyle.setProperty('--ui-base', palette.foreground)
rootStyle.setProperty('--background', palette.background)
rootStyle.setProperty('--foreground', palette.foreground)
rootStyle.setProperty('--card', palette.card)
rootStyle.setProperty('--card-foreground', palette.cardForeground)
rootStyle.setProperty('--border', palette.border)
rootStyle.setProperty('--muted-foreground', palette.mutedForeground)
rootStyle.setProperty('--destructive', palette.destructive)
rootStyle.setProperty('--ui-chat-surface-background', palette.background)
rootStyle.setProperty('--ui-text-primary', palette.foreground)
rootStyle.setProperty('--ui-text-secondary', palette.mutedForeground)
rootStyle.setProperty('--ui-text-tertiary', palette.mutedForeground)
rootStyle.setProperty('--ui-stroke-tertiary', palette.border)
rootStyle.setProperty('--ui-stroke-secondary', palette.border)

const customStyle = document.createElement('style')
customStyle.textContent = portalTheme.customCSS ?? ''
document.head.appendChild(customStyle)

const SESSION = 'tool-group-grid-containment'
$activeSessionId.set(SESSION)
$displayTimestamps.set(showTimestamps)

const LONG_CMD =
  'ENV_WORKSPACE_ROOT=/srv/workspaces/project-alpha/packages/pipeline-runner/scripts/verify-deployment-artifacts.sh --profile=staging-eu-west --output=/var/tmp/long-report-output-20261204.json'
const LONG_PATH =
  '/srv/workspaces/project-alpha/packages/pipeline-runner/src/components/extremely-long-module-filename-for-overflow-check.ts'
const LONG_TOKEN =
  'unbrokenidentifier0123456789abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789end'
const LONG_URL = `https://docs.example.invalid/ref/${LONG_TOKEN}`

const baseMeta = {
  custom: {},
  steps: [],
  unstable_annotations: [],
  unstable_data: [],
  unstable_state: null
}

const t0 = 1_796_400_000

const liveLongSummaryMsg = {
  content: [
    {
      args: { name: 'deployment-verification-workflow' },
      argsText: '{}',
      completedAt: t0 + 1,
      result: { success: true },
      timestamp: t0,
      toolCallId: 'live-long-1',
      toolName: 'skill_view',
      type: 'tool-call'
    },
    {
      args: { command: LONG_CMD },
      argsText: '{}',
      timestamp: t0 + 1,
      toolCallId: 'live-long-2',
      toolName: 'terminal',
      type: 'tool-call'
    }
  ],
  createdAt: new Date(t0 * 1000),
  id: 'msg-live-long',
  metadata: baseMeta,
  role: 'assistant',
  status: { type: 'running' }
} as unknown as ThreadMessage

const liveShortSummaryMsg = {
  content: [
    {
      args: { command: 'echo ready' },
      argsText: '{}',
      completedAt: t0 + 6,
      result: { exit_code: 0, stdout: 'ready' },
      timestamp: t0 + 5,
      toolCallId: 'live-short-1',
      toolName: 'terminal',
      type: 'tool-call'
    },
    {
      args: { command: LONG_CMD },
      argsText: '{}',
      timestamp: t0 + 6,
      toolCallId: 'live-short-2',
      toolName: 'terminal',
      type: 'tool-call'
    }
  ],
  createdAt: new Date((t0 + 5) * 1000),
  id: 'msg-live-short',
  metadata: baseMeta,
  role: 'assistant',
  status: { type: 'running' }
} as unknown as ThreadMessage

const settledLongSummaryMsg = {
  content: [
    {
      args: { name: 'deployment-verification-workflow-extended-checklist' },
      argsText: '{}',
      completedAt: t0 + 11,
      result: { success: true },
      timestamp: t0 + 10,
      toolCallId: 'settled-1',
      toolName: 'skill_view',
      type: 'tool-call'
    },
    {
      args: { path: LONG_PATH },
      argsText: '{}',
      completedAt: t0 + 13,
      result: { content: 'export const verified = true' },
      timestamp: t0 + 11,
      toolCallId: 'settled-2',
      toolName: 'read_file',
      type: 'tool-call'
    }
  ],
  createdAt: new Date((t0 + 10) * 1000),
  id: 'msg-settled-long',
  metadata: baseMeta,
  role: 'assistant',
  status: { reason: 'stop', type: 'complete' }
} as unknown as ThreadMessage

const expandedSearchPart = {
  args: { query: 'distributed consensus log compaction' },
  argsText: '{}',
  completedAt: t0 + 22,
  result: {
    results: [
      {
        snippet: 'Reference specification for snapshot streaming and log compaction.',
        title: LONG_URL,
        url: LONG_URL
      }
    ]
  },
  timestamp: t0 + 20,
  toolCallId: 'exp-search-1',
  toolName: 'web_search',
  type: 'tool-call'
} as const

const expandedTablePart = {
  args: { urls: ['https://docs.example.invalid/matrix'] },
  argsText: '{}',
  completedAt: t0 + 25,
  result: {
    content: [
      '| Service | Region | PrimaryEndpoint | SecondaryEndpoint | FailoverMode | LatencyP99 | Status |',
      '|---|---|---|---|---|---|---|',
      '| alpha-gateway | us-east-1 | alpha-primary-01.example.invalid | alpha-secondary-01.example.invalid | automatic | 42ms | healthy |'
    ].join('\n')
  },
  timestamp: t0 + 22,
  toolCallId: 'exp-table-2',
  toolName: 'web_extract',
  type: 'tool-call'
} as const

const expandedSearchAndTableMsg = {
  content: [expandedSearchPart, expandedTablePart],
  createdAt: new Date((t0 + 20) * 1000),
  id: 'msg-expanded-details',
  metadata: baseMeta,
  role: 'assistant',
  status: { reason: 'stop', type: 'complete' }
} as unknown as ThreadMessage

$toolDisclosureStates.set({
  'tool-run:msg-expanded-details:exp-search-1': true,
  [toolEntryDisclosureId('msg-expanded-details', expandedSearchPart)]: true,
  [toolEntryDisclosureId('msg-expanded-details', expandedTablePart)]: true
})

upsertSubagent(
  SESSION,
  {
    goal: 'Audit deployment artifacts across staging regions and compare manifest hashes',
    model: 'claude-sonnet-4-6',
    status: 'running',
    subagent_id: 'delegate-tool:del-fixture:0',
    task_index: 0,
    text: 'Checking staging manifests'
  },
  true,
  'subagent.thinking'
)
upsertSubagent(
  SESSION,
  {
    subagent_id: 'delegate-tool:del-fixture:0',
    task_index: 0,
    tool_name: 'terminal',
    tool_preview: LONG_CMD
  },
  false,
  'subagent.tool'
)

const sessionView: SessionView = {
  $awaitingResponse: atom(false),
  $busy: atom(false),
  $cwd: atom('/srv/workspaces/project-alpha'),
  $fast: atom(false),
  $lastVisibleIsUser: atom(false),
  $messages: atom<ChatMessage[]>([]),
  $messagesEmpty: atom(false),
  $model: atom(''),
  $provider: atom(''),
  $reasoningEffort: atom(''),
  $reasoningEffortPending: atom(false),
  $reasoningEffortWire: atom(''),
  $runtimeId: atom<string | null>(SESSION),
  $storedId: atom<string | null>(SESSION),
  $transcriptStoredId: atom<string | null>(SESSION),
  $turnStartedAt: atom<null | number>(null),
  kind: 'primary'
}

function FixtureAssistantMessage() {
  return (
    <MessagePrimitive.Root
      className="group flex w-full min-w-0 max-w-full flex-col gap-0 self-start overflow-hidden"
      data-role="assistant"
      data-slot="aui_assistant-message-root"
    >
      <div
        className="wrap-anywhere min-w-0 max-w-full overflow-hidden text-pretty text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground"
        data-slot="aui_assistant-message-content"
      >
        <MessagePrimitive.Parts components={MESSAGE_PARTS_COMPONENTS} />
      </div>
    </MessagePrimitive.Root>
  )
}

// A chat's work log is one row per call, live and settled (532a8133ae01); only a finished record
// shown outside a chat (a group room's log, `tool/record-rows.tsx`) still sums a run into the
// "N steps" summary line with its count, duration and chevron. `record` paints a case that way.
function CaseMessage({ id, message, record = false }: { id: string; message: ThreadMessage; record?: boolean }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: message.status?.type === 'running',
    messages: [message],
    onNew: async () => {}
  })

  return (
    <div className="mb-5" data-case={id}>
      <ToolRecordViewContext.Provider value={record}>
        <AssistantRuntimeProvider runtime={runtime}>
          <ThreadPrimitive.Messages
            components={{ AssistantMessage: FixtureAssistantMessage, UserMessage: () => null }}
          />
        </AssistantRuntimeProvider>
      </ToolRecordViewContext.Provider>
    </div>
  )
}

function ContainmentFixtureApp() {
  return (
    <RootTooltipProvider>
      <I18nProvider configClient={null} initialLocale="en">
        <SessionViewProvider value={sessionView}>
          <div
            className="relative isolate flex min-h-screen min-w-0 flex-col bg-(--ui-chat-surface-background)"
            data-chat-surface=""
          >
            <div className="size-full" data-slot="aui_thread-viewport">
              <div
                className="mx-auto flex w-full flex-col"
                data-slot="aui_thread-content"
                style={{ paddingBottom: '24px', paddingTop: '16px' }}
              >
                <CaseMessage id="live-long-summary" message={liveLongSummaryMsg} />
                <CaseMessage id="live-short-summary" message={liveShortSummaryMsg} />
                <CaseMessage id="settled-long-summary" message={settledLongSummaryMsg} record />
                <CaseMessage id="expanded-search-and-table" message={expandedSearchAndTableMsg} record />
                <div className="mb-5" data-case="delegate-live">
                  <div
                    className="wrap-anywhere min-w-0 max-w-full overflow-hidden text-pretty text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground"
                    data-slot="aui_assistant-message-content"
                  >
                    <DelegateTool
                      args={{
                        tasks: [
                          {
                            goal: 'Audit deployment artifacts across staging regions and compare manifest hashes'
                          }
                        ]
                      }}
                      result={undefined}
                      toolCallId="del-fixture"
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </SessionViewProvider>
      </I18nProvider>
    </RootTooltipProvider>
  )
}

createRoot(document.getElementById('root')!).render(<ContainmentFixtureApp />)
