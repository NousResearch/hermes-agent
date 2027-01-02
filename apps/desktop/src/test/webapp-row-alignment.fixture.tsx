import '@/styles.css'
import '@/app/redesign/tokens/index.css'
import '@/app/redesign/portal-controls.css'
import '@/app/redesign/page-section.css'
import '@/app/redesign/portal-status-bar.css'
import '@/app/settings/global-overviews.css'
import '@/app/agent-settings/agent-settings.css'

import {
  AssistantRuntimeProvider,
  type ThreadMessage,
  ThreadPrimitive,
  useExternalStoreRuntime
} from '@assistant-ui/react'
import { createRoot } from 'react-dom/client'
import { MemoryRouter } from 'react-router'

import { SwitchCollection } from '@/app/agent-settings/collection-page'
import { PageSearchShell } from '@/app/page-search-shell'
import { PageCard } from '@/app/redesign/page-section'
import { KeyField } from '@/app/settings/credential-key-ui'
import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { SystemMessage } from '@/components/assistant-ui/thread/system-message'
import { AgentOrb } from '@/components/ui/agent-orb'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { I18nProvider } from '@/i18n'
import { Zap } from '@/lib/icons'
import { $shellChoice, installShellAttribute } from '@/store/shell-variant'
import type { EnvVarInfo } from '@/types/hermes'

// The real rows with made-up contents; e2e/core/webapp-row-alignment.spec.ts measures where they land.
// Plugin rows and key fields stand in a real page, the keys in its card, whose own rules apply to them.

// `?rtl`: in Arabic, which turns the page around.
const rtl = new URLSearchParams(window.location.search).has('rtl')

installShellAttribute()
$shellChoice.set(true)

const noop = async () => {}

const NOTE = {
  content: [
    {
      text: "review:Self-improvement review: Skill 'meeting-notes' updated with the steps for naming files, choosing a folder and sending the summary to everyone who took part",
      type: 'text'
    }
  ],
  createdAt: new Date('2026-05-01T00:00:00.000Z'),
  id: 'note',
  metadata: { custom: {} },
  role: 'system'
} as unknown as ThreadMessage

function Note() {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages: [NOTE], onNew: noop })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadPrimitive.Messages components={{ Message: SystemMessage }} />
    </AssistantRuntimeProvider>
  )
}

const rowProps = {
  edits: {},
  onClear: noop,
  onReveal: noop,
  onSave: noop,
  revealed: {},
  saving: null,
  setEdits: () => {}
}

const envVar = (set: boolean) =>
  ({
    category: 'tool',
    description: '',
    is_password: true,
    is_set: set,
    redacted_value: set ? 'exa…7890' : null,
    url: null
  }) as EnvVarInfo

/** A picture of one flat colour, or (`clear`) one with nothing drawn on it. */
function picture(color: string): string {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 256
  const pen = canvas.getContext('2d')!

  if (color !== 'clear') {
    pen.fillStyle = color
    pen.fillRect(0, 0, 256, 256)
  }

  return canvas.toDataURL('image/png')
}

createRoot(document.getElementById('root')!).render(
  <I18nProvider configClient={null} initialLocale={rtl ? 'ar' : 'en'}>
    <MemoryRouter>
      <RootTooltipProvider>
        <main
          style={{
            background: 'rgb(16 16 20)',
            display: 'grid',
            gap: '2rem',
            maxWidth: '100%',
            padding: '1rem',
            width: '40rem'
          }}
        >
          <PageSearchShell>
            <SwitchCollection
              appWide={{
                description: 'On for every agent',
                items: [{ enabled: true, id: 'board', name: 'Board' }],
                onToggle: noop,
                title: 'App'
              }}
              bulkNoun="plugins"
              failed={false}
              items={[
                { enabled: true, id: 'notes', name: 'Notes', removable: true },
                { enabled: true, id: 'guard', name: 'Guard' },
                { enabled: false, id: 'invoices', name: 'Invoices', removable: true }
              ]}
              loading={false}
              onRemove={noop}
              onRetry={() => {}}
              onToggle={noop}
              onToggleAll={noop}
              searchPlaceholder="Search"
            />
            <PageCard>
              <div data-testid="keys" style={{ display: 'grid', gap: '1rem', width: '18rem' }}>
                <KeyField info={envVar(false)} revealable rowProps={rowProps} varKey="EMPTY_API_KEY" />
                <KeyField info={envVar(true)} revealable rowProps={rowProps} varKey="SAVED_API_KEY" />
              </div>
            </PageCard>
          </PageSearchShell>
          <div className="system-status-rows">
            <div data-slot="portal-system-status">
              <StatusbarControls
                items={[
                  {
                    icon: <Zap className="size-3" />,
                    id: 'speed',
                    label: '12 tok/s',
                    toggleLabel: 'Speed',
                    variant: 'text'
                  },
                  {
                    icon: <Zap className="size-3" />,
                    id: 'menu',
                    label: 'Smart',
                    menuContent: 'menu',
                    toggleLabel: 'Approvals',
                    variant: 'menu'
                  },
                  {
                    detail: '2:03',
                    id: 'timer',
                    label: 'Focused for',
                    rowIcon: <Zap className="size-3" />,
                    toggleLabel: 'Chat timer',
                    variant: 'text'
                  }
                ]}
                sidebar
              />
            </div>
          </div>
          <div data-testid="note">
            <Note />
          </div>
          <div style={{ display: 'flex', gap: '1rem' }}>
            <AgentOrb className="photo-dark" image={picture('rgb(16 16 20)')} size={64} />
            <AgentOrb className="photo-clear" image={picture('clear')} size={64} />
          </div>
        </main>
      </RootTooltipProvider>
    </MemoryRouter>
  </I18nProvider>
)
