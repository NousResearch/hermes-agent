import type { ReactNode } from 'react'
import { Tabs as TabsPrimitive } from 'radix-ui'

import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

export type TrayPanel = 'step' | 'test' | 'schedule' | 'history'

export const TRAY_LABEL: Record<TrayPanel, string> = {
  step: 'Step settings', test: 'Test workflow', schedule: 'Schedule workflow', history: 'Run history'
}

/** Slide a scrollable inspector over the canvas while keeping the workspace dimensions stable. */
export function WorkflowTray({ panel, stepTitle, children, close }: {
  panel: TrayPanel | null; stepTitle?: string; children: ReactNode; close: () => void
}) {
  return <aside className="workflows-tray" inert={!panel} data-open={Boolean(panel)} aria-label={panel ? TRAY_LABEL[panel] : undefined}
    onKeyDown={event => {
      if (event.key === 'Escape' && !event.defaultPrevented) close()
    }}>
    {panel && <>
      <header className="workflows-actions workflows-tray-heading">
        <h2>{stepTitle ?? TRAY_LABEL[panel]}</h2>
        <button type="button" className="workflows-close" aria-label="Close panel" title="Close panel (Esc)" onClick={close}>×</button>
      </header>
      <div className="workflows-tray-content">{children}</div>
    </>}
  </aside>
}

/** Keep one step panel visible while preserving draft text and test fixtures across tab changes. */
export function StepTrayTabs({ settings, test, connections }: { settings: ReactNode; test: ReactNode; connections: ReactNode }) {
  return <Tabs defaultValue="settings" className="workflows-step-tabs">
    <TabsList aria-label="Step panels">
      <TabsTrigger value="settings">Settings</TabsTrigger>
      <TabsTrigger value="test">Test</TabsTrigger>
      <TabsTrigger value="connections">Connections</TabsTrigger>
    </TabsList>
    <TabsPrimitive.Content value="settings" forceMount>{settings}</TabsPrimitive.Content>
    <TabsPrimitive.Content value="test" forceMount>{test}</TabsPrimitive.Content>
    <TabsPrimitive.Content value="connections" forceMount>{connections}</TabsPrimitive.Content>
  </Tabs>
}
