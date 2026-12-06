import { type ComponentProps, type ReactNode, useState } from 'react'
import { Tabs as TabsPrimitive } from 'radix-ui'

import { type WorkflowHost, useWorkflowHost } from './host'

export type TrayPanel = 'step' | 'test' | 'history'

export const TRAY_LABEL: Record<TrayPanel, string> = {
  step: 'Step settings', test: 'Test workflow', history: 'Run history'
}

/** Slide a scrollable inspector over the canvas while keeping the workspace dimensions stable. */
export function WorkflowTray({ panel, stepTitle, children, close }: {
  panel: TrayPanel | null; stepTitle?: string; children: ReactNode; close: () => void
}) {
  const { Button } = useWorkflowHost()
  return <aside className="workflows-tray" inert={!panel} data-open={Boolean(panel)} aria-label={panel ? TRAY_LABEL[panel] : undefined}
    onKeyDown={event => {
      if (event.key === 'Escape' && !event.defaultPrevented) close()
    }}>
    {panel && <>
      <header className="workflows-actions workflows-tray-heading">
        <h2>{stepTitle ?? TRAY_LABEL[panel]}</h2>
        <Button type="button" icon className="workflows-close" aria-label="Close panel" title="Close panel (Esc)" onClick={close}>×</Button>
      </header>
      <div className="workflows-tray-content">{children}</div>
    </>}
  </aside>
}

/** Use the host's tab styling with the editor's existing Radix keyboard navigation. */
export function InspectorTabList({ component: List, children, ...props }: ComponentProps<'div'> & {
  component: WorkflowHost['TabList']
}) {
  return <TabsPrimitive.List {...props} asChild><List>{children}</List></TabsPrimitive.List>
}

/** Attach selection and focus to a host trigger that supplies its own active styling. */
export function InspectorTab({ component: Trigger, value, active, children }: {
  component: WorkflowHost['Tab']
  value: string; active: boolean; children: ReactNode
}) {
  return <TabsPrimitive.Trigger value={value} asChild><Trigger value={value} active={active}>{children}</Trigger></TabsPrimitive.Trigger>
}

/** Keep one step panel visible while preserving draft text and test fixtures across tab changes. */
export function StepTrayTabs({ settings, test, connections }: { settings: ReactNode; test: ReactNode; connections: ReactNode }) {
  const [active, setActive] = useState('settings')
  const { Tab, TabList } = useWorkflowHost()
  return <TabsPrimitive.Root value={active} onValueChange={setActive} className="workflows-step-tabs">
    <TabList className="workflows-tabs-list" aria-label="Step panels">
      <Tab value="settings" active={active === 'settings'}>Settings</Tab>
      <Tab value="test" active={active === 'test'}>Test</Tab>
      <Tab value="connections" active={active === 'connections'}>Connections</Tab>
    </TabList>
    <TabsPrimitive.Content value="settings" forceMount>{settings}</TabsPrimitive.Content>
    <TabsPrimitive.Content value="test" forceMount>{test}</TabsPrimitive.Content>
    <TabsPrimitive.Content value="connections" forceMount>{connections}</TabsPrimitive.Content>
  </TabsPrimitive.Root>
}
