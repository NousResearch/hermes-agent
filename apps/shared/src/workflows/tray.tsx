import { Tabs as TabsPrimitive } from 'radix-ui'
import { type ComponentProps, type ReactNode, useState } from 'react'

import { useWorkflowHost, type WorkflowHost } from './host'

export type TrayPanel = 'step' | 'test' | 'history'

export const TRAY_LABEL: Record<TrayPanel, string> = {
  step: 'Step settings',
  test: 'Test workflow',
  history: 'Run history'
}

/** Slide a scrollable inspector over the canvas while keeping the workspace dimensions stable. */
export function WorkflowTray({
  panel,
  stepTitle,
  children,
  close
}: {
  panel: TrayPanel | null
  stepTitle?: string
  children: ReactNode
  close: () => void
}) {
  const { Button } = useWorkflowHost()
  return (
    <aside
      aria-label={panel ? TRAY_LABEL[panel] : undefined}
      className="workflows-tray"
      data-open={Boolean(panel)}
      inert={!panel}
      onKeyDown={event => {
        if (event.key === 'Escape' && !event.defaultPrevented) {
          close()
        }
      }}
    >
      {panel && (
        <>
          <header className="workflows-actions workflows-tray-heading">
            <h2>{stepTitle ?? TRAY_LABEL[panel]}</h2>
            <Button
              aria-label="Close panel"
              className="workflows-close"
              icon
              onClick={close}
              title="Close panel (Esc)"
              type="button"
            >
              ×
            </Button>
          </header>
          <div className="workflows-tray-content">{children}</div>
        </>
      )}
    </aside>
  )
}

/** Use the host's tab styling with the editor's existing Radix keyboard navigation. */
export function InspectorTabList({
  component: List,
  children,
  ...props
}: ComponentProps<'div'> & {
  component: WorkflowHost['TabList']
}) {
  return (
    <TabsPrimitive.List {...props} asChild>
      <List>{children}</List>
    </TabsPrimitive.List>
  )
}

/** Attach selection and focus to a host trigger that supplies its own active styling. */
export function InspectorTab({
  component: Trigger,
  value,
  active,
  children
}: {
  component: WorkflowHost['Tab']
  value: string
  active: boolean
  children: ReactNode
}) {
  return (
    <TabsPrimitive.Trigger asChild value={value}>
      <Trigger active={active} value={value}>
        {children}
      </Trigger>
    </TabsPrimitive.Trigger>
  )
}

/** Keep one step panel visible while preserving draft text and test fixtures across tab changes. */
export function StepTrayTabs({
  settings,
  test,
  connections
}: {
  settings: ReactNode
  test: ReactNode
  connections: ReactNode
}) {
  const [active, setActive] = useState('settings')
  const { Tab, TabList } = useWorkflowHost()
  return (
    <TabsPrimitive.Root className="workflows-step-tabs" onValueChange={setActive} value={active}>
      <TabList aria-label="Step panels" className="workflows-tabs-list">
        <Tab active={active === 'settings'} value="settings">
          Settings
        </Tab>
        <Tab active={active === 'test'} value="test">
          Test
        </Tab>
        <Tab active={active === 'connections'} value="connections">
          Connections
        </Tab>
      </TabList>
      <TabsPrimitive.Content forceMount value="settings">
        {settings}
      </TabsPrimitive.Content>
      <TabsPrimitive.Content forceMount value="test">
        {test}
      </TabsPrimitive.Content>
      <TabsPrimitive.Content forceMount value="connections">
        {connections}
      </TabsPrimitive.Content>
    </TabsPrimitive.Root>
  )
}
