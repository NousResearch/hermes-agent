import type { ReactNode } from 'react'

export type TrayPanel = 'step' | 'test' | 'schedule' | 'history'

export const TRAY_LABEL: Record<TrayPanel, string> = {
  step: 'Step settings', test: 'Test workflow', schedule: 'Schedule workflow', history: 'Run history'
}

/** Slide a scrollable inspector over the canvas while keeping the workspace dimensions stable. */
export function WorkflowTray({ panel, children, close }: { panel: TrayPanel | null; children: ReactNode; close: () => void }) {
  return <aside className="workflows-tray" inert={!panel} data-open={Boolean(panel)} aria-label={panel ? TRAY_LABEL[panel] : undefined}
    onKeyDown={event => {
      if (event.key === 'Escape' && !event.defaultPrevented) close()
    }}>
    {panel && <>
      <header className="workflows-actions workflows-tray-heading">
        <h2>{TRAY_LABEL[panel]}</h2>
        <button type="button" onClick={close}>Close panel</button>
      </header>
      <div className="workflows-tray-content">{children}</div>
    </>}
  </aside>
}
