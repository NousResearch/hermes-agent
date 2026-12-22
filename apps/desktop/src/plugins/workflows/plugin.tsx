import {
  type HermesPlugin,
  host,
  PALETTE_AREA,
  type PaletteContribution,
  type RouteContribution,
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  type SidebarNavContribution,
  useValue,
  WorkflowPage
} from '@hermes/plugin-sdk'
import { Suspense } from 'react'

const path = '/workflows'

/** Remount the editor on an owner change so drafts and run selections stay with their gateway and profile. */
function ScopedPage() {
  const profile = useValue(host.state.profile) || 'default'
  const connection = useValue(host.state.connectionId) || 'local'
  return (
    <Suspense fallback={null}>
      <WorkflowPage connection={connection} key={JSON.stringify([connection, profile])} profile={profile} />
    </Suspense>
  )
}

const plugin: HermesPlugin = {
  id: 'workflows',
  name: 'Workflows',
  description: 'Build workflows, route events to agents, and review runs.',
  defaultEnabled: false,
  /** Expose the opt-in editor through the sidebar and command palette. */
  register(ctx) {
    ctx.registerMany([
      { id: 'page', area: ROUTES_AREA, data: { path } satisfies RouteContribution, render: () => <ScopedPage /> },
      {
        id: 'nav',
        area: SIDEBAR_NAV_AREA,
        order: 55,
        data: { codicon: 'type-hierarchy-sub', label: 'Workflows', path } satisfies SidebarNavContribution
      },
      {
        id: 'open',
        area: PALETTE_AREA,
        data: {
          id: 'workflows.open',
          label: 'Workflows: Open editor',
          keywords: ['webhook', 'workflow', 'graph'],
          run: () => host.navigate(path)
        } satisfies PaletteContribution
      }
    ])
  }
}

export default plugin
