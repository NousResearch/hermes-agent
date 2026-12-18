import { type ComponentProps, lazy, Suspense } from 'react'

import type { CapabilitiesView as CapabilitiesViewType } from '@/app/capabilities'
import type { ConnectorsTab as ConnectorsTabType } from '@/app/capabilities/connectors/connectors-tab'
import type { ToolsetConfigPanel as ToolsetConfigPanelType } from '@/app/settings/toolset-config-panel'
import type { ModelCatalogMenu as ModelCatalogMenuType } from '@/app/shell/model-catalog-menu'

const LazyCapabilitiesView = lazy(() =>
  import('@/app/capabilities').then(m => ({ default: m.CapabilitiesView }))
)
const LazyConnectorsTab = lazy(() =>
  import('@/app/capabilities/connectors/connectors-tab').then(m => ({ default: m.ConnectorsTab }))
)
const LazyToolsetConfigPanel = lazy(() =>
  import('@/app/settings/toolset-config-panel').then(m => ({ default: m.ToolsetConfigPanel }))
)
const LazyModelCatalogMenu = lazy(() =>
  import('@/app/shell/model-catalog-menu').then(m => ({ default: m.ModelCatalogMenu }))
)

export function CapabilitiesView(props: ComponentProps<typeof CapabilitiesViewType>) {
  return (
    <Suspense fallback={null}>
      <LazyCapabilitiesView {...props} />
    </Suspense>
  )
}

CapabilitiesView.supportsFixedConnection = true as const

export function ConnectorsTab(props: ComponentProps<typeof ConnectorsTabType>) {
  return (
    <Suspense fallback={null}>
      <LazyConnectorsTab {...props} />
    </Suspense>
  )
}

export function ToolsetConfigPanel(props: ComponentProps<typeof ToolsetConfigPanelType>) {
  return (
    <Suspense fallback={null}>
      <LazyToolsetConfigPanel {...props} />
    </Suspense>
  )
}

export function ModelCatalogMenu(props: ComponentProps<typeof ModelCatalogMenuType>) {
  return (
    <Suspense fallback={null}>
      <LazyModelCatalogMenu {...props} />
    </Suspense>
  )
}
