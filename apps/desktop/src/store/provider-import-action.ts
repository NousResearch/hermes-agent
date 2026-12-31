import { importCustomEndpoints } from '@/api/config'
import { translateNow as t } from '@/i18n'
import { importProtocols, parseProviderImport } from '@/lib/provider-import'

import { confirm } from './confirm'
import { registryConnectionKind } from './connection-registry-state'
import { activeGatewayConnectionId } from './gateway'
import { notify } from './notifications'
import { $activeGatewayProfile } from './profile'

function rejectImport(): void {
  notify({
    kind: 'error',
    title: t('settings.customEndpoints.importTitle'),
    message: t('settings.customEndpoints.importFailed')
  })
}

export async function requestProviderImport(encoded: string): Promise<void> {
  const draft = parseProviderImport(encoded)
  const connectionId = activeGatewayConnectionId()
  const profile = $activeGatewayProfile.get()
  // No ambient gateway fallback. Never transfer a link's key to an SSH or hosted backend.
  if (!draft || !connectionId || registryConnectionKind(connectionId) !== 'local' || !profile) {
    return rejectImport()
  }
  const accepted = await confirm({
    title: t('settings.customEndpoints.importTitle'),
    description: t('settings.customEndpoints.importHint'),
    details: [
      {
        label: t('settings.customEndpoints.fields.endpointUrl'),
        value: draft.baseUrl
      },
      { label: t('settings.customEndpoints.importProfile'), value: profile },
      {
        label: 'API',
        value: draft.protocols.map(p => importProtocols[p]).join(', ')
      }
    ],
    confirmLabel: t('settings.customEndpoints.importButton')
  })
  if (!accepted) {
    return
  }
  if (
    connectionId !== activeGatewayConnectionId() ||
    registryConnectionKind(connectionId) !== 'local' ||
    profile !== $activeGatewayProfile.get()
  ) {
    return rejectImport()
  }

  try {
    const result = await importCustomEndpoints(draft, {
      connectionId,
      profile
    })
    notify({
      kind: 'success',
      title: t('settings.customEndpoints.importSuccess'),
      message: result.names.join(', ')
    })
  } catch {
    // A remote response can echo the key. Never include it in notifications.
    rejectImport()
  }
}
