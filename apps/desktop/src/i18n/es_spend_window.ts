import type { SpendWindowCopy } from './types_spend_window'

export const esSpendWindow: SpendWindowCopy = {
  custom: 'Personalizado',
  from: 'Desde',
  to: 'Hasta',
  provider: 'Proveedor',
  source: 'Origen',
  allProviders: 'Todos los proveedores',
  allSources: 'Todos los orígenes',
  export: 'Exportar',
  exported: 'Periodo de uso exportado',
  loading: 'Cargando solicitudes…',
  retry: 'Reintentar',
  empty: 'No hay solicitudes registradas en este periodo.',
  invalidRange: 'Elige un final posterior al inicio, como máximo 366 días después.',
  unsupported:
    'Esta versión de Hermes aún no registra solicitudes individuales. Actualiza Hermes para usar periodos personalizados.',
  kind: 'Trabajo',
  requests: 'Solicitudes',
  input: 'Entrada',
  cacheRead: 'Caché leída',
  cacheWrite: 'Caché escrita',
  output: 'Salida',
  observed: 'Facturado',
  estimated: 'Estimado',
  kinds: { main: 'Chats', child: 'Subagentes', auxiliary: 'Tareas en segundo plano', total: 'Total' },
  observedHint:
    'Facturado es lo que informó el proveedor; Estimado usa la lista de precios de Hermes. Cada solicitud cuenta una vez.',
  attributionOff:
    'No se registra qué resultados de herramientas llevó cada solicitud (desactivado por defecto; se quedaría en este equipo). Para registrarlo, ejecuta `hermes config set privacy.local_request_attribution true` en una terminal y consulta `hermes insights`.',
  unrecorded: (replies, chats) =>
    `${replies} ${replies === 1 ? 'respuesta' : 'respuestas'} en ${chats} ${chats === 1 ? 'chat' : 'chats'} de este periodo no tienen solicitud registrada (actividad anterior a que Hermes registrara solicitudes) y no se cuentan arriba.`,
  unpriced: requests =>
    `${requests} ${requests === 1 ? 'solicitud no tiene' : 'solicitudes no tienen'} precio para su modelo.`,
  partial: message => `Algunos agentes no pudieron responder: ${message}`
}
