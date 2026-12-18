import type { WebhookFiltersCopy } from './types_webhook_filters'

export const esWebhookFilters: WebhookFiltersCopy = {
  title: 'Filtros',
  hint: 'Solo los eventos que cumplen todos los filtros inician una ejecución. Déjalo vacío para aceptar todos.',
  slackStarter: 'Mensajes raíz de Slack de un autor',
  add: 'Añadir filtro',
  remove: 'Quitar filtro',
  field: 'Campo',
  check: 'Comprobación',
  value: 'Valor',
  sample: 'Evento de ejemplo',
  preview: 'Probar con el ejemplo',
  previewHint: 'Ejecuta el comparador del gateway sobre un ejemplo censurado. No se ejecuta ningún script, agente ni herramienta, y no se guarda nada.',
  previewFailed: 'No se pudo previsualizar los filtros',
  previewTimeout: 'La comprobación tardó demasiado. Prueba una expresión regular más sencilla.',
  previewBusy: 'Hay otras vistas previas en curso. Vuelve a intentarlo en un momento.',
  updateRequired: 'Actualiza Hermes en este backend para guardar filtros. La suscripción no se creó.',
  wouldRun: 'Coincide con los filtros',
  wouldIgnore: 'No coincide con los filtros',
  count: (n: number) => `${n} filtro${n === 1 ? '' : 's'}`,
  fields: {
    author: 'Autor (ID de usuario)',
    channel: 'Canal',
    thread: 'Hilo padre',
    type: 'Tipo de evento'
  },
  ops: {
    contains: 'contiene',
    equals: 'es',
    exists: 'está presente',
    missing: 'está ausente',
    not_equals: 'no es',
    regex: 'coincide con regex'
  },
  samples: {
    noAuthor: 'Mensaje sin autor',
    reply: 'Respuesta en hilo',
    root: 'Mensaje raíz'
  },
  reasons: {
    field_present: 'Sin coincidencia: el ejemplo tiene este campo, que debe estar ausente',
    group_failed: 'Sin coincidencia: el grupo no se cumple',
    invalid: 'Sin coincidencia: filtro incompleto',
    matched: 'Coincide',
    missing_field: 'Sin coincidencia: el ejemplo no tiene valor para este campo',
    not_previewable: 'Sin vista previa: lee un archivo en el gateway',
    value_mismatch: 'Sin coincidencia: el valor es distinto'
  }
}
