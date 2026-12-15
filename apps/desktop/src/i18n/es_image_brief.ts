import type { ImageBriefCopy } from './types_image_brief'

export const esImageBrief: ImageBriefCopy = {
  menuItem: 'Brief de imagen…',
  title: 'Brief de imagen',
  description:
    'Un borrador de cómo debe ser la próxima imagen. Aquí no se genera nada: pide la imagen en el chat cuando estés listo.',
  shapeLabel: 'Formato',
  shapeNames: { landscape: 'Horizontal', square: 'Cuadrado', portrait: 'Vertical' },
  shapeUnset: 'Sin definir',
  textLabel: 'Texto que se mantiene exacto',
  textPlaceholder: 'p. ej. REBAJAS DE VERANO',
  textHint: 'Aparece palabra por palabra en la imagen.',
  referenceLabel: 'Imagen de referencia',
  referencePlaceholder: 'Ruta o URL',
  optional: '(opcional)',
  starterLabel: 'Plantilla',
  starterNone: 'Ninguna',
  starterNames: {
    poster: 'Póster',
    'social-post': 'Publicación social',
    infographic: 'Infografía',
    'product-shot': 'Foto de producto',
    banner: 'Banner'
  },
  backendLabel: 'Backend de imágenes activo',
  backendValue: (provider, model) => (model ? `${provider} · ${model}` : provider),
  backendNone: 'No hay ningún backend de imágenes configurado',
  backendShapes: shapes => `Genera: ${shapes}`,
  providerSize: 'tamaño del proveedor',
  converted: (intent, shape, size) =>
    `Este backend no puede generar imágenes en formato «${intent}»: usará ${shape} (${size}).`,
  statusDraft: 'Borrador sin confirmar',
  statusConfirmed: 'Confirmado para este backend',
  statusNeedsReconfirm: 'El backend cambió desde que confirmaste',
  statusEdited: 'Editado desde que confirmaste: vuelve a confirmar antes de la próxima imagen',
  changedTarget: (pinned, active) =>
    `Confirmado para ${pinned}. El backend activo ahora es ${active}. La generación de imágenes queda en pausa hasta que confirmes el nuevo destino o borres el brief.`,
  unsavedHint: 'Guarda tus cambios antes de confirmar.',
  save: 'Guardar borrador',
  confirm: 'Confirmar destino',
  confirmChanged: 'Confirmar nuevo destino',
  clear: 'Borrar brief',
  working: 'Procesando…',
  loadFailed: 'No se pudo cargar el brief de imagen desde este backend.'
}
