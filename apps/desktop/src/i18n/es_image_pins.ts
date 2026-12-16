import type { ImagePinsCopy } from './types_image_pins'

export const esImagePins: ImagePinsCopy = {
  markCorrections: 'Marcar correcciones',
  stopMarking: 'Dejar de marcar correcciones',
  addPinAtCenter: 'Añadir marcador en el centro',
  pinLabel: number => `Marcador ${number}`,
  pinNoteLabel: number => `Corrección para el marcador ${number}`,
  pinNotePlaceholder: 'Describe el cambio en este punto…',
  removePin: number => `Quitar el marcador ${number}`,
  placeHint:
    'Haz clic en la imagen para colocar un marcador. Las flechas mueven el marcador seleccionado; Supr lo quita.',
  hashing: 'Leyendo la imagen…',
  hashFailed: 'No se pudo leer esta imagen, así que no se pueden colocar marcadores.',
  invalidated: 'La imagen cambió, así que se borraron los marcadores anteriores.',
  approximate:
    'Las ediciones son aproximadas: el modelo vuelve a dibujar la imagen, por lo que también pueden cambiar zonas cercanas o alejadas de tus marcadores.',
  checkingSupport: 'Comprobando la compatibilidad con la edición de imágenes…',
  noBackend: 'El envío de correcciones marcadas aún no está disponible en esta versión de Hermes.',
  recipientUnsupported: 'No se puede verificar el destino de la imagen. Comprueba la URL del servicio de imágenes.',
  providerCannotEdit: provider =>
    `${provider} no puede editar imágenes. Cambia a un proveedor con edición de imágenes para enviar marcadores.`,
  supportError: 'No se pudo comprobar si la edición de imágenes está disponible.',
  needNote: 'Escribe una corrección para al menos un marcador.',
  send: count => (count === 1 ? 'Enviar 1 corrección' : `Enviar ${count} correcciones`),
  confirmTitle: (count, provider, model) =>
    count === 1
      ? `¿Enviar 1 corrección a ${provider} (${model})?`
      : `¿Enviar ${count} correcciones a ${provider} (${model})?`,
  confirmSend: 'Enviar',
  cancel: 'Cancelar',
  sending: 'Enviando…',
  sent: 'Correcciones enviadas.',
  sendFailed: message => `No se pudieron enviar las correcciones: ${message}`,
  sourceNotLocal: 'Solo se pueden editar con marcadores los archivos de imagen guardados por Hermes.',
  noProfile: 'No se pudo saber a qué agente pertenece este chat, así que la edición no se puede enviar.',
  providerMissing: provider => `El backend de imágenes ${provider} está configurado pero no instalado.`,
  sourceChanged:
    'El archivo de imagen cambió después de colocar los marcadores, así que se borraron. Vuelve a colocarlos.',
  staleTarget: 'El backend de imágenes cambió. Revisa el nuevo y confirma de nuevo.',
  resultReady: 'Imagen editada',
  saveResult: 'Guardar imagen editada',
  pinLimit: (max: number) => `Hasta ${max} marcas por edición.`,
  noteLimit: (max: number) => `Las notas tienen un límite de ${max} caracteres.`,
  toolLabel: 'Herramienta de edición',
  toolPins: 'Pines',
  toolBrush: 'Quitar área',
  brushHint: 'Pinta sobre lo que quieras quitar. Borrar recorta el área pintada.',
  brushPaint: 'Pintar',
  brushErase: 'Borrar',
  brushUndo: 'Deshacer',
  brushRedo: 'Rehacer',
  brushRemove: 'Quitar',
  brushConfirm: (provider, model) => `¿Quitar el área pintada con ${provider} (${model})?`,
  brushReadFailed: 'No se pudo leer esta imagen, así que el pincel para quitar no está disponible.',
  brushTooLarge: megapixels => `Esta imagen es demasiado grande para quitar áreas (límite ${megapixels} MP).`,
  brushEmpty: 'Primero pinta sobre el área que quieres quitar.',
  brushOriginalKept:
    'El modelo recibe la imagen completa y la máscara. Puede cambiar zonas sin pintar. Se conserva el original.',
  brushSent: 'Edición lista. Revisa el resultado.',
  brushSourceChanged: 'El archivo de imagen cambió desde que pintaste, así que se borraron los trazos. Vuelve a pintar.'
}
