import type { PreviewUploadTranslations } from './types_preview_uploads'

export const esPreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'Preparar un archivo para subir…',
  stagePickerTitle: 'Elige los archivos que el agente puede subir',
  stagedTitle: 'Preparado para subir',
  stagedMessage: names => `${names}: disponible para el agente durante 10 minutos. Confirmas cada subida.`,
  stageRefused: names => `No preparado (ilegible o de más de 25 MB): ${names}`,
  consentTitle: '¿Subir este archivo?',
  consentBody: (name, size, origin) => `El agente quiere enviar ${name} (${size}) a ${origin}.`,
  consentFingerprint: hash => `Huella ${hash}`,
  consentNote:
    'Solo estos bytes exactos, solo a este sitio, solo una vez. Un archivo modificado o un sitio distinto vuelve a preguntar.',
  upload: 'Subir',
  dontUpload: 'No subir'
}
