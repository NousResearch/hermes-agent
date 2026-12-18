import type { Translations } from './types'

// The private "sources supplied" footer under a reply (`assistant.thread.recallSources`).
export const esRecallSources: Translations['assistant']['thread']['recallSources'] = {
  title: 'Fuentes proporcionadas',
  hint: 'Se dieron al modelo para esta respuesta; no prueba que las usara. Solo tú lo ves.',
  supplied: count => `${count} proporcionadas`,
  opaque: (count, provider) => `${count} más de ${provider} (solo recuento)`,
  opaqueAny: count => `${count} más (solo recuento)`,
  open: 'Abrir',
  opening: 'Abriendo…',
  unavailable: 'Ya no está disponible: se eliminó o ya no puedes abrirla.',
  failed: 'No se pudo abrir esta fuente',
  undated: 'fecha desconocida'
}
