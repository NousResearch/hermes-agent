import type { ContextPanelActionsCopy } from './types_context_panel_actions'

/** The context popover's actions: compact the conversation, inspect what the model receives. */
export const esContextPanelActions: ContextPanelActionsCopy = {
  compact: {
    action: 'Compactar conversación',
    busyHint: 'Termina o detén primero la respuesta en curso',
    confirm: 'Compactar',
    hint: 'Resume el contexto anterior para hacer espacio. Continúa en esta misma conversación.',
    question: '¿Compactar esta conversación en un resumen?',
    questionNamed: title => `¿Compactar «${title}» en un resumen?`,
    working: 'Compactando…'
  },
  inspect: {
    action: 'Ver prompt del sistema y herramientas',
    description:
      'El prompt del sistema y las definiciones de herramientas que Hermes envía antes de esta conversación. Algunos proveedores adaptan el prompt o las definiciones de herramientas al enviarlos.',
    failed: 'No se pudieron cargar el prompt del sistema y las herramientas',
    filterTools: 'Filtrar herramientas',
    noTools: 'Ninguna herramienta coincide',
    preamble: 'Inicio',
    sourceLive: 'Del chat en curso.',
    sourceNone: 'Aún no hay prompt del sistema. Se crea al enviar el primer mensaje.',
    sourceStored: 'La última instantánea guardada de este chat. El próximo mensaje puede reconstruirla.',
    systemPrompt: 'Prompt del sistema',
    title: 'Lo que recibe el modelo',
    tokens: tokens => `~${tokens} tokens`,
    tools: count => `Definiciones de herramientas (${count})`
  }
}
