import type { PromptCacheCopy } from './types_prompt_cache'

export const esPromptCache: PromptCacheCopy = {
  live: 'Caché activa',
  cold: 'Caché fría',
  liveTitle: until =>
    `La caché del prompt sigue activa hasta las ${until}: tu próximo mensaje la reutiliza, cuesta menos y empieza antes`,
  coldTitle: 'La caché del prompt está fría: tu próximo mensaje vuelve a procesar todo el prompt a precio completo',
  toggle: 'Caché del prompt',
  missHeading: 'Último fallo de caché',
  missNone: 'Aún no hay fallos de caché en este chat.',
  missUnreported: 'Este proveedor no informa lecturas de caché, así que un fallo no se puede ver.',
  missCounts: (expected, surprises) => `Reconstrucciones esperadas: ${expected} · fallos inesperados: ${surprises}`,
  missRecached: tokens => `~${tokens} tokens recacheados por fallos inesperados`,
  missScope: 'Solo este chat: no se cuentan subagentes ni keep-alives.',
  missCause: {
    compaction: 'compactación',
    route_change: 'cambio de modelo o ruta',
    new_session: 'sesión nueva',
    tools_changed: 'cambió la lista de herramientas',
    system_changed: 'cambió el prompt del sistema',
    history_changed: 'cambiaron mensajes anteriores',
    effort_changed: 'cambió el esfuerzo de razonamiento',
    thinking_changed: 'cambió el modo de pensamiento',
    expired: 'la caché había caducado',
    provider: 'el proveedor la descartó'
  },
  missConfidence: {
    expected: 'esperado',
    likely: 'probable',
    possible: 'posible',
    unknown: 'causa desconocida'
  }
}
