import type { AwarenessCopy } from './types_awareness'

export const esAwareness: AwarenessCopy = {
  watch: {
    title: 'Dejar que Hermes vigile esto',
    body: 'Hermes lee aquí el correo, los eventos y los mensajes nuevos para decirte qué necesita tu atención. Nunca envía nada.',
    learnMore: 'Cómo funciona la vigilancia',
    switchLabel: (name: string) => `Dejar que Hermes vigile ${name}`,
    failed: 'No se pudo cambiar la vigilancia',
    statusOff: 'Desactivado',
    statusWatching: (detail: string) => `Vigilando · ${detail}`,
    lastChecked: (when: string) => `última revisión ${when}`,
    couldntCheck: (when: string) => `no se pudo revisar ${when}`,
    lastWorked: (when: string) => `funcionó por última vez ${when}`,
    notCheckedYet: 'aún sin revisar',
    paused: 'en pausa',
    broken: (name: string) =>
      `Hermes no pudo revisar ${name}. Lo volverá a intentar; si sigue pasando, vuelve a conectarlo.`,
    details: 'Detalles',
    inUseForWatching: 'En uso para la vigilancia'
  },
  panel: {
    title: 'Atención',
    subtitle: 'Lo que Hermes notó en las cuentas que vigila.',
    empty: 'Hermes no vigila ninguna cuenta. Abre una app conectada y activa «Dejar que Hermes vigile esto».',
    loadFailed: 'No se pudo cargar.',
    retry: 'Reintentar',
    today: 'Hoy',
    settings: 'Cuándo interviene Hermes',
    steppedIn: 'Veces que Hermes intervino',
    steppedInValue: (used: number, cap: number) => `${used} de ${cap} hoy`,
    itemsSorted: 'Elementos ordenados',
    costToday: 'Coste de hoy',
    costUnderCent: 'menos de 0,01 $',
    savedForDigest: 'Guardado para tu resumen',
    items: (count: number) => (count === 1 ? '1 elemento' : `${count} elementos`),
    quietHours: 'Horas de silencio',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to} (${source})`,
    quietSource: {
      activity: 'según cuándo sueles estar activo',
      config: 'según tu configuración',
      default: 'el horario nocturno habitual'
    },
    quietHint: 'Hermes solo interviene por remitentes importantes',
    quietNow: 'En silencio ahora',
    dailyCap: 'Máximo por día',
    digestAt: 'Resumen diario',
    nextDigest: (when: string) => `Próximo ${when}`,
    accounts: 'Cuentas vigiladas',
    sortedBy: (model: string) => `ordenado por ${model}`,
    importantPeople: 'Hermes considera importantes a estas personas',
    importantPeopleEmpty: 'Nadie todavía. Hermes lo aprende de a quién escribes y respondes.',
    reasons: {
      acted: (_sent: number) => 'actuaste rápido ante los avisos de Hermes sobre ellos',
      always: (_sent: number) => 'pediste a Hermes que siempre los deje pasar',
      emailed: (_sent: number) => 'les has escrito',
      emailed_often: (sent: number) => `les has escrito ${sent} veces en 90 días`,
      never: (_sent: number) => 'pediste a Hermes que no te interrumpa por ellos',
      one_on_ones: (_sent: number) => 'tienes reuniones 1:1 con ellos',
      recurring: (_sent: number) => 'compartís reuniones periódicas',
      reply_hour: (_sent: number) => 'respondes en menos de una hora',
      reply_hours: (_sent: number) => 'respondes en pocas horas',
      slack: (_sent: number) => 'respondes a sus mensajes de Slack',
      starred: (_sent: number) => 'destacas sus correos'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first} y ${second}` : first),
    wakeCap: (n: number) => `Hasta ${n} veces al día`,
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'poco después de que suele empezar tu día',
      config: 'según tu configuración',
      default: 'hasta que Hermes sepa cuándo empieza tu día'
    }
  }
}
