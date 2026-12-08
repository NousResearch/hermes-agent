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
    settings: 'Ajustes',
    steppedIn: 'Veces que Hermes intervino',
    steppedInValue: (used: number, cap: number) => `${used} de ${cap} hoy`,
    itemsSorted: 'Elementos ordenados',
    costToday: 'Coste de hoy',
    costUnderCent: 'menos de 0,01 $',
    savedForDigest: 'Guardado para tu resumen',
    items: (count: number) => (count === 1 ? '1 elemento' : `${count} elementos`),
    quietHours: 'Horas de silencio',
    quietFrom: 'Desde',
    quietTo: 'Hasta',
    quietHint: 'Hermes solo interviene por remitentes importantes',
    quietNow: 'En silencio ahora',
    dailyCap: 'Máximo por día',
    dailyCapHint: 'Hermes guarda lo que pase de aquí para tu resumen',
    digestAt: 'Resumen diario',
    nextDigest: (when: string) => `Próximo ${when}`,
    accounts: 'Cuentas vigiladas',
    saved: 'Guardado',
    saveFailed: 'No se pudo guardar'
  }
}
