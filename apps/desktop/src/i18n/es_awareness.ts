import type { AwarenessCopy } from './types_awareness'

export const esAwareness: AwarenessCopy = {
  watch: {
    title: 'Dejar que Hermes vigile esto',
    body: 'Hermes lee aquí el correo, los eventos y los mensajes nuevos para decirte qué te necesita. Nunca envía nada.',
    learnMore: 'Cómo funciona la vigilancia',
    switchLabel: (name: string) => `Dejar que Hermes vigile ${name}`,
    turnedOn: (name: string) => `Hermes está vigilando ${name}`,
    turnedOff: (name: string) => `Hermes dejó de vigilar ${name}`,
    failed: 'No se pudo cambiar la vigilancia',
    broken: (error: string) => `Hermes no pudo revisar esta cuenta: ${error}`,
    lastChecked: (when: string) => `Última revisión ${when}`,
    notCheckedYet: 'Aún sin revisar',
    paused: 'En pausa'
  },
  panel: {
    title: 'Atención',
    subtitle: 'Lo que hizo la vigilancia de tus cuentas en las últimas 24 horas.',
    empty: 'Hermes no vigila ninguna cuenta. Abre una app conectada y activa «Dejar que Hermes vigile esto».',
    loadFailed: 'No se pudo cargar el estado.',
    retry: 'Reintentar',
    wakes: 'Avisos hoy',
    wakesValue: (used: number, cap: number) => `${used} de ${cap}`,
    triage: 'Llamadas de clasificación',
    cost: 'Coste',
    waiting: 'Esperando el resumen',
    quietHours: 'Horas de silencio',
    quietFrom: 'Desde',
    quietTo: 'Hasta',
    quietNow: 'En silencio ahora',
    dailyCap: 'Avisos por día',
    digestAt: 'Resumen diario',
    nextDigest: (when: string) => `Próximo ${when}`,
    accounts: 'Cuentas vigiladas',
    saved: 'Guardado',
    saveFailed: 'No se pudo guardar'
  }
}
