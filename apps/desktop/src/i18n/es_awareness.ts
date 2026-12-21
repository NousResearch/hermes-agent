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
    inUseForWatching: 'En uso para la vigilancia',
    checkedEvery: (minutes: number) => `cada ${minutes} min`,
    checkedFewTimesADay: 'unas veces al día, cuando sueles estar activo',
    inactive: 'sin ejecutarse: su vigilante está apagado o no existe',
    unmatchedGrant: (app: string, label: string) =>
      `Hermes tiene una vigilancia guardada «${label}» que no nombra ninguna cuenta concreta de ${app} aquí, así que no lee ninguna. Detenla y activa la vigilancia en la cuenta que quieras.`,
    stopThisWatch: 'Detener esta vigilancia',
    lastNeededYou: (reason: string) => `Lo último que te necesitaba: ${reason}`,
    lastForDigest: (reason: string) => `Lo último guardado para tu resumen: ${reason}`,
    nameFirst: (app: string) =>
      `Primero ponle nombre a esta cuenta (Renombrar, en su menú) para que Hermes la distinga de tus otras cuentas de ${app}.`,
    pushArrived: (when: string) => `actualización enviada recibida ${when}`,
    noLongerConnected: 'ya no está conectada',
    staleSignIn: (name: string) =>
      `Hermes observaba un inicio de sesión anterior de ${name} que ya no está conectado, así que no puede revisarlo. Activa la observación en la cuenta que volviste a conectar para seguir observándola.`,
    stopOld: 'Dejar de observar el inicio de sesión anterior',
    stoppingUnconfirmed:
      'Detenido. Nous Portal aún no lo ha confirmado; Hermes sigue pidiéndolo e ignora lo que aún llegue.',
    stoppingVendorCleanup: (app: string) =>
      `Detenido. Nous Portal terminó la observación; la limpieza en ${app} aún está en curso y se reintenta cada hora. Hermes ignora lo que aún llegue.`
  },
  panel: {
    title: 'Atención',
    subtitle: 'Lo que Hermes notó en las cuentas que vigila.',
    empty: 'Hermes no vigila ninguna cuenta. Abre una app conectada y activa «Dejar que Hermes vigile esto».',
    loadFailed: 'No se pudo cargar.',
    retry: 'Reintentar',
    today: 'Hoy',
    settings: 'Cuándo interviene Hermes',
    steppedIn: (n: number) => `Hermes intervino ${n} ${n === 1 ? 'vez' : 'veces'} hoy`,
    dailyLimitReached: (n: number) => `Límite diario alcanzado: Hermes guardó ${n} más para tu resumen`,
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
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'poco después de que suele empezar tu día',
      config: 'según tu configuración',
      default: 'hasta que Hermes sepa cuándo empieza tu día'
    }
  }
}
