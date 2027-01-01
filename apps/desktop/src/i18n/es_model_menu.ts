export const esModelMenu = {
  pickDeferred: (model: string) => `${model} se aplica desde tu próximo mensaje`,
  search: 'Buscar modelos',
  noModels: 'No se encontraron modelos',
  editModels: 'Editar modelos…',
  followDefault: 'Usar el predeterminado de Ajustes',
  refreshModels: 'Actualizar modelos',
  refreshModelsUpdated: 'Lista de modelos actualizada.',
  refreshModelsUnchanged: 'Sin cambios en la lista de modelos.',
  refreshModelsFailed: 'No se pudieron actualizar los modelos.',
  refreshModelsUnreachable: (names: string) => `No se pudo conectar con: ${names}`,
  refreshModelsFallback: (names: string) => `Lista actual no disponible: ${names}`,
  catalogStatus: {
    fallback: 'No se pudo obtener la lista actual. Algunos modelos integrados podrían no estar disponibles.',
    pending: 'Se están comprobando los modelos disponibles. La lista puede cambiar.'
  },
  favorites: 'Favoritos',
  addFavorite: 'Añadir a favoritos',
  removeFavorite: 'Quitar de favoritos',
  favoriteShortcut: '⇧ Clic',
  fast: 'Rápido',
  free: 'gratis',
  cacheRead: 'lectura en caché',
  priceTitle: (input: string, output: string, cache: string) =>
    `Entrada ${input}/Mtok · Salida ${output}/Mtok` + (cache ? ` · Lectura en caché ${cache}/Mtok` : ''),
  localSetup: {
    title: 'Ejecutar en local · gratis, privado',
    text: (model: string, size: string) => `${model} cabe en este equipo · descarga de ${size}`,
    action: 'Configurar'
  },
  limited: 'Limitado',
  limitedUntil: (time: string) => `Limitado hasta las ${time}`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} alcanzó su límite de uso. Se restablece a las ${time}; ya puedes elegir un modelo para después.`
      : `${provider} alcanzó su límite de uso. Ya puedes elegir un modelo para cuando se restablezca.`,
  modelResets: (time: string) => `vuelve a las ${time}`,
  modelLimitedTip: (time: string) =>
    `Este modelo alcanzó su propio límite y vuelve a las ${time}. Los demás modelos de aquí siguen funcionando.`,
  allowanceUsed: (percent: string) => `${percent} % usado`,
  allowanceRemaining: (percent: string) => `${percent} % restante`,
  modelShares: 'Proporción de uso por modelo',
  usageUnavailable: 'Uso no disponible temporalmente',
  usageLastKnown: (percent: number, ago: string) => `${percent}% restante, lectura ${ago}`,
  usageLeft: (percent: number, time: null | string) =>
    time ? `Queda ${percent} % · se restablece ${time}` : `Queda ${percent} %`,
  poolAccounts: (count: number) => `${count} ${count === 1 ? 'cuenta' : 'cuentas'}`,
  poolLimited: (limited: number, total: number) => `${limited}/${total} cuentas limitadas`,
  poolAccount: (number: number) => `Cuenta ${number}`,
  poolUnknown: 'Uso no disponible',
  sessionExpired: 'Sesión caducada',
  sessionExpiredDetail: 'Tu sesión ha caducado. Vuelve a conectarte para continuar.',
  signInExpired: (provider: string) => (provider ? `El inicio de sesión en ${provider} ha caducado` : 'El inicio de sesión ha caducado'),
  poolUnavailable: 'Vuelve a iniciar sesión',
  usageTip: (provider: string) => `${provider} está cerca de su límite de uso.`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label}: queda ${percent} %, se restablece ${time}` : `${label}: queda ${percent} %`
}
