import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const esPublish: TranslationOverride<Translations['preview']['publish']> = {
  button: 'Publicar',
  tip: 'Publicar esta app para un público elegido',
  title: 'Publicar esta app',
  description:
    'Elige quién puede abrirla. Solo se pueden elegir públicos que un host instalado haga cumplir; si no, sigue siendo una vista previa privada en este equipo.',
  loading: 'Comprobando hosts de publicación instalados…',
  loadFailed: r => `No se pudo comprobar la publicación: ${r}`,
  noHost:
    'No hay ningún host de publicación instalado, así que nada sale de este equipo. Sigue siendo una vista previa privada aquí.',
  audienceLegend: 'Quién puede abrirla',
  audiences: {
    only_me: 'Solo yo',
    named_people: 'Personas concretas',
    organization: 'Mi organización',
    public: 'Cualquiera con el enlace'
  },
  enforcedBy: h => `Aplicado por ${h}`,
  notEnforced: 'Ningún host instalado aplica este público',
  hostLegend: 'Host',
  viewersLabel: 'Personas que pueden abrirla',
  viewersPlaceholder: 'nombre@example.com, otra@example.com',
  disclosure: (f, s, d, h) => `Sube ${f} archivo(s), ${s}, desde ${d} a ${h}.`,
  publish: 'Publicar',
  releaseUpdate: 'Publicar actualización en el mismo enlace',
  working: 'Procesando…',
  checkStatus: 'Comprobar estado',
  withdraw: 'Retirar',
  liveBadge: 'Publicada',
  draftBadge: 'Cambios en borrador',
  withdrawnBadge: 'Retirada',
  recordLine: (h, r, a) => `${h} · revisión ${r} · ${a}`,
  viewersLine: v => `Compartida con ${v}`,
  draftNote: r => `Editada desde la publicación: el enlace sigue sirviendo la revisión ${r}.`,
  withdrawnNote: 'El host confirmó que ya no se sirve. Tus archivos no cambian.',
  lastError: m => `El último intento falló: ${m}`
}
