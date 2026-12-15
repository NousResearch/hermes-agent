import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const esMeetingAudioReadiness: TranslationOverride<Translations['meetingAudioReadiness']> = {
  title: 'Comprobación de audio de la reunión',
  modeOnline: 'Llamada en línea',
  modeInPerson: 'Notas en persona',
  micLabel: 'Tu micrófono',
  systemLabel: 'Otros participantes (audio del sistema)',
  micIdle: 'Aún sin probar',
  micRequesting: 'Esperando el permiso del micrófono…',
  micMeasuring: 'Escuchando unos segundos: di algo',
  micHeard: 'El micrófono capta sonido',
  micSilent: 'No se detectó sonido. Revisa el dispositivo de entrada o el interruptor de silencio.',
  micDenied: 'Se denegó el permiso del micrófono',
  micNoDevice: 'No se encontró ningún micrófono',
  micInUse: 'Otra aplicación está usando el micrófono',
  micUnsupported: 'El acceso al micrófono no está disponible aquí',
  micPermissionTimeout: 'No hubo respuesta al aviso de permiso. Vuelve a probar cuando quieras.',
  micInterrupted: 'La prueba se detuvo antes de terminar',
  micError: 'La prueba del micrófono falló',
  systemUnknown: 'Ninguna ruta de captura puede confirmar el audio remoto',
  systemUnavailable: 'Audio remoto no disponible',
  systemDenied: 'Se denegó el permiso de audio del sistema',
  systemVerified: 'Audio remoto confirmado por la ruta de captura',
  overallReady: 'Listo para capturar',
  overallChecking: 'Comprobando…',
  overallNeedsMicCheck: 'Prueba tu micrófono antes de capturar',
  overallMicUnavailable: 'Micrófono no disponible',
  overallRemoteAudioUnavailable:
    'No está listo: solo se capturaría tu lado. Ninguna ruta disponible permite oír a los demás participantes.',
  overallNeedsConfirmation: 'Confirma la captura solo con micrófono para continuar',
  testMic: 'Probar micrófono',
  retestMic: 'Probar de nuevo',
  cancelTest: 'Detener prueba',
  dismiss: 'Cerrar',
  confirmMicOnly: 'Capturar solo con mi micrófono (todos están en la sala)',
  privacyNote: 'La prueba solo mide el volumen durante unos segundos. No se graba, guarda ni sube nada.',
  levelLabel: 'Nivel del micrófono'
}
