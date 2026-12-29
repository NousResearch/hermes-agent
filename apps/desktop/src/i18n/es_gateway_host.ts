import type { GatewayHostTranslations } from './types_gateway_host'

// Settings → Gateways copy where the connection cannot change, spread into es.ts.
export const esGatewayHost: GatewayHostTranslations = {
  unavailableTitle: 'Ajustes del gateway no disponibles',
  unavailableDesc:
    'Los ajustes de conexión solo se pueden cambiar desde la app Hermes Desktop en el equipo que la ejecuta.',
  webappHostTitle: 'Host de Hermes',
  webappHostDesc:
    'La Webapp siempre se ejecuta en el host de Hermes que la sirve. Las conexiones guardadas de abajo son la lista de esta máquina, compartida con la app Hermes Desktop; los demás gateways se alcanzan a través de este host.',
  useTokenInstead: 'Usar un token de sesión',
  signInInstead: 'Iniciar sesión en su lugar',
  webappOauthPaste: {
    title: 'Terminar de iniciar sesión',
    description:
      'Si la pestaña de inicio de sesión terminó en una dirección que no carga (este navegador no está en la máquina del gateway), pega esa dirección aquí.',
    placeholder: 'http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…',
    finish: 'Terminar',
    failed: 'No se pudo terminar el inicio de sesión'
  },
  webAccess: {
    title: 'Acceso web',
    intro:
      'Abre Hermes de este ordenador desde tu teléfono u otro ordenador, con tu cuenta de Nous. Quien inicie sesión puede ejecutar comandos en este ordenador.',
    failed: 'No se pudo cambiar el acceso web',
    running: 'En ejecución',
    stopped: 'Detenido',
    starting: 'Iniciando',
    stopping: 'Deteniendo',
    restartNeeded: 'Reinicio necesario',
    unavailable: 'No disponible',
    notRunningDetail: 'Inícialo para abrir Hermes desde otro dispositivo.',
    needsNous: 'Primero inicia sesión en tu cuenta de Nous en Proveedores.',
    runningLan: 'Abre esta dirección en un dispositivo de la misma red.',
    runningPublic: 'Servido a través de tu URL.',
    runningLocal:
      'Solo este ordenador puede abrirla. Detenla y vuelve a iniciarla para abrirla desde otros dispositivos.',
    pendingOn: 'Guardado. El gateway servirá la aplicación web cuando se reinicie.',
    pendingOff: 'Desactivado, pero el gateway sigue sirviendo la aplicación web hasta que se reinicie.',
    unavailableDetail: reason => `El gateway no pudo servir la aplicación web: ${reason}`,
    restartBusy:
      'Guardado. Hay un chat en curso, así que el gateway no se reinició. Elige «Reiniciar gateway» cuando termine.',
    restartFailed: 'Guardado, pero el gateway no pudo reiniciarse. Elige «Reiniciar gateway» para volver a intentarlo.',
    restartFailedBecause: reason => `El gateway no pudo reiniciarse: ${reason}`,
    startTimedOut: 'El gateway no sirvió la aplicación web en 90 segundos.',
    stopTimedOut: 'El gateway no dejó de servir la aplicación web en 90 segundos.',
    startStages: {
      preparing: 'Preparando la aplicación web. Compilarla puede tardar unos minutos.',
      building: 'Compilando la aplicación web. Puede tardar unos minutos.',
      registering: 'Configurando el inicio de sesión de Nous para esta dirección.',
      restarting: 'Reiniciando el gateway para servir la aplicación web.'
    },
    startElapsed: time => `Tiempo transcurrido: ${time}`,
    start: 'Iniciar',
    stop: 'Detener',
    restartGateway: 'Reiniciar gateway',
    modeLan: 'Esta red',
    modeLanDetail: url => `Los dispositivos de tu wifi abren ${url}. Úsalo solo en una red de confianza.`,
    lanUnencrypted: 'La conexión no está cifrada: otros en esta red podrían leer lo que envías y recibes.',
    noLan: 'Este ordenador no tiene una dirección de red a la que puedan llegar otros dispositivos.',
    lanMovedTitle: 'La dirección ha cambiado',
    lanMoved: origin =>
      `El inicio de sesión sigue registrado para ${origin}, una dirección que este ordenador ya no tiene, así que otros dispositivos no pueden iniciar sesión. Elige Detener y luego Iniciar para registrar la nueva dirección.`,
    modePublic: 'Mi propia URL',
    modePublicDetail: port =>
      `Una dirección HTTPS que ya tengas, como Tailscale Serve o un túnel, que reenvíe a http://127.0.0.1:${port}.`,
    multiAccount: providers =>
      `El inicio de sesión con ${providers} puede admitir más de una cuenta. Quien inicia sesión actúa como tú, con los mismos chats, memoria, agente y terminal. Da a cada persona su propio perfil o instancia de Hermes.`,
    multiAccountDocs: 'Un solo dueño por Hermes'
  },
  userDevice: {
    section: 'Tu ordenador',
    title: 'Ejecución en este ordenador',
    description:
      'Permite que este agente, que se ejecuta en otra máquina, ejecute comandos, lea y edite archivos y use apps en este ordenador. Cada agente tiene su propio ajuste. Las aprobaciones de comandos de Hermes siguen aplicándose.',
    overviewDescription: 'Ejecutar comandos, editar archivos y usar apps en este ordenador',
    status: (os, shell) => `${os} · ${shell}`,
    noGitBash:
      'Se necesita Git for Windows para ejecutar comandos aquí. Instálalo desde git-scm.com y reinicia Hermes.',
    computerUseOn: 'El uso del ordenador está disponible.',
    computerUseOff: 'El uso del ordenador no está instalado en este ordenador.',
    failed: 'No se pudo cambiar este ajuste',
    notAsked: 'Aún sin preguntar: Hermes te pregunta la primera vez que este agente intenta usar este ordenador.',
    mayAskTitle: 'Los agentes remotos pueden pedir usar este ordenador',
    mayAskDescription:
      'Se aplica a todos los agentes. Si está desactivado, Hermes nunca pregunta, y solo los agentes que actives tú mismo pueden usar este ordenador o recibir datos sobre él.'
  }
}
