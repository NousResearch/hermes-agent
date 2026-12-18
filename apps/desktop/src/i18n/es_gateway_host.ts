import type { GatewayHostTranslations } from './types_gateway_host'

// Settings → Gateways copy where the connection cannot change, spread into es.ts.
export const esGatewayHost: GatewayHostTranslations = {
  unavailableTitle: 'Ajustes del gateway no disponibles',
  unavailableDesc:
    'Los ajustes de conexión solo se pueden cambiar desde la app Hermes Desktop en el equipo que la ejecuta.',
  webappHostTitle: 'Host de Hermes',
  webappHostDesc:
    'La Webapp siempre se ejecuta en el host de Hermes que la sirve. Las conexiones guardadas de abajo son la lista de esta máquina, compartida con la app Hermes Desktop; los demás gateways se alcanzan a través de este host.',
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
    modePublic: 'Mi propia URL',
    modePublicDetail: port =>
      `Una dirección HTTPS que ya tengas, como Tailscale Serve o un túnel, que reenvíe a http://127.0.0.1:${port}.`,
    multiAccount: providers =>
      `El inicio de sesión con ${providers} puede admitir más de una cuenta. Quien inicia sesión actúa como tú, con los mismos chats, memoria, agente y terminal. Da a cada persona su propio perfil o instancia de Hermes.`,
    multiAccountDocs: 'Un solo dueño por Hermes',
    viewers: {
      title: 'Dispositivos con sesión iniciada',
      intro: 'Dispositivos con sesión iniciada en la aplicación web de este ordenador. Cerrar la sesión de uno termina su acceso y cierra sus conexiones abiertas; los demás dispositivos, sus chats en curso y las conexiones guardadas de este ordenador siguen funcionando.',
      empty: 'Ningún dispositivo ha iniciado sesión todavía.',
      failed: 'No se pudieron cargar los dispositivos con sesión iniciada.',
      account: (user, provider) => `${user} · sesión iniciada con ${provider}`,
      lastContact: time => `Visto por última vez ${time}`,
      openConnections: count => (count === 1 ? '1 conexión abierta' : `${count} conexiones abiertas`),
      fullAccess: 'Acceso completo como la cuenta con sesión iniciada',
      signedOut: 'Sesión cerrada',
      signOut: 'Cerrar sesión',
      sharedLimit: provider => `Los dispositivos que inician sesión con ${provider} comparten una credencial, así que no se puede cerrar la sesión de uno solo. Cambia esa credencial para cerrar la sesión de todos.`,
      confirmTitle: device => `¿Cerrar la sesión de ${device}?`,
      confirmDescription: (device, user) => `${device} (${user}) pierde el acceso ahora y sus conexiones abiertas se cierran. Los demás dispositivos y los chats en curso siguen. Necesitará iniciar sesión de nuevo para volver.`,
      revokeFailed: reason => `No se pudo cerrar la sesión del dispositivo: ${reason}`,
      revoked: device => `Sesión de ${device} cerrada`
    }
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
    notAsked: 'Aún sin preguntar: Hermes te pregunta la primera vez que este agente intenta usar este ordenador.'
  }
}
