import type { GatewayHostTranslations } from './types_gateway_host'

// Settings → Gateways copy where the connection cannot change, spread into pt.ts.
export const ptGatewayHost: GatewayHostTranslations = {
  unavailableTitle: 'Configurações do gateway indisponíveis',
  unavailableDesc: 'As configurações de conexão só podem ser alteradas no app Hermes Desktop, no computador em que ele está sendo executado.',
  webappHostTitle: 'Host do Hermes',
  webappHostDesc:
    'A Webapp sempre roda no host do Hermes que a serve. A lista de conexões salvas abaixo é a deste computador, compartilhada com o app Hermes Desktop; outros gateways são acessados por este host.',
  useTokenInstead: 'Usar um token de sessão em vez disso',
  signInInstead: 'Entrar em vez disso',
  webappOauthPaste: {
    title: 'Concluir login',
    description:
      'Se a aba de login terminou em um endereço que não carrega (este navegador não está no computador do gateway), cole esse endereço aqui.',
    placeholder: 'http://127.0.0.1:…/webapp/gateway-connections/oauth/callback?…',
    finish: 'Concluir',
    failed: 'Não foi possível concluir o login'
  },
  webAccess: {
    title: 'Acesso web',
    intro:
      'Abra o Hermes neste computador pelo seu celular ou por outro computador, com login na sua conta Nous. Quem fizer login pode executar comandos neste computador.',
    failed: 'Não foi possível alterar o acesso web',
    running: 'Em execução',
    stopped: 'Parado',
    starting: 'Iniciando',
    stopping: 'Parando',
    restartNeeded: 'Reinício necessário',
    unavailable: 'Indisponível',
    notRunningDetail: 'Inicie-o para abrir o Hermes de outro dispositivo.',
    needsNous: 'Antes, faça login na sua conta Nous em Provedores.',
    runningLan: 'Abra este endereço em um dispositivo na mesma rede.',
    runningPublic: 'Servido pela sua URL.',
    runningLocal: 'Apenas este computador pode abri-lo. Pare-o e inicie-o de novo para abrir de outros dispositivos.',
    pendingOn: 'Salvo. O gateway serve o web app quando reiniciar.',
    pendingOff: 'Desativado, mas o gateway continua servindo o web app até reiniciar.',
    unavailableDetail: reason => `O gateway não pôde servir o web app: ${reason}`,
    restartBusy: 'Salvo. Há um chat em execução, então o gateway não reiniciou. Escolha Reiniciar gateway quando ele terminar.',
    restartFailed: 'Salvo, mas o gateway não pôde reiniciar. Escolha Reiniciar gateway para tentar de novo.',
    restartFailedBecause: reason => `O gateway não pôde reiniciar: ${reason}`,
    startTimedOut: 'O gateway não serviu o web app em 90 segundos.',
    stopTimedOut: 'O gateway não parou de servir o web app em 90 segundos.',
    startStages: {
      preparing: 'Preparando o web app. A build pode levar alguns minutos.',
      building: 'Fazendo a build do web app. Isso pode levar alguns minutos.',
      registering: 'Configurando o login com a conta Nous para este endereço.',
      restarting: 'Reiniciando o gateway para servir o web app.'
    },
    startElapsed: time => `${time} decorridos`,
    start: 'Iniciar',
    stop: 'Parar',
    restartGateway: 'Reiniciar gateway',
    modeLan: 'Esta rede',
    modeLanDetail: url => `Dispositivos no seu Wi-Fi abrem ${url}. Use-a apenas em uma rede em que confia.`,
    lanUnencrypted: 'A conexão não é criptografada: outras pessoas nesta rede poderiam ler o que você envia e recebe.',
    noLan: 'Este computador não tem um endereço de rede que outros dispositivos possam alcançar.',
    lanMovedTitle: 'Endereço mudou',
    lanMoved: origin =>
      `O login ainda está registrado para ${origin}, um endereço que este computador não tem mais, então outros dispositivos não conseguem entrar. Escolha Parar e depois Iniciar, para registrar o novo endereço.`,
    modePublic: 'Minha própria URL',
    modePublicDetail: port =>
      `Um endereço HTTPS que você já opera, como Tailscale Serve ou um túnel, com encaminhamento para http://127.0.0.1:${port}.`,
    multiAccount: providers =>
      `O login pelo ${providers} pode permitir mais de uma conta. Todos que fizerem login agem como você, com os mesmos chats, memória, agente e terminal. Dê a cada pessoa o próprio perfil ou instância do Hermes.`,
    multiAccountDocs: 'Um dono por Hermes'
  },
  userDevice: {
    section: 'Este computador',
    title: 'Execução remota',
    description:
      'Permita que agentes remotos e da nuvem executem comandos, editem arquivos e usem apps neste computador, com as mesmas aprovações de comando de qualquer outro lugar.',
    overviewDescription: 'Executar comandos, editar arquivos e usar apps neste computador',
    status: (os, shell) => `${os} · ${shell}`,
    noGitBash:
      'O Git for Windows é necessário para executar comandos aqui. Instale em git-scm.com e depois reinicie o Hermes.',
    computerUseOn: 'Computer use disponível',
    computerUseOff: 'Computer use indisponível',
    failed: 'Não foi possível alterar esta configuração',
    notAsked: 'Ainda não perguntado: o Hermes pergunta na primeira vez que este agente usar este computador.'
  }
}
