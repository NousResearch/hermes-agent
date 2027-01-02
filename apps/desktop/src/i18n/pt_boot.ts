import type { Translations } from './types'

// The boot screen's copy (including the update-hold screen), composed by pt.ts.
export const ptBoot = {
  boot: {
    ready: 'O Hermes Desktop está pronto',
    loadingDesktopHeadline: 'Carregando o app desktop…',
    loadingSubtitle: 'Ele abre aqui assim que o seu agente estiver pronto. Isso pode levar um instante.',
    desktopBootFailedWithMessage: message => `Falha na inicialização do desktop: ${message}`,
    steps: {
      connectingGateway: 'Conectando o gateway desktop ao vivo',
      loadingSettings: 'Carregando as configurações do Hermes',
      loadingSessions: 'Carregando as sessões recentes',
      retryingRemoteBackend: 'Reconectando ao backend remoto do Hermes…',
      startingDesktopConnection: 'Iniciando a conexão desktop',
      startingHermesDesktop: 'Iniciando o Hermes Desktop…'
    },
    // The Webapp's boot copy: a browser tab does not name the Desktop app (lib/boot-copy).
    webapp: {
      ready: 'O Hermes está pronto',
      loadingHeadline: 'Carregando o app web…',
      steps: {
        startingConnection: 'Iniciando a conexão',
        startingHermes: 'Iniciando o Hermes…'
      }
    },
    errors: {
      backgroundExited:
        'O serviço que executa as suas conversas fechou inesperadamente. Reinicie-o para continuar — as suas conversas e configurações estão seguras.',
      backgroundExitedDuringStartup: 'O Hermes parou logo depois de iniciar.',
      backendStopped: 'O Hermes parou de funcionar em segundo plano',
      restartHermes: 'Reiniciar o Hermes',
      openLogs: 'Abrir logs',
      desktopBootFailed: 'O Hermes não conseguiu iniciar',
      gatewayConnectionLost: 'O Hermes perdeu a conexão',
      gatewayConnectionLostDetail:
        'Ainda tentando reconectar. Você pode continuar lendo e escrevendo rascunhos. Se isso persistir, reconecte agora ou verifique as suas configurações de conexão.',
      reconnectNow: 'Reconectar agora',
      connectionSettings: 'Configurações de conexão',
      machineUpdating: machine => `O Hermes em ${machine} está sendo atualizado`,
      machineUpdatingDetail: 'Os chats dele abrem de novo quando a atualização terminar. O Hermes se reconecta sozinho.',
      gatewaySignInRequired: 'O seu Hermes remoto deslogou você',
      gatewaySignInRequiredDetail: 'Faça login de novo para reconectar. As suas conversas e configurações estão seguras.',
      signInAgain: 'Entrar novamente',
      machineSignedOut: machine => `Login de ${machine} encerrado`,
      gatewayStopped: machine => `O Hermes está parado em ${machine}`,
      gatewayStoppedDetail: 'Alguém o parou lá, então o Hermes não o reiniciou sozinho. Inicie quando precisar dos chats dele.',
      startStoppedGateway: 'Iniciar o Hermes',
      ipcBridgeUnavailable: 'O Hermes Desktop não conseguiu falar com a própria camada em segundo plano. Reinicie o app.'
    },
    // Plain causes for a local backend boot failure (`classifyBootFailure`);
    // the raw output stays behind "Show recent logs".
    causes: {
      exitedEarly: 'O serviço em segundo plano do Hermes parou logo depois de iniciar.',
      timedOut: 'O serviço em segundo plano do Hermes não respondeu a tempo.',
      permission: 'O Hermes não conseguiu gravar na pasta de dados dele (problema de permissão).',
      diskFull: 'O disco está cheio, então o Hermes não pôde iniciar.',
      portInUse: 'Outro programa está usando a porta de rede de que o Hermes precisa.',
      installMissing: 'Falta parte da instalação do Hermes. Escolha Reparar instalação para restaurá-la.',
      savedState: 'Esta versão do Hermes não consegue ler parte do seu trabalho salvo, então não iniciou.'
    },
    failure: {
      title: 'O Hermes não conseguiu iniciar',
      description:
        'O serviço em segundo plano do Hermes não subiu. Tente um dos passos de recuperação abaixo. Nada aqui apaga as suas conversas ou configurações.',
      details: 'Detalhes',
      remoteTitle: 'Login necessário no gateway remoto',
      remoteDescription:
        'A sessão do seu gateway remoto expirou. Faça login de novo para reconectar. Nada aqui apaga as suas conversas ou configurações.',
      webappTitle: 'Fazer login no Hermes',
      webappDescription: 'Execute hermes webapp neste computador para fazer login com este navegador.',
      retry: 'Tentar de novo',
      repairInstall: 'Reparar instalação',
      useLocalGateway: 'Usar gateway local',
      gatewaySettings: 'Configurações do gateway',
      back: 'Voltar',
      openLogs: 'Abrir logs',
      repairHint: 'O reparo executa o instalador de novo e pode levar alguns minutos em uma máquina nova.',
      bundledReinstallHint:
        'Esta instalação empacotada não consegue se reparar de dentro do app — reinstale o app para restaurar o backend dele.',
      reinstallApp: 'Reinstalar o app',
      savedStateGuide: 'Abrir o guia de recuperação',
      savedStateHint:
        'Se você mudou recentemente para uma versão mais antiga do Hermes, instale a mais recente de novo. Caso contrário, use o guia para restaurar as suas conversas de antes da atualização.',
      remoteSignInHint: signInLabel =>
        `Encerra a sessão salva do navegador remoto e depois abre ${signInLabel}. Use o gateway local para trocar para o backend empacotado.`,
      signOutAndSignIn: 'Sair e entrar',
      remoteFailureHint: 'Verifique a URL e o login do gateway em Configurações do gateway, ou troque para o gateway local.',
      cloudDownTitle: 'O agente do Nous Cloud está fora do ar',
      cloudDownDescription:
        'O agente de nuvem gerenciado pela Nous ao qual este gateway se conecta está retornando um erro de servidor. Não é possível reiniciá-lo daqui — verifique o status dele, troque para o gateway local ou peça suporte.',
      cloudDownHint:
        'Os botões abaixo abrem o Nous Portal (status e controles da instância) e o nosso Discord para obter suporte.',
      cloudDownCheckPortal: 'Verificar status no Portal',
      cloudDownDiscord: 'Obter ajuda no Discord',
      hideRecentLogs: 'Ocultar logs recentes',
      showRecentLogs: 'Mostrar logs recentes',
      signedInTitle: 'Logado',
      signedInMessage: 'Reconectando ao gateway remoto…',
      signInIncompleteTitle: 'Login incompleto',
      signInIncompleteMessage: 'A janela de login fechou antes de a autenticação terminar.',
      browserSignInIncompleteMessage: 'O login não foi concluído no navegador.',
      signInFailed: 'Falha no login',
      signInToRemoteGateway: 'Fazer login no gateway remoto',
      signInWithProvider: provider => `Entrar com ${provider}`,
      identityProvider: 'seu provedor de identidade'
    },
    updateHold: {
      title: 'Uma atualização anterior ainda segura o Hermes',
      titleUnverified: 'O Hermes não pode confirmar que a última atualização terminou',
      description:
        'O Hermes está adiando a inicialização para não carregar arquivos que uma atualização pode ainda estar alterando. Ele inicia sozinho assim que a retenção termina.',
      heldByProcess: pid =>
        `A atualização (processo ${pid}) saiu, mas um processo que ela iniciou ainda segura a instalação do Hermes.`,
      heldUnknown: 'Uma atualização saiu, mas um processo que ela iniciou ainda segura a instalação do Hermes.',
      unverified: 'O auxiliar de atualização não conseguiu verificar agora quem possui a instalação do Hermes. O Hermes continua verificando.',
      since: time => `Aguardando desde ${time}`,
      lastChecked: time => `Última verificação ${time}`,
      recoveryHint:
        'Isso normalmente se resolve em alguns minutos. Se não resolver: feche o Hermes, encerre os processos git ou hermes que ficaram (ou reinicie o computador) e abra o Hermes de novo.',
      checkAgain: 'Verificar de novo',
      quit: 'Sair do Hermes',
      openLogs: 'Abrir logs',
      startAnyway: 'Iniciar mesmo assim…',
      confirmTitle: 'Iniciar o Hermes enquanto a atualização ainda o segura?',
      confirmBody:
        'O processo de atualização que ficou pode ainda estar alterando os arquivos do Hermes. Iniciar agora pode carregar uma instalação meio atualizada, que pode não funcionar até você executar a atualização de novo. O Hermes registra essa escolha no log dele e deixa o marcador de atualização no lugar.',
      confirmKeepWaiting: 'Continuar esperando',
      confirmStart: 'Iniciar mesmo assim',
      startAnywayRefused: 'O que segura a instalação mudou antes de o Hermes conseguir iniciar. Verifique e tente de novo.'
    },
    crashNotice: {
      rendererTitle: 'O Hermes recarregou a janela dele',
      rendererMessage: reason =>
        `A janela parou inesperadamente (o Chromium relatou: ${reason}) e o Hermes a recarregou. As conversas salvas antes disso são mantidas.`,
      killedHint:
        '“killed” significa que algo fora da janela a encerrou — geralmente o sistema liberando memória, mas também pode ser outro programa.',
      uncleanTitle: 'O Hermes não fechou normalmente da última vez',
      uncleanMessage:
        'O Hermes parou pela última vez sem um encerramento normal — por exemplo um crash, um fechamento forçado, o sistema encerrando-o quando a memória ficou baixa ou o computador desligando. As conversas salvas antes disso são mantidas; uma resposta ainda em andamento pode ficar incompleta.',
      nextSteps:
        'Se isso acontecer de novo, abra os logs ou execute hermes debug share --local em um terminal. Revise o relatório e remova detalhes privados antes de compartilhá-lo com o suporte. Este aviso não envia nada.',
      openLogs: 'Abrir logs',
      getHelp: 'Obter ajuda'
    }
  }
} satisfies Pick<Translations, 'boot'>
