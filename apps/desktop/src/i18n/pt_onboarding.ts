import type { Translations } from './types'

export const ptOnboarding: Translations['onboarding'] = {
  headerTitle: 'Vamos configurar o Hermes Agent',
  headerDesc: 'Conecte um provedor de modelo para começar a conversar. A maioria das opções exige um clique.',
  preparingInstall: 'O Hermes está terminando a instalação. Na primeira execução, normalmente leva menos de um minuto.',
  starting: 'Iniciando o Hermes…',
  setupSlowTitle: 'A configuração está demorando mais que o normal.',
  setupSlowBody: 'O Hermes ainda está iniciando em segundo plano.',
  continueWithoutSetup: 'Continuar sem configurar',
  lookingUpProviders: 'Buscando provedores…',
  collapse: 'Recolher',
  otherProviders: 'Outros provedores',
  haveApiKey: 'Tenho uma chave de API',
  chooseLater: 'Vou escolher um provedor depois',
  recommended: 'Recomendado',
  connected: 'Conectado',
  featuredPitch: 'Uma assinatura, mais de 300 modelos de fronteira — a forma recomendada de usar o Hermes',
  fireworksPitch: 'API de modelo direta — modelos de fronteira hospedados na Fireworks',
  localModelsTitle: 'Execute modelos localmente',
  localModelsPitch: 'Sem necessidade de conta — baixe um modelo e execute nesta máquina',
  openRouterPitch: 'Uma chave, centenas de modelos — um padrão sólido',
  apiKeyOptions: {
    fireworks: {
      short: 'API de modelo direta',
      description: 'Acesso direto a modelos hospedados pela Fireworks AI.'
    },
    openrouter: {
      short: 'uma chave, muitos modelos',
      description: 'Hospeda centenas de modelos atrás de uma única chave. Bom padrão para instalações novas.'
    },
    openai: { short: 'Modelos da classe GPT', description: 'Acesso direto aos modelos da OpenAI.' },
    gemini: { short: 'Modelos Gemini', description: 'Acesso direto aos modelos Google Gemini.' },
    xai: { short: 'Modelos Grok', description: 'Acesso direto aos modelos Grok da xAI.' },
    local: {
      short: 'auto-hospedado',
      description: 'Aponte o Hermes para um endpoint local ou auto-hospedado compatível com OpenAI (vLLM, llama.cpp, Ollama etc).'
    }
  },
  backToSignIn: 'Voltar ao login',
  getKey: 'Obter uma chave',
  replaceCurrent: 'Substituir o valor atual',
  pasteApiKey: 'Colar chave de API',
  localApiKeyPlaceholder: 'Chave de API (opcional — apenas se o seu endpoint exigir uma)',
  localModelNamePlaceholder: 'Nome do modelo (ex.: command-a-plus-05-2026)',
  couldNotSave: 'Não foi possível salvar a credencial.',
  connecting: 'Conectando',
  update: 'Atualizar',
  flowSubtitles: {
    pkce: 'Abre o navegador para você fazer login e depois continua aqui',
    device_code: 'Abre uma página de verificação no seu navegador — o Hermes conecta automaticamente',
    external: 'Faça login uma vez no seu terminal e depois volte para conversar'
  },
  startingSignIn: provider => `Iniciando login no ${provider}…`,
  verifyingCode: provider => `Verificando seu código com o ${provider}…`,
  connectedProvider: provider => `${provider} conectado`,
  connectedPicking: provider => `${provider} conectado. Escolhendo um modelo padrão…`,
  signInFailed: 'O login falhou. Tente novamente.',
  signInExpired:
    'A página de login expirou antes de você terminar. Tente novamente e conclua a etapa do navegador em alguns minutos, ou use uma chave de API.',
  signInDidNotFinish: provider =>
    `O login com o ${provider} não foi concluído. Verifique sua conexão com a internet e tente novamente, ou escolha outro provedor.`,
  tryAgain: 'Tentar de novo',
  useApiKeyInstead: 'Usar uma chave de API',
  errorDetails: 'Detalhes',
  pickDifferentProvider: 'Escolher outro provedor',
  signInWith: provider => `Entrar com ${provider}`,
  openedBrowser: provider => `Abrimos o ${provider} no seu navegador.`,
  authorizeThere: 'Autorize o Hermes lá.',
  copyAuthCode: 'Se o navegador não voltar aqui automaticamente, copie o código de autorização ou a URL de callback completa da barra de endereço do navegador e cole abaixo.',
  pasteAuthCode: 'Cole o código de autorização ou a URL de callback',
  reopenAuthPage: 'Reabrir a página de autorização',
  waitingAuthorize: 'Aguardando sua autorização…',
  runOnMachine: machine => `Execute em ${machine}, não neste computador.`,
  externalPending: provider =>
    `${provider} faz login pelo próprio CLI. Execute este comando em um terminal, depois volte e escolha "Já fiz login":`,
  qwenOAuthDiscontinued:
    'O login OAuth do Qwen foi descontinuado. Execute este comando em um terminal, escolha um provedor Qwen com chave de API, depois volte e escolha "Já fiz login":',
  signedIn: 'Já fiz login',
  deviceCodeOpened: provider => `Abrimos o ${provider} no seu navegador. Digite este código lá:`,
  reopenVerification: 'Reabrir a página de verificação',
  copy: 'Copiar',
  defaultModel: 'Modelo padrão',
  defaultReadyDesc: 'Você pode mudar seu modelo padrão agora ou quando quiser, direto no composer.',
  defaultUnchangedDesc: 'Seu modelo padrão não foi alterado. Os novos modelos estão prontos no seletor de modelos.',
  freeTier: 'Plano gratuito',
  pro: 'Pro',
  free: 'Grátis',
  price: (input, output) => `${input} de entrada / ${output} de saída por Mtok`,
  change: 'Alterar',
  startChatting: 'Começar',
  docs: provider => `Docs do ${provider}`,
  cliSignIn: {
    intro: 'Seu navegador abre a página de login. Aprove por lá e o Hermes conclui o resto.',
    runYourself: 'Prefere o terminal? Execute o comando você mesmo',
    starting: 'Abrindo a página de login…',
    opened:
      'A página de login está aberta no seu navegador. Aprove por lá e isto termina sozinho. Se a página mostrar um código, cole-o abaixo.',
    startButton: 'Abrir página de login',
    rowSubtitle: 'Faça login pelo navegador',
    codeLabel: 'Código da página de login',
    codePlaceholder: 'Cole o código',
    reopen: 'Reabrir a página de login',
    waiting: 'Aguardando você terminar no navegador…',
    accountAddedTitle: 'Conta adicionada',
    signedInAgainTitle: 'Logado',
    accountAdded: provider =>
      `Outra conta do ${provider} foi adicionada. O Hermes troca para a próxima conta quando uma atinge o limite do plano.`,
    signedInAgain: provider => `Conta do ${provider} logada novamente.`,
    accountsTitle: 'Contas',
    accountsIntro: 'O Hermes usa uma conta por vez e passa para a próxima quando ela atinge o limite do plano.',
    addAccount: provider => `Adicionar outra conta do ${provider}`,
    stateActive: 'Em uso',
    stateReady: 'Pronta',
    stateSignedOut: 'Deslogada',
    stateRateLimited: time => `Limite do plano atingido · volta às ${time}`,
    signInAgain: 'Entrar novamente',
    remove: label => `Remover ${label}`,
    removeDetail:
      'O Hermes para de usar esta conta e esquece o login dela neste computador. A conta em si não é alterada.',
  },
  otherProvider: {
    title: provider => `${provider} não pode ser usado agora`,
    message: provider => `${provider} ainda está conectado. Escolha um dos modelos dele para continuar conversando.`,
    chooseModel: 'Escolher um modelo'
  }
}
