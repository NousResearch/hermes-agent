import type { Translations } from './types'

type ThreadCopy = Translations['assistant']['thread']

export const ptErrorCodes: ThreadCopy['errorCodes'] = {
  auth: {
    title: provider => `${provider} rejeitou sua chave de API`,
    body: () => 'A chave salva é inválida ou foi revogada. Atualize-a e envie sua mensagem novamente.'
  },
  auth_permanent: {
    title: provider => `${provider} rejeitou sua chave de API`,
    body: () => 'A chave salva é inválida ou foi revogada. Atualize-a e envie sua mensagem novamente.'
  },
  billing: {
    title: provider => `${provider} está sem créditos`,
    body: provider => `Adicione créditos para continuar usando modelos pagos no ${provider}.`
  },
  rate_limit: {
    title: provider => `${provider} está ocupado agora`,
    body: provider => `Você atingiu o limite de requisições do ${provider}. Espere um momento e tente novamente.`
  },
  upstream_rate_limit: {
    title: (_provider, model) => `${model || 'Este modelo'} está ocupado agora`,
    body: (provider, model) =>
      `${model || 'Este modelo'} está com limite de requisições no upstream do ${provider}, não na sua conta. Tente novamente em instantes.`
  },
  overloaded: {
    title: provider => `${provider} está ocupado agora`,
    body: provider => `${provider} está sobrecarregado e não pôde aceitar esta requisição. Tente novamente em instantes.`
  },
  server_error: {
    title: provider => `${provider} está com problemas`,
    body: provider => `${provider} retornou um erro de servidor. Tente novamente em instantes.`
  },
  timeout: {
    title: provider => `Não é possível acessar o ${provider}`,
    body: provider => `O Hermes não conseguiu acessar o ${provider}. Verifique sua conexão e tente novamente.`
  },
  stream_drop: {
    title: 'A resposta foi interrompida',
    body: 'A conexão caiu antes de a resposta terminar. Tente novamente para enviá-la de novo.'
  },
  no_reply: {
    title: 'A resposta não chegou',
    body: 'O Hermes concluiu este turno, mas nenhuma resposta chegou a esta janela. Tente novamente para enviá-la de novo.'
  },
  upstream_blocked: {
    title: provider => `${provider} bloqueou esta requisição`,
    body: provider =>
      `Um firewall na frente do ${provider} a recusou antes de ela chegar ao modelo. Troque de provedor ou defina um User-Agent personalizado para ele.`
  },
  ssl_cert_verification: {
    title: provider => `Não é possível verificar a conexão com o ${provider}`,
    body: provider =>
      `Um proxy ou um repositório de certificados desatualizado bloqueou a conexão segura com o ${provider}. O guia de configuração mostra como corrigir.`
  },
  context_overflow: {
    title: 'Este chat está longo demais',
    body: (_provider, model) =>
      `A conversa não cabe mais na janela de contexto ${model ? `do ${model}` : 'do modelo'}. Comprima-a para continuar.`
  },
  payload_too_large: {
    title: 'Esta mensagem é grande demais',
    body: provider =>
      `A requisição, incluindo anexos, passa do limite de tamanho do ${provider}. Comprima a conversa ou remova os anexos.`
  },
  model_not_found: {
    title: (_provider, model) => `${model || 'Este modelo'} não está disponível`,
    body: (provider, model) =>
      `O ${provider} não oferece ${model || 'este modelo'} na sua conta. Escolha outro modelo.`
  },
  provider_policy_blocked: {
    title: (provider, model) => `As configurações do ${provider} bloqueiam ${model || 'este modelo'}`,
    body: provider =>
      `Suas configurações de privacidade do ${provider} excluem todos os endpoints deste modelo. Altere-as no ${provider} ou escolha outro modelo.`
  },
  data_policy_denied: {
    title: 'Este chat precisa de um modelo que não treina com seus dados',
    body: (provider, model) =>
      `Este chat contém um resultado de um app conectado. ${model || 'Este modelo'} no ${provider} pode treinar com seus dados, então o Hermes não o enviou. Escolha um modelo que não faça isso ou comece um novo chat.`
  },
  content_policy_blocked: {
    title: provider => `${provider} recusou esta mensagem`,
    body: provider => `O filtro de segurança do ${provider} a recusou. Edite a mensagem e envie-a novamente.`
  },
  format_error: {
    title: provider => `${provider} rejeitou esta requisição`,
    body: provider =>
      `O ${provider} não pôde aceitar como esta conversa está estruturada. Troque de provedor ou comece um novo chat se continuar acontecendo.`
  },
  truncated: {
    title: 'A resposta foi cortada',
    body: (_provider, model) =>
      `${model || 'O modelo'} parou antes de terminar a resposta. Continue para retomar de onde parou.`
  },
  invalid_response: {
    title: 'Não foi possível ler a resposta',
    body: provider => `O ${provider} devolveu uma resposta vazia ou quebrada. Tente novamente em instantes.`
  },
  empty_response: {
    title: 'Não foi possível obter uma resposta',
    body: provider => `O ${provider} não retornou nada para esta mensagem. Tente novamente em instantes.`
  },
  loop_error: {
    title: 'O Hermes não conseguiu concluir esta etapa',
    body: 'Algo deu errado ao processar a resposta. Tente novamente; se acontecer de novo, envie diagnósticos pelos detalhes.'
  },
  SESSION_OWNER_BUSY: {
    title: 'O Hermes está ocupado neste chat',
    body: 'Outro turno está em execução aqui e sua mensagem não pôde entrar na fila dele. Nada foi enviado. Tente novamente quando esse turno terminar.'
  },
  cron_session_read_only: {
    title: 'Este chat pertence a uma tarefa agendada',
    body: 'Ele executa apenas essa tarefa, então sua mensagem não foi executada. Comece um novo chat para enviá-la.'
  },
  session_read_only: {
    title: 'Este chat é somente leitura',
    body: 'É um histórico armazenado que o Hermes pode mostrar, mas não continuar, então sua mensagem não foi executada. Comece um novo chat para enviá-la.'
  },
  workspace_unavailable: {
    title: 'A pasta deste chat não existe mais',
    body: 'A pasta em que este chat trabalha foi movida ou excluída, então sua mensagem não foi executada. Recrie a pasta ou use Mover para projeto para dar outra ao chat, e tente novamente.'
  },
  launch_credentials_unavailable: {
    title: 'A chave de API deste chat mudou',
    body: 'Este chat começou com uma chave de API que desde então mudou ou foi removida, então sua mensagem não foi enviada. Um chat aberto nunca troca sozinho para outra chave. Comece uma nova sessão para usar sua chave atual.'
  },
  local_runtime_unavailable: {
    title: 'Não é possível acessar o servidor de modelos local',
    body: 'O servidor de modelos local ainda não está servindo: pode ainda estar iniciando. Tente novamente em instantes ou troque para outro modelo.',
    bodyNoRetry:
      'No app desktop do Hermes, escolha Instalar runtime se ele estiver faltando, ou Ativar se já estiver instalado. Você também pode executar `hermes model` em um terminal ou trocar de modelo.'
  },
  SESSION_OWNER_UNCONFIRMED: {
    title: 'Sua mensagem pode já estar na fila',
    body: 'O gateway não confirmou sua mensagem a tempo. Se ela entrou na fila, será executada quando o turno anterior terminar ou for resolvido. Verifique o chat antes de enviá-la novamente.'
  },
  agent_init_failed: {
    title: 'Não foi possível iniciar este chat',
    body: provider =>
      `O Hermes não conseguiu conectar ao ${provider} para este chat. Tente novamente; se continuar falhando, verifique o provedor nas Configurações.`
  },
  SESSION_NOT_OWNED: {
    title: 'Chat aberto em outro lugar',
    body: 'Este chat está aberto em outra janela do Hermes ou em um terminal. Comece um novo chat aqui, ou feche-o lá primeiro.'
  },
  disk_full: {
    title: 'Seu disco está cheio',
    body: 'O Hermes não conseguiu salvar esta conversa. Libere espaço e tente novamente.'
  },
  free_tier_disabled: {
    title: 'Faça login para continuar conversando',
    body: 'Faça login com uma conta Nous para continuar conversando, é grátis.'
  },
  free_tier_rate_limited: {
    title: 'Cota gratuita esgotada',
    body: 'Faça login ou cadastre-se no Nous Portal para continuar, ou conecte outro provedor.'
  },
  free_tier_at_capacity: {
    title: 'O plano gratuito está ocupado',
    body: 'Faça login para pular a fila, é grátis, ou tente novamente em instantes.'
  },
  free_tier_model_not_free: {
    title: 'Este modelo precisa de login',
    body: 'Por enquanto, o Hermes usa o modelo gratuito. Faça login com uma conta Nous para ter mais modelos, é grátis.'
  },
  free_tier_route: {
    title: 'Não é possível acessar o modelo gratuito',
    body: 'Faça login com uma conta Nous, é grátis, ou verifique a configuração NOUS_INFERENCE_BASE_URL.'
  },
  free_tier_outage: {
    title: 'O modelo gratuito está com problemas',
    body: 'Tente enviar sua mensagem novamente em um minuto.'
  },
  free_tier_refused: {
    title: 'Faça login para continuar conversando',
    body: 'Fazer login com uma conta Nous é grátis.'
  },
  usage_window: {
    title: 'Uso incluído esgotado',
    body: 'O uso incluído do seu plano está esgotado até ser renovado. Adicione créditos em /billing topup para continuar.'
  },
  compression_deferred: {
    title: 'Este chat precisa ser resumido primeiro',
    body: 'O Hermes encurta um chat longo antes de poder responder. Nada se perde. Envie a sua mensagem de novo em um instante.',
    bodyNoRetry: 'Alguns scripts podem ter rodado. Confira os resultados deles antes de continuar.'
  },
  local_model_not_found: {
    title: (provider, model) => `${model || 'Este modelo local'} não foi encontrado neste computador`,
    body: 'Ele pode ter sido excluído, ou o nome foi digitado errado. A sua mensagem não foi enviada a nenhum modelo. Escolha outro modelo.'
  },
  local_pick_pending: {
    title: 'A troca para o modelo local não está concluída',
    body: 'A sua mensagem não foi enviada a nenhum modelo. Tente de novo para concluir a troca e confirme se for pedido, ou escolha outro modelo.'
  }
}
