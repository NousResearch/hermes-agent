import type { Translations } from './types'
import type { DataPolicyErrorCopy } from './types_data_policy'

type ThreadCopy = Translations['assistant']['thread']

export const ptErrorCard: Pick<ThreadCopy, 'errorLayerBodies' | 'errorLayers' | keyof DataPolicyErrorCopy> = {
  errorUpgradePlan: 'Fazer upgrade do plano',
  errorChooseCompressionModel: 'Escolher modelo de compressão',
  errorDataPolicyFreeModel: {
    title: 'Modelos gratuitos não podem ler este chat',
    body: 'Este chat contém um resultado de um app conectado, e modelos gratuitos podem treinar com seus dados. Faça upgrade para usar um modelo que não faz isso, ou comece um novo chat sem esse resultado.'
  },
  errorLayers: {
    auth: 'Problema de login',
    billing: 'Sem créditos',
    disk: 'Disco cheio',
    endpoint: 'Não é possível acessar seu servidor de modelos',
    gateway: 'Não foi possível enviar sua mensagem',
    generic: 'O Hermes não conseguiu terminar esta resposta',
    provider: 'O serviço de IA retornou um erro',
    runtime: 'O Hermes encontrou um problema',
    streaming: 'A resposta foi interrompida'
  },
  errorLayerBodies: {
    auth: 'O serviço de IA rejeitou seu login. Verifique as credenciais deste provedor e envie sua mensagem novamente.',
    billing: 'Sua conta não tem mais créditos para este provedor. Adicione créditos ou troque de provedor e envie novamente.',
    disk: 'Seu disco está cheio, então o Hermes não conseguiu salvar esta conversa. Libere espaço e tente novamente.',
    endpoint:
      'O Hermes não consegue acessar seu servidor de modelos personalizado. Verifique se ele está em execução e envie sua mensagem novamente.',
    gateway:
      'O Hermes encontrou um problema interno ao iniciar esta resposta. Envie sua mensagem novamente; se continuar acontecendo, envie diagnósticos.',
    generic: 'Algo deu errado enquanto o Hermes respondia. Tente novamente ou copie os detalhes se continuar acontecendo.',
    provider: 'O serviço de IA não conseguiu concluir esta solicitação. Tente novamente em instantes ou troque de provedor.',
    runtime:
      'O Hermes encontrou um problema interno ao iniciar esta resposta. Envie sua mensagem novamente; se continuar acontecendo, envie diagnósticos.',
    streaming: 'A conexão caiu antes de a resposta terminar. Tente novamente para enviá-la de novo.'
  }
}
