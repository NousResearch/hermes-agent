import { ruRecallSources } from './ru_recall_sources'
import type { Translations } from './types'
import type { DataPolicyErrorCopy } from './types_data_policy'

type ThreadCopy = Translations['assistant']['thread']

// The error card's per-code title and body (lib/error-surface-copy.ts), keyed by error_surface.code.
const ruErrorCodes: Partial<ThreadCopy['errorCodes']> = {
  cron_session_read_only: {
    title: 'Этот чат относится к запланированной задаче',
    body: 'Он только выполняет эту задачу, поэтому ваше сообщение не было выполнено. Начните новый чат, чтобы отправить его.'
  },
  session_read_only: {
    title: 'Этот чат только для чтения',
    body: 'Это сохранённая история, которую Hermes может показать, но не может продолжить, поэтому ваше сообщение не было выполнено. Начните новый чат, чтобы отправить его.'
  },
  workspace_unavailable: {
    title: 'Папка этого чата пропала',
    body: 'Папка, в которой работает этот чат, была перемещена или удалена, поэтому ваше сообщение не было выполнено. Создайте папку заново или назначьте чату другую через «Переместить в проект», затем повторите попытку.'
  },
  launch_credentials_unavailable: {
    title: 'Ключ API этого чата изменился',
    body: 'Этот чат был начат с ключом API, который с тех пор изменили или удалили, поэтому ваше сообщение не отправлено. Открытый чат никогда сам не переключается на другой ключ. Нажмите «Start new session», чтобы использовать текущий ключ.'
  },
  local_runtime_unavailable: {
    title: 'Не удаётся связаться с локальным сервером моделей',
    body: 'Локальный сервер моделей ещё не работает: возможно, он ещё запускается. Повторите попытку через минуту или переключитесь на другую модель.',
    bodyNoRetry:
      'Локальный сервер моделей выключен. Запустите его в настольном приложении Hermes или командой `hermes model` в терминале, либо переключитесь на другую модель.'
  },
  agent_init_failed: {
    title: 'Не удалось начать этот чат',
    body: provider =>
      `Hermes не удалось подключиться к ${provider} для этого чата. Повторите попытку; если ошибка не исчезнет, проверьте провайдера в настройках.`
  },
  usage_window: {
    title: 'Включённый объём исчерпан',
    body: 'Включённый объём вашего плана исчерпан до сброса. Пополните кредиты в /billing topup, чтобы продолжить.'
  },
  data_policy_denied: {
    title: 'Этому чату нужна модель, которая не обучается на ваших данных',
    body: (provider, model) =>
      `В этом чате есть результат из подключённого приложения. ${model || 'Эта модель'} у ${provider} может обучаться на ваших данных, поэтому Hermes его не отправил. Выберите модель, которая этого не делает, или начните новый чат.`
  }
}

export const ruErrorCard: Pick<ThreadCopy, keyof DataPolicyErrorCopy | 'recallSources'> & { errorCodes: typeof ruErrorCodes } = {
  recallSources: ruRecallSources,
  errorCodes: ruErrorCodes,
  errorUpgradePlan: 'Повысить тариф',
  errorChooseCompressionModel: 'Выбрать модель для сжатия',
  errorDataPolicyFreeModel: {
    title: 'Бесплатные модели не могут прочитать этот чат',
    body: 'В этом чате есть результат из подключённого приложения, а бесплатные модели могут обучаться на ваших данных. Повысьте тариф, чтобы использовать модель, которая этого не делает, или начните новый чат без этого результата.'
  }
}
