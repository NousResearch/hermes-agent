import type { Translations } from './types'
import type { DataPolicyErrorCopy } from './types_data_policy'
import { zhRecallSources } from './zh_recall_sources'

type ThreadCopy = Translations['assistant']['thread']

// Error-card copy outside the per-code entries (lib/error-surface-copy.ts): the layer fallbacks used when a
// failure code has no own entry, and the data_policy_denied free-model card with its action labels.
// Partial like the rest of this locale: an untranslated layer falls back to English.
export const zhErrorCard: Pick<ThreadCopy, keyof DataPolicyErrorCopy | 'recallSources'> & {
  [K in 'errorLayerBodies' | 'errorLayers']: Partial<ThreadCopy[K]>
} = {
  recallSources: zhRecallSources,
  errorUpgradePlan: '升级套餐',
  errorChooseCompressionModel: '选择压缩模型',
  errorDataPolicyFreeModel: {
    title: '免费模型无法读取此聊天',
    body: '此聊天包含来自已连接应用的结果，而免费模型可能会用你的数据进行训练。升级套餐后即可使用不训练的模型，或新建一个不含该结果的聊天。'
  },
  errorLayers: {
    auth: '认证错误',
    billing: '额度不足',
    disk: '磁盘已满',
    endpoint: '自定义端点错误',
    gateway: '无法发送你的消息',
    generic: '本轮失败',
    provider: '模型服务商错误',
    runtime: '本地运行时错误',
    streaming: '流式连接错误'
  },
  errorLayerBodies: {
    generic: 'Hermes 回复时出现问题。请重试；若问题持续，请复制错误详情。',
    provider: 'AI 服务无法完成此请求。请稍后重试或切换服务商。',
    endpoint: 'Hermes 无法连接到你的自定义模型服务器。请确认它正在运行，然后重新发送消息。',
    streaming: '回复完成前连接已断开。请重试以重新发送。'
  }
}
