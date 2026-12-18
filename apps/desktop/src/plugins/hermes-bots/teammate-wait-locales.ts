import { TEAMMATE_WAIT_EN, type TeammateWaitMessages } from './teammate-wait-locales-en'

export type { TeammateWaitMessages }

const ja: TeammateWaitMessages = {
  title: 'チームメイトの応答待ち',
  queued: '待機中',
  claimed: '受付済み',
  working: '作業中',
  waitingClarify: 'あなたの回答待ち — 質問に答えてください',
  waitingApproval: 'あなたの承認待ち — 承認または拒否',
  failed: reason => `失敗: ${reason}`,
  reasons: {
    provider_auth_or_access: 'モデルプロバイダーがキーを拒否',
    provider_quota_limit: 'プロバイダーのクレジット切れ',
    provider_rate_limit: 'プロバイダーのレート制限',
    provider_server_error: 'プロバイダーに接続できません',
    missing_config: 'モデルが未設定',
    model_unavailable: 'モデルが利用できません',
    context_overflow: 'コンテキストが上限',
    runtime_offline: 'オフライン',
    queued_expired: '受け取られませんでした',
    delivery_timeout: 'タイムアウト',
    agent_blocked: 'ブロック中',
    cancelled: 'キャンセル',
    unknown: '不明なエラー'
  },
  unknownOutcome: '結果不明',
  open: '開く',
  dismiss: '閉じる',
  neverResent:
    'ここにある依頼は自動で再送されません。結果不明の場合、相手がすでに実行した可能性があります。もう一度頼む前にそのチャットを確認してください。',
  stale: '更新できませんでした — 最後に確認した状態を表示しています。'
}

const zh: TeammateWaitMessages = {
  title: '等待队友',
  queued: '排队中',
  claimed: '已接收',
  working: '处理中',
  waitingClarify: '等待你 — 请回答它的问题',
  waitingApproval: '等待你 — 请批准或拒绝',
  failed: reason => `失败：${reason}`,
  reasons: {
    provider_auth_or_access: '模型服务商拒绝了密钥',
    provider_quota_limit: '服务商额度已用完',
    provider_rate_limit: '服务商限流中',
    provider_server_error: '无法连接服务商',
    missing_config: '尚未配置模型',
    model_unavailable: '模型不可用',
    context_overflow: '上下文已满',
    runtime_offline: '已离线',
    queued_expired: '未被接收',
    delivery_timeout: '超时',
    agent_blocked: '已被阻止',
    cancelled: '已取消',
    unknown: '未知错误'
  },
  unknownOutcome: '结果未知',
  open: '打开',
  dismiss: '忽略',
  neverResent: '这里的请求永远不会自动重发。结果未知表示队友可能已经执行——再次请求前请先打开它的聊天查看。',
  stale: '无法刷新——显示的是上次已知的状态。'
}

const zhHant: TeammateWaitMessages = {
  title: '等待隊友',
  queued: '排隊中',
  claimed: '已接收',
  working: '處理中',
  waitingClarify: '等待你 — 請回答它的問題',
  waitingApproval: '等待你 — 請核准或拒絕',
  failed: reason => `失敗：${reason}`,
  reasons: {
    provider_auth_or_access: '模型服務商拒絕了金鑰',
    provider_quota_limit: '服務商額度已用完',
    provider_rate_limit: '服務商限流中',
    provider_server_error: '無法連線服務商',
    missing_config: '尚未設定模型',
    model_unavailable: '模型無法使用',
    context_overflow: '上下文已滿',
    runtime_offline: '已離線',
    queued_expired: '未被接收',
    delivery_timeout: '逾時',
    agent_blocked: '已被封鎖',
    cancelled: '已取消',
    unknown: '未知錯誤'
  },
  unknownOutcome: '結果未知',
  open: '開啟',
  dismiss: '忽略',
  neverResent: '這裡的請求永遠不會自動重送。結果未知表示隊友可能已經執行——再次請求前請先開啟它的聊天查看。',
  stale: '無法重新整理——顯示的是上次已知的狀態。'
}

export const TEAMMATE_WAIT_LOCALES = { en: TEAMMATE_WAIT_EN, ja, zh, 'zh-hant': zhHant }
