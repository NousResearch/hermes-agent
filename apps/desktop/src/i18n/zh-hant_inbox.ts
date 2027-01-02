import type { InboxCopy } from './types_inbox'

export const zhHantInbox: InboxCopy = {
  title: '收件匣',
  unreadCount: (count: number) => `${count} 則未讀`,
  loading: '正在載入收件匣…',
  loadFailed: '無法載入收件匣',
  unsupported: '此應用程式連線的 Hermes 不提供收件匣。如果是舊版本，請更新後再試一次。',
  emptyTitle: '尚無結果',
  emptyDesc: '此收件匣顯示排程工作傳送到這裡的結果。可在「排程工作」中查看工作的傳送設定與最近執行。',
  running: '執行中',
  all: '全部',
  unread: '未讀',
  caughtUp: '已全部讀完',
  showAll: '顯示所有結果',
  earlierResults: (count: number) => `${count} 則較早的結果`,
  failedCount: (count: number) => `${count} 則失敗`,
  runningCount: (count: number) => `${count} 則執行中`,
  noPreview: '已完成，但沒有回覆。',
  rowActions: (name: string) => `${name} 的操作`,
  refresh: '重新整理',
  refreshing: '正在重新整理…',
  markReadFailed: '無法將結果標記為已讀',
  markAllReadFailed: '無法將所有結果標記為已讀',
  newResultsTitle: (count: number) => `${count} 則新的排程工作結果`,
  newResultsBody: '開啟收件匣查看。',
  resultGone: '此結果已不在收件匣中。',
  waiting: {
    title: '等待你處理',
    count: (count: number) => `${count} 項等待你處理`,
    kinds: {
      approval: '核准',
      card: '受阻的卡片',
      lost_turn: '中斷的回合',
      question: '問題'
    },
    blocks: {
      chat: () => '此聊天正在等待你的回答',
      nothing: () => '聊天已繼續處理其他工作',
      queue: (held: number) => `此聊天已停止。等待中的訊息：${held}`,
      task: (held: number) => `卡片已停止。等待中的卡片：${held}`,
      turn: () => '正在執行的回合在等待你的回答'
    },
    choices: {
      once: '允許一次',
      session: '在此聊天中允許',
      deny: '拒絕',
      discard: '放手'
    },
    untitled: '未命名聊天',
    answerLabel: '你的回答',
    openChat: '開啟聊天',
    dismiss: '放棄問題',
    alreadyAnswered: (answer: string) => `已經回答過：${answer}`,
    inChat: '你之後已在此聊天中傳過訊息，問題已關閉。如果仍有需要，請在該聊天中回答。',
    seeChat: '此請求包含此處無法完整顯示的詳細資料。請開啟聊天以允許。',
    gone: '此項已不再等待你：已回答、已過期或聊天已不存在。',
    answerFailed: '無法傳送回答'
  }
}
