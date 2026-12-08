import type { AwarenessCopy } from './types_awareness'

export const zhAwareness: AwarenessCopy = {
  watch: {
    title: '让 Hermes 留意这里',
    body: 'Hermes 会在这里读取新邮件、日程和消息，告诉你哪些需要你处理。它从不发送任何内容。',
    learnMore: '留意功能如何运作',
    switchLabel: (name: string) => `让 Hermes 留意 ${name}`,
    turnedOn: (name: string) => `Hermes 正在留意 ${name}`,
    turnedOff: (name: string) => `Hermes 已停止留意 ${name}`,
    failed: '无法更改留意设置',
    broken: (error: string) => `Hermes 无法检查此帐户：${error}`,
    lastChecked: (when: string) => `上次检查 ${when}`,
    notCheckedYet: '尚未检查',
    paused: '已暂停'
  },
  panel: {
    title: '感知',
    subtitle: '过去 24 小时内留意你的帐户所做的事。',
    empty: 'Hermes 没有留意任何帐户。打开一个已连接的应用并开启“让 Hermes 留意这里”。',
    loadFailed: '无法加载状态。',
    retry: '重试',
    wakes: '今日唤醒',
    wakesValue: (used: number, cap: number) => `${used} / ${cap}`,
    triage: '分拣调用',
    cost: '费用',
    waiting: '等待摘要',
    quietHours: '免打扰时段',
    quietFrom: '从',
    quietTo: '到',
    quietNow: '当前为免打扰',
    dailyCap: '每日唤醒次数',
    digestAt: '每日摘要',
    nextDigest: (when: string) => `下次 ${when}`,
    accounts: '留意中的帐户',
    saved: '已保存',
    saveFailed: '无法保存'
  }
}
