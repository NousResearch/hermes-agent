import type { AwarenessCopy } from './types_awareness'

export const zhAwareness: AwarenessCopy = {
  watch: {
    title: '让 Hermes 留意这里',
    body: 'Hermes 会在这里读取新邮件、日程和消息，告诉你哪些需要你关注。它从不发送任何内容。',
    learnMore: '留意功能如何运作',
    switchLabel: (name: string) => `让 Hermes 留意 ${name}`,
    failed: '无法更改留意设置',
    statusOff: '关闭',
    statusWatching: (detail: string) => `留意中 · ${detail}`,
    lastChecked: (when: string) => `上次检查 ${when}`,
    couldntCheck: (when: string) => `无法检查（${when}）`,
    lastWorked: (when: string) => `上次成功 ${when}`,
    notCheckedYet: '尚未检查',
    paused: '已暂停',
    broken: (name: string) => `Hermes 无法检查 ${name}。它会再试一次；如果一直这样，请重新连接。`,
    details: '详情',
    inUseForWatching: '正在用于留意'
  },
  panel: {
    title: '感知',
    subtitle: 'Hermes 在它留意的帐户中注意到的内容。',
    empty: 'Hermes 没有留意任何帐户。打开一个已连接的应用并开启“让 Hermes 留意这里”。',
    loadFailed: '无法加载。',
    retry: '重试',
    today: '今天',
    settings: '设置',
    steppedIn: 'Hermes 提醒你的次数',
    steppedInValue: (used: number, cap: number) => `今天 ${used} / ${cap}`,
    itemsSorted: '已分拣项目',
    costToday: '今日费用',
    costUnderCent: '不到 $0.01',
    savedForDigest: '留到摘要中',
    items: (count: number) => `${count} 项`,
    quietHours: '免打扰时段',
    quietFrom: '从',
    quietTo: '到',
    quietHint: '只有重要发件人时 Hermes 才会提醒',
    quietNow: '当前为免打扰',
    dailyCap: '每天最多',
    dailyCapHint: '超出部分 Hermes 会留到摘要中',
    digestAt: '每日摘要',
    nextDigest: (when: string) => `下次 ${when}`,
    accounts: '留意中的帐户',
    saved: '已保存',
    saveFailed: '无法保存'
  }
}
