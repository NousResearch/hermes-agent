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
    inUseForWatching: '正在用于留意',
    checkedEvery: (minutes: number) => `每 ${minutes} 分钟`,
    checkedFewTimesADay: '每天几次，在你通常活跃的时候',
    inactive: '未运行：其留意任务已关闭或不存在',
    unmatchedGrant: (app: string, label: string) =>
      `Hermes 保存了一个留意项“${label}”，但它没有指向这里任何一个具体的 ${app} 账户，所以不会读取任何账户。请先停止它，再为你想要的账户开启留意。`,
    stopThisWatch: '停止此留意',
    lastNeededYou: (reason: string) => `最近需要你处理的：${reason}`,
    lastForDigest: (reason: string) => `最近存入摘要的：${reason}`,
    nameFirst: (app: string) =>
      `请先给这个账户命名（在其菜单中选择“重命名”），这样 Hermes 才能把它和你的其他 ${app} 账户区分开。`,
    pushArrived: (when: string) => `已收到推送更新 ${when}`,
    noLongerConnected: '已不再连接',
    staleSignIn: (name: string) =>
      `Hermes 之前在关注一个已不再连接的 ${name} 登录，因此无法检查它。请为重新连接的账号打开关注，以继续关注。`,
    stopOld: '停止关注旧登录',
    stoppingUnconfirmed: '已停止。Nous Portal 尚未确认；Hermes 会继续请求，并忽略之后仍发来的内容。',
    stoppingVendorCleanup: (app: string) =>
      `已停止。Nous Portal 已结束关注；${app} 那边的清理仍在进行，每小时重试一次。Hermes 会忽略之后仍发来的内容。`
  },
  panel: {
    title: '感知',
    subtitle: 'Hermes 在它留意的帐户中注意到的内容。',
    empty: 'Hermes 没有留意任何帐户。打开一个已连接的应用并开启“让 Hermes 留意这里”。',
    loadFailed: '无法加载。',
    retry: '重试',
    today: '今天',
    settings: 'Hermes 何时提醒你',
    steppedIn: (n: number) => `Hermes 今天提醒了你 ${n} 次`,
    dailyLimitReached: (n: number) => `已达每日上限：Hermes 又把 ${n} 条留到了摘要中`,
    itemsSorted: '已分拣项目',
    costToday: '今日费用',
    costUnderCent: '不到 $0.01',
    savedForDigest: '留到摘要中',
    items: (count: number) => `${count} 项`,
    quietHours: '免打扰时段',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to}（${source}）`,
    quietSource: { activity: '根据你平时活跃的时间', config: '按你的配置', default: '通常的夜间时段' },
    quietHint: '只有重要发件人时 Hermes 才会提醒',
    quietNow: '当前为免打扰',
    digestAt: '每日摘要',
    nextDigest: (when: string) => `下次 ${when}`,
    accounts: '留意中的帐户',
    sortedBy: (model: string) => `由 ${model} 分类`,
    importantPeople: 'Hermes 认为这些人很重要',
    importantPeopleEmpty: '还没有。Hermes 会从你写信和回复的对象中学习。',
    reasons: {
      acted: (_sent: number) => '你很快处理了 Hermes 关于他们的提醒',
      always: (_sent: number) => '你让 Hermes 总是让他们通过',
      emailed: (_sent: number) => '你给他们发过邮件',
      emailed_often: (sent: number) => `90 天内你给他们发过 ${sent} 封邮件`,
      never: (_sent: number) => '你让 Hermes 不要因他们打扰你',
      one_on_ones: (_sent: number) => '你和他们有一对一会议',
      recurring: (_sent: number) => '你们有共同的例会',
      reply_hour: (_sent: number) => '你通常一小时内回复',
      reply_hours: (_sent: number) => '你通常几小时内回复',
      slack: (_sent: number) => '你会回复他们的 Slack 消息',
      starred: (_sent: number) => '你会给他们的邮件加星标'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first}，${second}` : first),
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: '在你一天通常开始后不久',
      config: '按你的配置',
      default: '在 Hermes 了解你一天何时开始之前'
    }
  }
}
