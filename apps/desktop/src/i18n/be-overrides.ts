/**
 * Function-valued catalog entries for the pack-only Belarusian locale (`be`).
 * Language packs carry strings only, so plural forms and the rotating composer
 * starters live here; the pack supplies every other string. Merged after the
 * registered packs in `resolveTranslations`, so these functions win over a
 * pack's single positional template for the same key.
 */

import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

function beNoun(count: number, one: string, few: string, many: string): string {
  const mod10 = Math.abs(count) % 10
  const mod100 = Math.abs(count) % 100

  if (mod10 === 1 && mod100 !== 11) {
    return one
  }

  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) {
    return few
  }

  return many
}

const tool = (count: number) => beNoun(count, 'інструмент', 'інструменты', 'інструментаў')
const toolCall = (count: number) => beNoun(count, 'выклік інструмента', 'выклікі інструмента', 'выклікаў інструмента')
const message = (count: number) => beNoun(count, 'паведамленне', 'паведамленні', 'паведамленняў')
const sessionUnread = (count: number) => beNoun(count, 'непрачытаная сесія', 'непрачытаныя сесіі', 'непрачытаных сесій')
const subagent = (count: number) => beNoun(count, 'субагент', 'субагенты', 'субагентаў')

export const beFunctionOverrides: TranslationOverride<Translations> = {
  composer: {
    portalPlaceholders: [
      agent => `Спытайце ў ${agent} што заўгодна`,
      agent => `Дайце ${agent} задачу`,
      agent => `Аўтаматызуйце што-небудзь з ${agent}`
    ],
    attachments: count => `${count} ${beNoun(count, 'далучэнне', 'далучэнні', 'далучэнняў')}`
  },
  simplifiedAgents: {
    chatCount: count => `${count} ${beNoun(count, 'чат', 'чаты', 'чатаў')}`,
    chatCountAtLeast: count => `${count}+ ${beNoun(count, 'чат', 'чаты', 'чатаў')}`
  },
  titlebar: {
    unreadSessions: count => `${count} ${sessionUnread(count)}`
  },
  profiles: {
    count: count => `${count} ${beNoun(count, 'профіль', 'профілі', 'профіляў')}`,
    skills: count => `${count} ${beNoun(count, 'навык', 'навыкі', 'навыкаў')}`,
    status: {
      unread: count => `${count} ${sessionUnread(count)}`,
      needsInput: count => `${count} ${beNoun(count, 'сесія чакае', 'сесіі чакаюць', 'сесій чакаюць')} вашага адказу`,
      working: count => `${count} ${beNoun(count, 'сесія працуе', 'сесіі працуюць', 'сесій працуюць')}`
    }
  },
  sidebar: {
    messageCount: count => `${count} ${message(count)}`,
    toolCallCount: count => `${count} ${toolCall(count)}`,
    row: {
      messageCount: count => `${count} ${message(count)}`
    },
    projects: {
      branchOff: () => ({ after: '', before: 'адгалінаванне ад ' })
    }
  },
  agents: {
    agentsCount: count => `${count} ${beNoun(count, 'агент', 'агенты', 'агентаў')}`,
    toolsCount: count => `${count} ${tool(count)}`
  },
  assistant: {
    mcpSetup: {
      toolCount: count => `${count} ${tool(count)}`
    },
    thread: {
      filesChanged: count => (count === 1 ? 'Зменены 1 файл' : `Зменена файлаў: ${count}`)
    },
    tool: {
      failedCalls: count => `Не ўдалося выканаць: ${count} ${toolCall(count)}`,
      notRecordedCalls: count => `Яшчэ ${count} ${toolCall(count)} не запісана`
    }
  },
  connectorsPage: {
    card: {
      fact: {
        tools: count => `${count} ${tool(count)}`,
        toolsOn: count => `Уключана: ${count} ${tool(count)}`,
        toolsOff: count => `Выключана: ${count} ${tool(count)}`
      }
    },
    dialog: {
      orgNote: count =>
        `Ваша арганізацыя выключыла ${count} ${beNoun(count, 'інструмент', 'інструменты', 'інструментаў')}.`
    },
    page: {
      matchesElsewhere: count =>
        `Яшчэ ${count} ${beNoun(count, 'супадзенне', 'супадзенні', 'супадзенняў')} у іншых групах.`
    },
    tools: {
      searchCountPlaceholder: count => `Пошук: ${count} ${tool(count)}`,
      showAllTools: count => `Паказаць усе (${count})`,
      summaryCount: count => `${count} ${tool(count)}`
    }
  },
  settings: {
    appearance: {
      embedsReset: count =>
        `Скінуць ${count} ${beNoun(count, 'дазволены сэрвіс', 'дазволеныя сэрвісы', 'дазволеных сэрвісаў')}`,
      pet: {
        count: count => `${count} ${beNoun(count, 'гадаванец', 'гадаванцы', 'гадаванцаў')}.`
      },
      tipsReset: count => `Паказаць ${count} ${beNoun(count, 'парада', 'парады', 'парад')} зноў`
    },
    mcp: {
      authenticatedMessage: (server, count) => `${server}: ${count} ${tool(count)}`
    },
    pluginPages: {
      pageCount: count => `${count} ${beNoun(count, 'старонка', 'старонкі', 'старонак')}`
    },
    plugins: {
      installModal: {
        skillsReady: names => (names.length === 1 ? `навык ${names[0]} гатовы` : `гатовыя навыкі: ${names.length}`),
        toolsConnected: count => `Падключана: ${count} ${tool(count)}`
      }
    },
    sessions: {
      messages: count => `${count} ${message(count)}`
    },
    toolsets: {
      modelCount: count => `${count} ${beNoun(count, 'мадэль', 'мадэлі', 'мадэляў')}`
    }
  },
  shell: {
    modelMenu: {
      poolAccounts: count => `${count} ${beNoun(count, 'акаўнт', 'акаўнты', 'акаўнтаў')}`
    },
    statusbar: {
      commitsBehind: (count, branch) => `${count} ${beNoun(count, 'каміт', 'каміты', 'камітаў')} пазаду ${branch}`,
      subagents: count => `${count} ${subagent(count)}`
    }
  },
  statusStack: {
    coding: {
      sessionBranches: count => `${count} ${beNoun(count, 'галіна', 'галіны', 'галін')}`
    },
    subagents: count => `${count} ${subagent(count)}`,
    tasksRunning: count => `${count} ${beNoun(count, 'задача выконваецца', 'задачы выконваюцца', 'задач выконваюцца')}`
  },
  zones: {
    tabCount: count => `${count} ${beNoun(count, 'укладка', 'укладкі', 'укладак')}`
  },
  skills: {
    bulkUpdated: count =>
      count === 1 ? 'Абноўлены 1 элемент для новых сесій.' : `Абноўлена элементаў: ${count} для новых сесій.`,
    hub: {
      findings: count => `${count} ${beNoun(count, 'знаходка', 'знаходкі', 'знаходак')}`,
      resultCount: (count, ms) =>
        `${count} ${beNoun(count, 'вынік', 'вынікі', 'вынікаў')}${ms !== null ? ` за ${ms} мс` : ''}`
    }
  },
  notifications: {
    more: count => `Яшчэ ${count} ${beNoun(count, 'апавяшчэнне', 'апавяшчэнні', 'апавяшчэнняў')}`
  }
}
