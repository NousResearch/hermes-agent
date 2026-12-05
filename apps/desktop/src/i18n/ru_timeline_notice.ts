import { RU_PLURAL } from './ru_plural'

// The English protocol titles are also present in stored histories. The goal or
// command following the title belongs to the user and must retain its spelling.
const taskStatus: Record<string, string> = {
  Completed: 'завершено',
  Failed: 'ошибка',
  Cancelled: 'отменено',
  Interrupted: 'прервано',
  'Timed Out': 'истекло время ожидания',
  Stalled: 'нет ответа',
  Unknown: 'статус неизвестен',
  Incomplete: 'выполнено частично',
  'Finished with Issues': 'завершено с ошибками'
}

const processStatus: Record<string, string> = {
  Terminated: 'остановлен',
  Lost: 'связь потеряна',
  Finished: 'завершён',
  Failed: 'завершился ошибкой'
}

export function russianTimelineNotice(kind: unknown, text: string): string {
  switch (kind) {
    case 'model_switch':
      return 'Модель изменена'

    case 'auto_continue':
      return 'Прерванный запрос возобновлён'

    case 'personality_switch':
      return 'Стиль общения изменён'
    case 'process_complete': {
      if (text === 'background process finished') {
        return 'Фоновый процесс завершён'
      }

      const batch = /^(\d+) Background Processes Finished$/.exec(text)

      if (batch) {
        return `Завершено фоновых процессов: ${batch[1]}`
      }

      const match = /^Background Process (Terminated|Lost|Finished|Failed)(?: \(exit (-?\d+|\?)\))?(: [\s\S]*)?$/.exec(
        text
      )

      if (!match) {
        return text
      }

      const exit = match[2] ? ` (код выхода ${match[2]})` : ''

      return `Фоновый процесс: ${processStatus[match[1]]}${exit}${match[3] ?? ''}`
    }

    case 'async_delegation_complete': {
      if (text === 'background agent work finished') {
        return 'Фоновая работа завершена'
      }

      const count = /^(\d+) background agents? finished$/.exec(text)

      if (count) {
        return `Завершили работу фоновые помощники: ${count[1]}`
      }

      const match = /^Subagent Task(s?) ([A-Za-z ]+): ([\s\S]*)$/.exec(text)

      if (!match || !Object.hasOwn(taskStatus, match[2])) {
        return text
      }

      let goal = match[3]

      if (match[1]) {
        goal = goal.replace(
          / \((\d+) tasks\)$/,
          (_, n: string) => ` (${n} ${RU_PLURAL(n, 'задача', 'задачи', 'задач')})`
        )
      }

      return `${match[1] ? 'Фоновые задачи' : 'Фоновая задача'} (${taskStatus[match[2]]}): ${goal === 'Background task' ? 'Фоновая задача' : goal}`
    }

    default:
      return text
  }
}
