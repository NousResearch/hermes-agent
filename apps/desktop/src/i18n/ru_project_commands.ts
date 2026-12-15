import type { ProjectCommandsCopy } from './types_project_commands'

export const ruProjectCommands: ProjectCommandsCopy = {
  menu: 'Команды проекта',
  heading: project => `Команды проекта · ${project}`,
  review: 'Проверить команды проекта…',
  reviewChanged: 'Команды изменились. Проверьте их…',
  reviewTitle: 'Проверка команд проекта',
  reviewIntro: file =>
    `Эти команды взяты из ${file}. Каждая запускается только по вашему выбору, в новой вкладке терминала на этом устройстве.`,
  reviewChangedIntro: file =>
    `${file} изменился с тех пор, как вы ему доверились. Проверьте каждую команду, прежде чем доверять этой версии.`,
  trust: 'Доверять этим командам',
  folder: 'Папка',
  environment: 'Окружение',
  platforms: 'Платформы',
  allPlatforms: 'Все',
  none: 'Нет',
  neverRun: 'В этом worktree ещё не запускалась',
  lastPassed: when => `Последний запуск успешен · ${when}`,
  lastFailed: (code, when) => `Последний запуск завершился ошибкой (код ${code}) · ${when}`,
  skipped: count => `Пропущено записей с нарушением правил: ${count}`,
  invalid: 'Файл команд не является корректным JSON со списком "commands".',
  tooLarge: 'Файл команд слишком большой для чтения.',
  missing: label => `«${label}» больше нет в файле команд проекта.`,
  exited: (label, code) => `${label} завершилась с кодом ${code}. Запустите её снова из меню терминала.`
}
