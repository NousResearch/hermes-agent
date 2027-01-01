import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** The unsent chat's project tab on the composer (portal-project-tab.tsx). */
export interface ProjectTabCopy {
  choose: string
  trigger: (name: string) => string
  search: string
  newProject: string
  newNamed: (name: string) => string
  openFolder: string
  none: string
  noFolder: string
  empty: string
  list: string
  failed: string
}

const COPY: Record<BundledLocale, ProjectTabCopy> = {
  en: {
    choose: 'Choose a project',
    trigger: n => `Project for this chat: ${n}`,
    search: 'Search projects',
    newProject: 'New project…',
    newNamed: n => `New project “${n}”…`,
    openFolder: 'Open a folder…',
    none: 'No project',
    noFolder: 'No folder',
    empty: 'No matching projects',
    list: 'Projects',
    failed: 'Could not change the project'
  },
  'pt-br': {
    choose: 'Escolher um projeto',
    trigger: n => `Projeto deste chat: ${n}`,
    search: 'Buscar projetos',
    newProject: 'Novo projeto…',
    newNamed: n => `Novo projeto “${n}”…`,
    openFolder: 'Abrir uma pasta…',
    none: 'Nenhum projeto',
    noFolder: 'Nenhuma pasta',
    empty: 'Nenhum projeto correspondente',
    list: 'Projetos',
    failed: 'Não foi possível carregar os projetos'
  },
  fr: {
    choose: 'Choisir un projet',
    trigger: n => `Projet de cette discussion : ${n}`,
    search: 'Rechercher des projets',
    newProject: 'Nouveau projet…',
    newNamed: n => `Nouveau projet « ${n} »…`,
    openFolder: 'Ouvrir un dossier…',
    none: 'Aucun projet',
    noFolder: 'Aucun dossier',
    empty: 'Aucun projet correspondant',
    list: 'Projets',
    failed: 'Impossible de changer de projet'
  },
  de: {
    choose: 'Projekt wählen',
    trigger: n => `Projekt für diesen Chat: ${n}`,
    search: 'Projekte suchen',
    newProject: 'Neues Projekt…',
    newNamed: n => `Neues Projekt „${n}“…`,
    openFolder: 'Ordner öffnen…',
    none: 'Kein Projekt',
    noFolder: 'Kein Ordner',
    empty: 'Keine passenden Projekte',
    list: 'Projekte',
    failed: 'Projekt konnte nicht geändert werden'
  },
  es: {
    choose: 'Elegir un proyecto',
    trigger: n => `Proyecto de este chat: ${n}`,
    search: 'Buscar proyectos',
    newProject: 'Nuevo proyecto…',
    newNamed: n => `Nuevo proyecto «${n}»…`,
    openFolder: 'Abrir una carpeta…',
    none: 'Sin proyecto',
    noFolder: 'Sin carpeta',
    empty: 'No hay proyectos que coincidan',
    list: 'Proyectos',
    failed: 'No se pudo cambiar el proyecto'
  },
  ja: {
    choose: 'プロジェクトを選択',
    trigger: n => `このチャットのプロジェクト: ${n}`,
    search: 'プロジェクトを検索',
    newProject: '新しいプロジェクト…',
    newNamed: n => `新しいプロジェクト「${n}」…`,
    openFolder: 'フォルダーを開く…',
    none: 'プロジェクトなし',
    noFolder: 'フォルダーなし',
    empty: '一致するプロジェクトはありません',
    list: 'プロジェクト',
    failed: 'プロジェクトを変更できませんでした'
  },
  zh: {
    choose: '选择项目',
    trigger: n => `此对话的项目：${n}`,
    search: '搜索项目',
    newProject: '新建项目…',
    newNamed: n => `新建项目“${n}”…`,
    openFolder: '打开文件夹…',
    none: '无项目',
    noFolder: '无文件夹',
    empty: '没有匹配的项目',
    list: '项目',
    failed: '无法更改项目'
  },
  'zh-hant': {
    choose: '選擇專案',
    trigger: n => `此對話的專案：${n}`,
    search: '搜尋專案',
    newProject: '新增專案…',
    newNamed: n => `新增專案「${n}」…`,
    openFolder: '開啟資料夾…',
    none: '無專案',
    noFolder: '無資料夾',
    empty: '沒有符合的專案',
    list: '專案',
    failed: '無法變更專案'
  },
  ru: {
    choose: 'Выбрать проект',
    trigger: n => `Проект этого чата: ${n}`,
    search: 'Поиск проектов',
    newProject: 'Новый проект…',
    newNamed: n => `Новый проект «${n}»…`,
    openFolder: 'Открыть папку…',
    none: 'Без проекта',
    noFolder: 'Без папки',
    empty: 'Нет подходящих проектов',
    list: 'Проекты',
    failed: 'Не удалось сменить проект'
  },
  ar: {
    choose: 'اختيار مشروع',
    trigger: n => `مشروع هذه المحادثة: ${n}`,
    search: 'البحث في المشاريع',
    newProject: 'مشروع جديد…',
    newNamed: n => `مشروع جديد «${n}»…`,
    openFolder: 'فتح مجلد…',
    none: 'بلا مشروع',
    noFolder: 'بلا مجلد',
    empty: 'لا توجد مشاريع مطابقة',
    list: 'المشاريع',
    failed: 'تعذّر تغيير المشروع'
  }
}

export const projectTabCopy = redesignCopy('projectTab', COPY)

export function useProjectTabCopy(): ProjectTabCopy {
  return projectTabCopy(useI18n().locale)
}
