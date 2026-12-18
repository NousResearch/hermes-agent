// The project instructions dialog's copy (de), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const deProjectInstructions: ProjectInstructionsTranslations = {
  menu: 'Projektanweisungen…',
  title: 'Projektanweisungen',
  description:
    'Die Regeln, die ein neuer Chat in diesem Projekt lädt, für jeden Ordner. Speichern gilt für neue Chats; bereits geöffnete Chats behalten ihre Anweisungen.',
  loading: 'Anweisungen werden gelesen…',
  loadFailed: 'Projektanweisungen konnten nicht gelesen werden',
  conflict: 'Diese Ordner laden unterschiedliche Regeln. Ein neuer Chat folgt dem Ordner, in dem er startet.',
  primary: 'Neue Chats starten hier',
  missingFolder: 'Ordner nicht gefunden',
  noRules: 'Keine Anweisungsdateien. Ein neuer Chat startet hier ohne Projektregeln.',
  status: {
    loaded: 'Geladen',
    truncated: 'Geladen, auf die Größenbegrenzung gekürzt',
    flagged: 'Geladen, von der Sicherheitsprüfung markiert',
    shadowed: 'Nicht geladen: eine Datei mit höherer Priorität gewinnt',
    blocked: 'Nicht geladen: von der Sicherheitsprüfung blockiert',
    empty: 'Nicht geladen: leer',
    unreadable: 'Nicht geladen: nicht lesbar',
    skipped: 'Nicht geladen: außerhalb des Projekts',
    suppressed: 'Nicht geladen: Hermes-Installationsordner'
  },
  tokens: count => `~${count.toLocaleString()} Tokens`,
  fileLabel: name => `${name} dieses Ordners`,
  editHint: 'Eine .hermes.md hier hat Vorrang vor AGENTS.md, CLAUDE.md und .cursorrules.',
  editPlaceholder: 'Regeln, die jeder neue Chat in diesem Ordner befolgen soll…',
  notCreated: 'Noch nicht angelegt. Speichern legt die Datei an.',
  saved: 'Gespeichert. Neue Chats in diesem Ordner verwenden sie.',
  saveFailed: 'Projektanweisungen konnten nicht gespeichert werden',
  stale:
    'Diese Datei wurde nach dem Öffnen auf der Festplatte geändert, deshalb wurde Ihre Änderung nicht gespeichert. Laden Sie neu, um die aktuelle Datei zu sehen.',
  reload: 'Neu laden',
  linked: 'Diese Datei ist eine Verknüpfung. Bearbeiten Sie stattdessen die Datei, auf die sie zeigt.',
  managed:
    'Projektanweisungen werden für diesen Agenten verwaltet und können hier weder angezeigt noch bearbeitet werden.'
}
