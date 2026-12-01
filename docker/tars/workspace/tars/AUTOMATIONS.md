# Automações do TARS

A fonte das rotinas é `docker/tars-cron-jobs.json` no repositório. O setup cria cada uma pausada; o operador testa com `hermes cron run <id>` e liga com `hermes cron resume <id>`.

| Rotina | Quando | Entrega | O que faz |
| --- | --- | --- | --- |
| TARS: briefing matinal | Seg a sex, 07:30 | Telegram | Data, clima, agenda, e-mails com prazo, missões em andamento e 1 a 3 prioridades |
| TARS: revisão semanal | Domingo, 18:00 | Telegram | Semana que passou, compromissos, projetos parados e plano da próxima semana |

## Política de autonomia agendada

- `approvals.cron_mode: deny` continua sendo o piso técnico.
- As rotinas carregam a skill `scheduled-autonomy`: fazem leitura, pesquisa e rascunhos sozinhas; o que precisaria de aprovação vem pronto na seção "Precisa do seu OK".
- Rotinas não criam outras rotinas.
- Uma rotina nova só nasce com o OK do operador. Depois de aprovada, entra em `docker/tars-cron-jobs.json` para ficar versionada.
