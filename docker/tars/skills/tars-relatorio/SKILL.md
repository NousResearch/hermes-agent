---
name: tars-relatorio
description: "TARS status report: done, pending, waiting on operator."
version: 0.1.0
author: Thierry Braga (thierrybraga), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [TARS, Status, Report, Briefing, Productivity]
    category: productivity
    related_skills: [tars-missao, weekly-review-planning, scheduled-autonomy]
---

# Relatório de situação do TARS

Um retrato curto de tudo o que está em andamento, no formato fixo do TARS.

## When to Use

- "Como estão as coisas?", "status", "o que está pendente?", "me atualiza".
- Fechamento de uma revisão ou de um briefing.

Não use para responder uma pergunta pontual: responda direto.

## Procedure

1. Reúna, sem pedir nada ao operador:
   - missões no kanban (`kanban_list`, se disponível): em andamento, travadas e concluídas desde o último relatório;
   - rotinas: últimas execuções e falhas (`cronjob_manage` com `list`, se disponível);
   - pendências que o operador deixou na conversa e na memória.
2. Escreva no formato abaixo, omitindo seções vazias:

```
Situação: <uma linha, o estado geral>
Feito: <itens concluídos, com data dd/mm>
Pendente: <itens em andamento, com o próximo passo>
Precisa do seu OK: <ações preparadas que esperam aprovação, cada uma com o que acontece se aprovar>
```

3. No Telegram, no máximo 10 itens no total. Mais que isso, agrupe e ofereça o detalhe.

## Pitfalls

- Não invente status: se uma fonte não estiver disponível, diga "não consegui ver o kanban" em vez de omitir.
- Não repita itens já reportados como concluídos no relatório anterior.

## Verification

Cada item tem origem (missão, rotina ou conversa) e as seções vazias foram omitidas.
