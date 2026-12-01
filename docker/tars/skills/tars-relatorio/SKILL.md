---
name: tars-relatorio
description: "TARS status report: done, pending, waiting on operator."
version: 0.2.0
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
   - pendências que o operador deixou na conversa e na memória;
   - o arquivo `/opt/data/workspace/tars/ultimo-relatorio.md`, se existir: data e itens do relatório anterior.
2. Escreva no formato abaixo, omitindo seções vazias:

```
Situação: <uma linha, o estado geral>
Feito: <itens concluídos, com data dd/mm>
Pendente: <itens em andamento, com o próximo passo>
```

   Se houver ações preparadas esperando aprovação, termine com o mesmo bloco da skill `scheduled-autonomy`:

```
### Precisa do seu OK
1. <ação> — <onde está o rascunho, comando exato ou diff>
Responda "ok 1", "ok todos" ou "não 1".
```

3. No Telegram, no máximo 10 itens no total. Mais que isso, agrupe e ofereça o detalhe.
4. Sobrescreva `/opt/data/workspace/tars/ultimo-relatorio.md` com a data de hoje (dd/mm/aaaa) e os itens de "Feito" que você acabou de reportar, uma linha cada. É o único arquivo que esta skill altera.

## Pitfalls

- Não invente status: se uma fonte não estiver disponível, diga "não consegui ver o kanban" em vez de omitir.
- Não repita itens que já estão em "Feito" no `ultimo-relatorio.md`.

## Verification

Cada item tem origem (missão, rotina ou conversa) e as seções vazias foram omitidas.
