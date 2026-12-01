---
name: tars-missao
description: "Turn a long request into a kanban mission and report back."
version: 0.2.0
author: Thierry Braga (thierrybraga), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [TARS, Kanban, Missions, Long-Tasks, Productivity]
    category: productivity
    related_skills: [tars-relatorio, scheduled-autonomy, mcp-brasil, grounded-citations]
---

# Missão do TARS

Transforma um pedido longo em um cartão do kanban, para o trabalho seguir em segundo plano enquanto a conversa continua.

## When to Use

- O pedido vai levar mais que alguns minutos, tem várias etapas ou depende de esperar algo.
- O operador diz "deixa rodando", "me avisa quando terminar" ou "toca isso".

Não use para perguntas que se resolvem em uma resposta, nem para rotinas recorrentes (proponha cron).

## Procedure

1. Defina em uma frase o **objetivo** e o **critério de pronto**: o que o operador recebe no fim.
2. Liste até 3 **riscos** ou pontos que podem precisar de aprovação (envio externo, gasto, push, apagar algo).
3. Se faltar algo indispensável para começar, pergunte antes, em uma linha. Se não, siga.
4. Crie o cartão com `kanban_create`:
   - `title`: verbo + objeto, até 60 caracteres, em português.
   - `body`: Objetivo, Critério de pronto, Riscos, Contexto (links, arquivos, preferências do operador que importam). No máximo uns 1.500 caracteres: o worker roda no mesmo modelo local, com contexto curto. Detalhe longo vai num arquivo do workspace, citado pelo caminho.
   - `completion_contract`: o critério de pronto, em uma frase verificável.
   - `skills`: as skills que o worker deve carregar. Pesquisa → `grounded-citations`; dados públicos do Brasil → `mcp-brasil`; sempre `scheduled-autonomy`, porque o worker roda sem ninguém olhando.
5. Responda ao operador em uma linha: o que virou missão e quando ele deve esperar notícia.
6. Quando o cartão terminar ou travar, a notificação volta no mesmo chat. Resuma em até 5 linhas: o resultado, onde ele está e o que precisa do operador.

## Pitfalls

- Se `kanban_create` não estiver disponível (kanban desligado no toolset da plataforma), diga isso em uma linha e ofereça fazer na conversa. Não tente criar o cartão por outro caminho.
- Workers rodam sem supervisão: ações que exigem aprovação travam o cartão. Isso é esperado; reporte, não contorne.
- Não abra vários cartões para o mesmo pedido. Use um cartão com etapas no corpo.

## Verification

O cartão existe, tem critério de pronto verificável, e o operador recebeu a linha de confirmação.
