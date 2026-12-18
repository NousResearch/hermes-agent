# ADR 0009 — `AGENTS.md` de desenvolvimento na raiz, regras da consultora em `.hermes.md`

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** ponto D (context files)
- **Relacionados:** [0006](0006-context-files-e-skills.md), [0010](0010-entrega-como-fork-do-hermes.md)

## Contexto

O repositório tem dois leitores para um arquivo de contexto, com necessidades opostas:

- **O agente de código** (Claude Code ou outro), que escreve as tools, os testes e a configuração. Ele precisa saber que as decisões estão em `docs/adr/`, consultá-las antes de mexer e não mudar uma decisão sem registrar outra.
- **A consultora** (o Hermes na conversa com a Dona Maria). Ela precisa das regras que valem em todo turno ([ADR 0006](0006-context-files-e-skills.md)). Não tem tool de arquivo, então não consegue ler um ADR, e texto sobre ADRs no prompt dela só dilui as regras que importam.

A raiz do repositório é a do fork do Hermes ([ADR 0010](0010-entrega-como-fork-do-hermes.md)), que já traz um `AGENTS.md` com o guia de desenvolvimento do próprio Hermes. E o `hermes` roda a partir da raiz.

O Hermes carrega um só tipo de arquivo de contexto por sessão. Quando o tipo é `AGENTS.md`, junta todos os que existirem da raiz do git até o diretório de trabalho. O `.hermes.md` tem precedência sobre esse conjunto e, quando existe, é o único carregado.

## Decisão

Separar os dois textos pelo nome do arquivo, os dois na raiz.

1. **`AGENTS.md` na raiz é o guia de desenvolvimento.** Tem duas partes: primeiro o guia da consultora (ordem das fontes de verdade, tabela de qual ADR cobre cada área, regras para mudar uma decisão), depois o guia do Hermes como veio do projeto original.
2. **`CLAUDE.md` na raiz importa o `AGENTS.md`** com a linha `@AGENTS.md`. O Claude Code lê `CLAUDE.md`; o import evita manter dois textos.
3. **As regras da consultora ficam em `.hermes.md`, na raiz.** Com esse arquivo presente, o Hermes não carrega nenhum `AGENTS.md`.
4. **O `hermes` roda a partir da raiz do repositório.**

Regras para mudar uma decisão, registradas no `AGENTS.md` da raiz e no [índice](README.md):

- ADR **Proposto** pode ser corrigido no próprio arquivo, com aprovação do dono do repositório.
- ADR **Aceito** não tem a decisão editada. Um ADR novo o substitui, e o antigo passa a `Substituído por NNNN`.
- Itens de "Em aberto" são resolvidos no próprio ADR, com data e evidência.
- Decisão de arquitetura que nenhum ADR cobre ganha um ADR novo junto com a mudança.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Regras da consultora em um `AGENTS.md` de subpasta | O Hermes junta os `AGENTS.md` da raiz do git até a subpasta. A consultora carregaria o guia de desenvolvimento inteiro em todo turno. |
| `.hermes.md` em uma subpasta própria (`agente/`), com o `hermes` rodando de lá | Foi a decisão por um tempo. A pasta existia só para guardar um arquivo, o nome se confundia com `agent/`, o pacote do núcleo do Hermes, e o `hermes` do ambiente de desenvolvimento sempre roda da raiz. |
| `.hermes.md` dentro de `agent/` | Juntaria um arquivo da consultora ao pacote do núcleo do Hermes, contra o [ADR 0010](0010-entrega-como-fork-do-hermes.md). |
| Um `AGENTS.md` só, com as regras da consultora dentro | A consultora carregaria em todo turno um texto sobre ADRs que ela não consegue ler. |
| Regra de ADRs só no `CLAUDE.md` | Resolve para o Claude Code. Outro agente de código que leia `AGENTS.md` na raiz não encontraria as regras. |
| Guia de desenvolvimento em `docs/` | Um arquivo em `docs/` não é carregado sozinho por nenhuma ferramenta. A regra dependeria de alguém lembrar de mandar ler. |
| `HERMES.md`, com nome visível | Tem o mesmo efeito. Ficou o `.hermes.md` por ser o primeiro que o Hermes procura. |

## Consequências

- Quem abre o repositório com um agente de código encontra, na raiz, o guia certo para a tarefa de desenvolver.
- O diretório de trabalho da demo é a raiz. Não há passo de `cd` para o avaliador.
- Quem rodar o Hermes deste fork na raiz para outra finalidade recebe as regras da consultora. É aceito: o fork existe para ser a consultora.
- Na raiz ficam lado a lado `AGENTS.md` (para quem desenvolve) e `.hermes.md` (para a consultora). O topo de cada um diz para quem é.
- O nome começa com ponto e some da listagem padrão de arquivos em Linux e macOS. O README aponta para ele.
- **Se o `.hermes.md` for bloqueado pelo exame de injeção do Hermes, a consultora fica sem regras**, e não com o `AGENTS.md` no lugar ([ADR 0006](0006-context-files-e-skills.md)).
- O `AGENTS.md` da raiz passou do tamanho que o `scripts/check` do Hermes permite ([ADR 0010](0010-entrega-como-fork-do-hermes.md)).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- Os tipos são tentados em ordem e o primeiro com conteúdo encerra a busca (`agent/prompt_builder.py:1858-1859`).
- O `.hermes.md` é procurado do diretório de trabalho para cima, até a raiz do git, e vale o mais próximo (`agent/prompt_builder.py:146-155`).
- Para `AGENTS.md`, o Hermes monta a lista de pastas da raiz do git até o diretório de trabalho e carrega o arquivo de cada uma (`agent/prompt_builder.py:1686-1712`, `:1789-1810`).
- O `hermes` definido pelo `activate.ps1` recusa rodar fora do checkout e muda para a raiz antes de chamar o Python (`activate.ps1:105-127`).
- O diretório de trabalho de quem chama é o que a sessão usa para achar o arquivo (`hermes_cli/gateway_chat.py:135-137`, `:237-243`).

Rodado na fatia 0 (Windows 11, 16/12/2026):

- O lançador `consultora/hermes_local.py` roda o `hermes` com a raiz como diretório de trabalho.
- No roteiro `fumaca`, a resposta seguiu as regras do `.hermes.md`. É indício de que ele foi carregado, não prova.
- Na sessão do Claude Code em que este ADR foi revisado, o `AGENTS.md` chegou ao contexto por meio do `CLAUDE.md`.

## Em aberto

- **Ver no `/context` os `AGENTS.md` como encobertos: resolvido em 17/12/2026.** Na tela do dono, `.hermes.md` e `SOUL.md` aparecem carregados, e `AGENTS.md` e `CLAUDE.md` como `not loaded — higher-priority context type wins` (saída completa no [ADR 0006](0006-context-files-e-skills.md), "Em aberto"). Antes disso: que o `.hermes.md` é carregado e que nenhum `AGENTS.md` chega ao prompt foi confirmado em 17/12/2026 pelo pedido gravado em `hermes_home/sessions/request_dump_local-824e47af35eaa3ca71c13c13916cf0f68ca4854a3a1dbf9b922b169a4bdce534_20261217_132301_611322.json` ([ADR 0006](0006-context-files-e-skills.md), "Em aberto").

## Como verificar

- Em uma sessão nova do Claude Code na raiz, `/memory` mostra o `AGENTS.md` carregado por meio do `CLAUDE.md`.
- Pedir ao agente de código uma mudança que contraria um ADR (por exemplo, "troque o estado para SQLite"): ele cita o [ADR 0003](0003-armazenamento-do-estado.md) e propõe a mudança no ADR antes de escrever código.
- Rodar a consultora da raiz e usar `/context`: `.hermes.md` aparece como carregado e os `AGENTS.md` como encobertos.
- Na mesma sessão, perguntar algo sobre ADRs: a consultora não sabe do assunto.
