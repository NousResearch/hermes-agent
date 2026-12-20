# ADRs — Consultora de Cardápio e Precificação da Dona Maria

Registros das decisões de arquitetura que a [spec](../spec.md) deixou em aberto (seção 6, pontos A, C e D) e que o [desafio](../desafio-senior-ai-engineer.md) pede justificadas.

Todos estão com status **Proposto**: são recomendações para revisão. Um ADR passa a **Aceito** quando o dono do repositório confirmar a decisão, e a **Substituído** se outro ADR o trocar.

## Como uma decisão muda

- **Proposto:** pode ser corrigido no próprio arquivo, com aprovação do dono do repositório.
- **Aceito:** a decisão não é editada. Um ADR novo, com o próximo número, explica a troca; o antigo passa a `Substituído por NNNN` e fica como histórico.
- Itens de "Em aberto" são resolvidos no próprio ADR, com data e evidência.
- Toda mudança atualiza a tabela abaixo.

As mesmas regras estão no [AGENTS.md](../../AGENTS.md) da raiz, que o agente de código carrega ([ADR 0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md)).

| # | Decisão | Status | Fecha na spec |
|---|---|---|---|
| [0001](0001-modelo-e-provedor.md) | GPT-6.2 Sol pela API da OpenAI, com OpenRouter como fallback; metas e alavancas de custo e latência. Provedor decidido pelo dono; modelo dentro dele pendente | Proposto | D (modelo), C |
| [0002](0002-tools-como-servidor-mcp.md) | Contas e estado em um servidor MCP Python, projeto próprio em `consultora/` | Proposto | D (tools) |
| [0003](0003-armazenamento-do-estado.md) | Estado em um arquivo JSON validado, com a invariante checada em toda gravação | Proposto | D (estado) |
| [0004](0004-memoria-do-hermes.md) | O estado do domínio é a única memória: o que armazenar, quando recuperar, atualizar e esquecer. Memória nativa do Hermes desligada | Proposto | D (memória) |
| [0005](0005-busca-na-web.md) | `web_search` e `web_extract` nativos, com backend fixado em Tavily e sem revezamento | Proposto | D (busca) |
| [0006](0006-context-files-e-skills.md) | `SOUL.md` para a persona, `.hermes.md` para as regras, uma skill por etapa; postura de código desligada | Proposto | D (context files, skills) |
| [0007](0007-empacotamento-e-superficie-de-tools.md) | `HERMES_HOME` dentro do repositório com modelo de configuração, lançador próprio e só quatro toolsets ligados | Proposto | A, D |
| [0008](0008-roteiros-de-conversa.md) | Roteiros de conversa pela CLI, um perfil do Hermes por execução, checados pelo estado e pelas chamadas de tool | Proposto | RNF-09b |
| [0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md) | `AGENTS.md` da raiz para desenvolvimento; regras da consultora em `.hermes.md`, também na raiz | Proposto | D (context files) |
| [0010](0010-entrega-como-fork-do-hermes.md) | A entrega é um fork do Hermes Agent, sem mudança no código dele; o README da raiz é o da consultora | Proposto | D |
| [0011](0011-barreiras-contra-acao-indevida.md) | Barreiras contra ação indevida em camadas: garantia no código, texto de prompt como reforço, risco residual declarado | Proposto | RNF-00, RNF-05a |
| [0012](0012-estrategia-de-avaliacao.md) | Avaliação em quatro níveis: testes das tools, roteiros, quebra proposital da trava, conversa interativa | Proposto | RNF-09, RNF-09b |

## Onde está a resposta para cada pergunta

| Pergunta | ADR |
|---|---|
| Como a memória do agente foi implementada? O que armazenar, quando recuperar, atualizar e esquecer? | [0004](0004-memoria-do-hermes.md), com o formato no [0003](0003-armazenamento-do-estado.md) |
| Como o agente foi avaliado? | [0012](0012-estrategia-de-avaliacao.md), com o detalhe dos roteiros no [0008](0008-roteiros-de-conversa.md) |
| Como se impede o agente de executar uma ação indevida? | [0011](0011-barreiras-contra-acao-indevida.md) |
| E o custo e a latência? | [0001](0001-modelo-e-provedor.md), seção "Custo e latência" |

## Como ler

Cada ADR tem as mesmas seções:

- **Contexto**, **Decisão**, **Alternativas consideradas**, **Consequências**;
- **Evidências**, em duas listas: o que foi lido no código do Hermes, com arquivo e linha, e o que foi rodado, com o comando ou o arquivo de log;
- **Em aberto**: decisão pendente do dono do repositório, ou hipótese que só se fecha rodando;
- **Como verificar**.

A seção "Decisão" descreve o que vale hoje. O que ainda não foi implementado ou rodado está dito em "Evidências" e em "Em aberto", não misturado à decisão. Os critérios da spec são citados pelo identificador (CA-09, RNF-05a), sem repetir o texto.

## De onde vêm os fatos sobre o Hermes

1. **O código do Hermes neste repositório**, commit `3276cd5b` da branch main do projeto original, de 16/12/2026 ([ADR 0010](0010-entrega-como-fork-do-hermes.md)). As referências são a arquivos da raiz. A pasta `hermes_home/installs/` guarda uma cópia do código e não é fonte.
2. **A documentação do Hermes que está no fork**, em `apps/docs/content/en/`, na versão do mesmo commit.
3. **A execução da fatia 0**, no Windows 11, em 16/12/2026: setup, `hermes tools --summary`, `hermes mcp test` e o roteiro `fumaca`. Os logs estão em `hermes_home/logs/` e os eventos do roteiro em `consultora/var/roteiros/`, os dois fora do git.

Onde a documentação e o código divergem, vale o código, porque é ele que roda aqui.

Ler o código responde "o que o Hermes faz", não "funciona nesta máquina". A fatia 0 rodou sem busca na web, sem conversa interativa e só no Windows. O que depende disso continua em "Em aberto" e precisa ser checado antes de o ADR virar Aceito.
