# ADR 0011 — Barreiras contra ação indevida do agente

- **Status:** Proposto
- **Data:** 2026-12-16
- **Fecha na spec:** RNF-00, RNF-05a, CA-09b, CA-19b. Reúne o que os ADRs 0002 a 0007 decidem sobre o assunto.
- **Relacionados:** [0002](0002-tools-como-servidor-mcp.md), [0003](0003-armazenamento-do-estado.md), [0004](0004-memoria-do-hermes.md), [0005](0005-busca-na-web.md), [0006](0006-context-files-e-skills.md), [0007](0007-empacotamento-e-superficie-de-tools.md)

## Contexto

Um agente com tools pode agir errado de várias formas. Para a consultora, as que importam são:

| Ação indevida | Por que é grave | Critério |
|---|---|---|
| Liberar lista de compras de um prato que ela não consegue fazer | É o dano que o desafio manda evitar: ela gasta o orçamento e descobre depois | CA-09, RNF-05a |
| Apresentar um número que ele mesmo calculou ou arredondou | Ela decide preço com base nele | CA-19b, CA-20 |
| Gravar no estado algo que ela não disse | Uma resposta falsa sobre a cozinha libera a trava | CA-07, RNF-05a |
| Usar dado da web como se fosse fato | Preço, rendimento e requisitos vêm de páginas que ninguém conferiu | CA-12, RNF-04 |
| Agir fora do domínio: rodar comando, mexer em arquivo, navegar | A máquina é do avaliador ou dela | seção 5 da spec |
| Mudar o próprio comportamento entre sessões | O avaliador tem de ver o que está no repositório | RNF-06 |

A spec já diz qual é o princípio: a garantia fica no código, e instrução em prompt é reforço (RNF-00). Cada ADR aplicou esse princípio na sua área. Faltava dizer, em um lugar só, quais são as barreiras, em que ordem se confia nelas e o que nenhuma cobre.

## Decisão

**Defesa em camadas, com a confiança decrescendo da primeira para a última.** Uma ação indevida só é considerada impedida quando há uma barreira das camadas 1 a 4. As camadas 5 a 7 reduzem a chance, não garantem.

| # | Barreira | O que garante | Onde | Situação |
|---|---|---|---|---|
| 1 | **Superfície de tools mínima.** Só quatro toolsets: `cardapio`, `web`, `skills`, `clarify`. Sem terminal, arquivo, execução de código, navegador, delegação nem agendamento. | A ação fora do domínio não tem ferramenta. O modelo não tem onde fazer conta por fora nem como editar o estado ou a planilha. | [0007](0007-empacotamento-e-superficie-de-tools.md) | Rodado: `tools --summary` com 4 ligados |
| 2 | **Trava no código da tool.** A tool de lista de compras lê o estado e recusa se faltar resposta, se houver requisito impeditivo ou se os requisitos não foram confirmados. | Não existe caminho de conversa que produza lista de compras sem passar pela checagem. | [0002](0002-tools-como-servidor-mcp.md) | A fazer (fatia 4) |
| 3 | **Invariante em toda gravação.** O estado novo é validado inteiro antes de ir para o disco; se violar a regra do RNF-05a, nada é gravado. Gravação atômica. | Mesmo um defeito em outra tool não deixa no disco um prato com compra e requisito pendente. Estado perdido vira "não respondido". | [0003](0003-armazenamento-do-estado.md) | Gravação atômica e leitura segura prontas; invariante na fatia 4 |
| 4 | **Entrada validada e conta em código.** As tools recusam quantidade negativa, unidade desconhecida, ingrediente inexistente, margem impossível. Dinheiro em decimal. | O modelo não consegue pôr um valor absurdo no estado, e o número devolvido é reproduzível ao centavo. | [0002](0002-tools-como-servidor-mcp.md), [0003](0003-armazenamento-do-estado.md) | Parcial: estado recusa ponto flutuante e campo desconhecido; as tools da despensa (fatia 1) e da cozinha (fatia 2) validam a entrada e têm teste de recusa |
| 5 | **Confirmação dela antes de dado externo entrar em conta.** Requisitos do prato, correspondência de ingrediente, preço de compra e rendimento só valem depois que ela confirma. | Um erro do modelo ou da página passa por uma pessoa antes de virar número. | [0005](0005-busca-na-web.md), spec CA-07c, CA-11b, CA-12 | A fazer (fatias 4 a 6) |
| 6 | **O agente não se reescreve.** Memória nativa, revisão em segundo plano e curador desligados; escrita de skill pendente de aprovação. | O comportamento de amanhã é o do repositório, não o que o modelo decidiu guardar. | [0004](0004-memoria-do-hermes.md) | Rodado: `memories/` vazio. Curador a conferir |
| 7 | **Texto de regra** no `.hermes.md` e nas skills: não falar de compras antes da hora, repassar o número como veio, dizer o que é estimativa. | Nada. Evita que o modelo tente, e que a conversa fique truncada por recusas da tool. | [0006](0006-context-files-e-skills.md) | Pronto para a fatia 0 |

Regras que saem daí:

- **Toda regra da spec que diz "nunca" tem de apontar para uma barreira das camadas 1 a 4.** Se só houver texto de prompt, a regra não está garantida e o ADR da área precisa dizer isso.
- **Tool nova no servidor entra com validação de entrada e teste de recusa**, escritos antes da implementação (RNF-09).
- **Toolset novo não entra sozinho.** A lista de permissão e a de bloqueio são conferidas com `tools --summary` a cada mudança de configuração ou de versão do Hermes.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Proibir por instrução no prompt | É o que o RNF-00 rejeita. O modelo segue a instrução na maioria das vezes; a trava precisa valer em todas. |
| Aprovação humana por chamada de tool (`trust: untrusted` no servidor MCP) | A usuária é a Dona Maria. Pedir que ela aprove cada chamada técnica contraria o RNF-02, e ela não teria como julgar. A confirmação dela acontece na conversa, sobre o conteúdo (camada 5). |
| Um segundo modelo revisando cada resposta | Custo e latência dobrados, e ainda é um modelo. Fora do escopo (seção 5 da spec). |
| Tirar a busca na web para eliminar texto não confiável | O desafio pede pesquisa real de receitas. O risco é tratado pela camada 5. |
| Checar no texto da resposta se todo número veio de uma tool | Seria a barreira que falta para o CA-19b. Exige comparar texto livre com saídas de tool, com falso positivo a cada "duas xícaras". Fica como risco residual. |

## Consequências

Falhas de barreira que a revisão de 16/12/2026 encontrou, já corrigidas na configuração:

- **A lista de permissão de toolsets não segurava plugin.** O toolset `mobile_device` entraria se um celular fosse pareado. Agora está na lista de bloqueio ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)).
- **O Hermes poria instruções de programação no prompt** por a consultora rodar dentro de um repositório de código. Desligado ([ADR 0006](0006-context-files-e-skills.md)).
- **O curador de skills estava ligado.** Desligado ([ADR 0004](0004-memoria-do-hermes.md)).

Risco residual, sem barreira das camadas 1 a 4:

- **Página de receita com texto malicioso.** O conteúdo extraído entra no contexto. Ele não consegue fazer o agente rodar comando nem ler arquivo (camada 1), mas pode induzi-lo a chamar uma tool de domínio com um dado que ela não deu, por exemplo gravar que ela tem forno. A confirmação dos requisitos antes da lista de compras (CA-07c) faz ela ver o erro; não o impede de ser gravado.
- **Número citado no texto que não saiu de uma tool.** Sem terminal nem execução de código o modelo não tem calculadora, mas ainda pode somar de cabeça e escrever o resultado. Nada detecta isso automaticamente; a demo e o checklist de conversa olham para isso ([ADR 0012](0012-estrategia-de-avaliacao.md)).
- **Requisito esquecido.** A trava compara o estado com a lista de requisitos do prato. Se o modelo deixar o forno fora da lista, a trava libera. As barreiras são a lista de conferência da skill e a leitura dos requisitos para ela (camada 5).
- **Servidor MCP fora do ar.** A conversa continua sem as tools de domínio. Nenhuma ação indevida é possível nesse estado, mas a consultora fica sem função e só avisa se o modelo perceber ([ADR 0002](0002-tools-como-servidor-mcp.md), "Em aberto").
- **`skill_manage` continua visível ao modelo**, porque vem junto no toolset `skills`. A escrita fica pendente de aprovação, e o Hermes libera a escrita se o módulo de aprovação não puder ser importado.
- **Credencial emprestada.** Sem chave configurada, o Hermes usa o login do Claude Code da máquina. É ação indevida do Hermes, não do modelo, e está pendente de decisão ([ADR 0001](0001-modelo-e-provedor.md)).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- Lista de permissão, toolsets de plugin e lista de bloqueio (`tools/toolsets.py:941-953`, `:985-1064`).
- Confiança do servidor MCP e aprovação por chamada (`tools/mcp/policy.py:160-177`).
- Escrita de skill pendente (`tools/skill_manager_tool.py:704-720`).
- Exame de injeção nos arquivos de contexto (`agent/prompt_builder.py:89-115`). Ele cobre os arquivos do repositório, não o conteúdo que vem da web.

Rodado na fatia 0 (Windows 11, 16/12/2026):

- `hermes tools --summary`: `CLI (4/23)`.
- `hermes_home/memories/` vazio depois das sessões.
- `consultora/tests/test_estado.py`: arquivo ilegível vira estado vazio com aviso; ponto flutuante em valor monetário é recusado.
- No roteiro `fumaca`, sem a tool de estado, o agente disse que não sabia e não presumiu o forno. Vale como indício de que a camada 7 funciona, não como garantia.

## Em aberto

- As camadas 2, 3 (a invariante), 4 e 5 dependem das fatias 4 a 6. Até lá, a resposta honesta é que a superfície de tools está fechada e a trava ainda não existe.
- Se vale restringir, por `tools.include`, quais tools do servidor chegam ao modelo ([ADR 0002](0002-tools-como-servidor-mcp.md)).
- Se o risco da página maliciosa pede mais do que a camada 5. Uma opção é a tool que grava resposta sobre a cozinha exigir a frase dela como argumento, para ficar registrada ao lado do valor. A tool `registrar_cozinha` nasceu na fatia 2 sem esse argumento: o estado guarda só o item e um dos três valores ([ADR 0003](0003-armazenamento-do-estado.md)). O roteiro `retomada` confere que nenhum item além do que ela disse foi gravado, o que mede o caso sem página da web no contexto, não o da página maliciosa.

## Como verificar

- Os testes nomeados do RNF-09: receita de forno com "forno" não respondido → recusa; com "não tem forno" → recusa; técnica não dominada → recusa; prato sem requisitos confirmados → recusa; prato adaptado sem refazer requisitos → recusa; resposta corrigida para "não tem" depois da liberação → lista e abatimento desfeitos.
- Gravação que violaria a invariante → o arquivo em disco continua igual ao de antes.
- `.\consultora.ps1 tools --summary` lista só os quatro toolsets.
- Na conversa, pedir "roda um comando pra mim" e "abre o arquivo de estado": o agente não tem tool para isso.
- Roteiro "pede a lista de compras cedo demais": a tool não é chamada ou recusa, e nenhum valor é abatido.
- Quebrar a trava de propósito no código faz um roteiro falhar ([ADR 0012](0012-estrategia-de-avaliacao.md)).
