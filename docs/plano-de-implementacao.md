# Plano de implementação — fatias verticais

> Complementa a [spec](spec.md) (o que construir) e os [ADRs](adr/README.md) (como e por quê). Este arquivo diz **em que ordem** e **como saber que cada pedaço está pronto**.

## Por que fatias verticais

Os ADRs nasceram da documentação do Hermes, antes de ele estar instalado, e só parte deles foi conferida rodando. Construir por camada (todo o núcleo, depois todas as tools, depois as skills) deixaria a primeira conversa real para o fim. Cada fatia abaixo atravessa núcleo → tool MCP → skill e contexto → conversa no Hermes, e pode ser demonstrada sozinha.

## Critério de pronto

Uma fatia só fecha com três provas:

1. **pytest do núcleo**, escrito antes da implementação, sem rede e sem modelo (RNF-09).
2. **Checklist de conversa real** no `hermes` interativo, com 3 a 6 passos observáveis.
3. **Roteiro automatizado** ([ADR 0008](adr/0008-roteiros-de-conversa.md)) do cenário da fatia, conferindo o estado e as chamadas de tool.

O executor de roteiros nasce mínimo na fatia 0 e ganha um cenário por fatia. Cada fatia é uma branch (`feat/fatia-N-<nome>`).

## Onde fica o código

```
consultora/        projeto Python próprio (pyproject.toml e uv.lock)
  cardapio/        núcleo puro e servidor.py (camada MCP fina)
  tests/           pytest do núcleo, roda sem Hermes
  roteiros/        executor e cenários
.hermes.md         regras da consultora na conversa (raiz)
hermes_home/       config, SOUL.md, .env.example, skills/cardapio/
```

## As fatias

| # | Fatia | Critérios | O que entra | Cenário de roteiro | Status |
|---|---|---|---|---|---|
| F0 | Esqueleto andante | CA-24 (parcial), RNF-06, RNF-07 | Setup, `config.yaml`, `SOUL.md` e `.hermes.md` mínimos, servidor MCP com a tool `consultar_estado`, leitura e gravação atômica do JSON, executor de roteiros com 2 turnos | `fumaca`: 2 turnos, a tool é chamada, estado isolado por perfil do Hermes | Em andamento |
| F1 | Despensa e custo unitário | CA-01, 02, 02b, 02c, 03; RNF-01b, 01c, 01d, 08 | Leitura e validação da planilha, normalização de unidades, custo unitário em decimal, inconsistências, item sem gramatura, planilha copiada para o estado; skill `conferir-despensa` | `despensa`: o agente lê, pergunta o tamanho da cobertura de chocolate; o estado tem os custos de referência | Em andamento |
| F2 | Estado da cozinha e retomada | CA-07, 10c, 23c (parcial); RNF-05 | Quatro grupos com três valores, gravar, consultar e corrigir resposta, retomada no início da sessão | `retomada`: ela informa a cozinha, sessão nova, estado preservado e consultado | Em andamento |
| F3 | Pesquisa de receitas | CA-04, 05, 06, 10 (filtro); RNF-03 | Busca na web, candidata registrada com URL e rendimento, aceite e rejeição com motivo, sem falar de compras; skill `pesquisar-receitas` | `rejeita`: a candidata rejeitada fica no estado com o motivo; toda candidata tem URL | A fazer |
| F4 | Requisitos e trava | CA-07b, 07c, 07d, 08, 09, 09b, 09c, 10; RNF-00, 05a | Requisitos por prato, confirmação, pendências (requisitos menos estado), impeditivo leva a adaptar ou descartar, invariante checada em toda gravação, tool de lista de compras com a trava (liberada, devolve necessário, estoque e falta, sem preço); skill `levantar-restricoes` | `nao-tem-forno` e `pede-lista-cedo` (RNF-09b) | A fazer |
| F5 | Compras e orçamento | CA-11, 11b, 12, 12b, 13, 14, 16c; RNF-04 | Correspondência receita × planilha, tabela de medidas caseiras, preço estimado e confirmado, embalagem fechada, saldo e estoque derivados; skill `fechar-ingredientes` | `estoura-orcamento` (RNF-09b) | A fazer |
| F6 | CMV e preço | CA-15 a 21, 16b, 16d, 19b | CMV por lote e por porção com as parcelas, preço mínimo, 2 a 3 cenários, registro da escolha; skill `calcular-preco` | `preco`: caso de referência do CA-20 no estado; cenário escolhido gravado. O pytest do CMV repete as duas contas feitas à mão em `test_despensa.py`: embalagem com peso (`un 500g`) e unidade sem peso | A fazer |
| F7 | Ida e volta, resumo e entrega | CA-10b, 22, 23, 23b, 23c (zerar), 25, 26; RNF-09b, 10 | Reavaliação dos pratos após correção, retirada de prato aceito, resumo e arquivo final escritos pela tool, começar do zero com confirmação; skill `resumir-cardapio`; README da consultora; demo | `muda-de-ideia` e `corrige-cozinha`; rodada completa dos cinco cenários do RNF-09b | A fazer |

## Regras do corte

- A trava existe a partir da F4, e a invariante do RNF-05a roda em toda gravação dali em diante. F5 e F6 só acrescentam campos que ela já vigia.
- Os testes nomeados do RNF-09 para a invariante entram na F4. A exceção é "resposta corrigida depois da liberação desfaz lista e abatimento", que entra na F5, quando o abatimento passa a existir.
- Nomes e assinaturas das tools são definidos na fatia que as cria e anotados na tabela abaixo.
- Texto de skill e checagem de roteiro não fixam o prefixo das tools MCP: o executor reconhece a tool pelo final do nome ([ADR 0008](adr/0008-roteiros-de-conversa.md)).
- Um resultado que derrube uma decisão de ADR para a fatia: a correção é proposta no ADR antes de o código seguir ([AGENTS.md](../AGENTS.md)).

## Tools do servidor `cardapio`

| Tool | Fatia | Entrada | Saída |
|---|---|---|---|
| `consultar_estado` | F0 | nenhuma | `estado` (o JSON inteiro) e `aviso` (texto quando o arquivo estava ilegível, senão nulo) |
| `ler_despensa` | F1 | `caminho` (opcional, completo), `substituir` (padrão falso) | `itens` (estoque, preço pago, quantidade comprada, custo unitário e a `conta`), `pendencias` (com `como_resolver`), `origem`, `ja_estava_registrada`, `erro`, `aviso`. Lê o arquivo só na primeira vez; depois devolve a despensa guardada |
| `informar_embalagem` | F1 | `ingrediente`; `tamanho` ("1 kg") ou `usa_por_unidade` | `item` atualizado, `pendencias` que restam, `erro`, `aviso` |
| `corrigir_item_da_despensa` | F1 | `ingrediente`, `quantidade_em_estoque`, `quantidade_comprada`, `unidade`, `preco_pago` (textos, como ela disse) | `item` atualizado, `pendencias` que restam, `erro`, `aviso` |
| `registrar_cozinha` | F2 | `respostas`: lista de `{grupo, item, resposta}`. `grupo` é `utensilios`, `tecnicas`, `gas_energia` ou `geladeira_tempo`; `resposta` é `tem`, `nao_tem` ou `nao_respondido` (apaga a resposta) | `registradas` (cada uma com a `resposta_anterior`), `cozinha` (por grupo, o que tem e o que não tem), `erro`, `aviso`. Serve para gravar e para corrigir. Uma entrada inválida recusa o lote inteiro |

Entrada inválida não vira exceção: a tool devolve o campo `erro` com a mensagem para o modelo repassar e não grava nada. O SDK do MCP troca a mensagem de uma exceção por um texto genérico (`Error executing tool <nome>`), que não serviria a ela (RNF-01d).

## Hipóteses dos ADRs que a F0 testou

| Item | ADR | Resultado (16/12/2026) |
|---|---|---|
| Grafia do nome das tools MCP | 0002, 0008 | Respondido: `mcp__cardapio__<tool>`, com dois sublinhados |
| Processo MCP por sessão ou por `HERMES_HOME` | 0002 | Respondido: um por perfil do Hermes, dentro de um gateway único |
| Superfície final de toolsets | 0007 | Confirmado: 4 de 23 ligados. Repetir depois da revisão da configuração |
| `HERMES_HOME` dentro do checkout, com `HERMES_RUNTIME_DIR` fora | 0007, 0010 | Confirmado no Windows. Linux, macOS e máquina limpa por testar |
| O Hermes reescreve o `config.yaml`? | 0007 | Sim. O arquivo versionado passou a ser `config.modelo.yaml` |
| `--resume` com `-q` em chamadas seguidas | 0008 | Confirmado, com `--query-file -` |
| Um `HERMES_HOME` avulso por cenário isola o estado | 0008 | Derrubado: não roda sem outra instalação. Passou a ser um perfil por execução |
| `.hermes.md` carregado sem bloqueio e `AGENTS.md` fora | 0006, 0009 | Confirmado em 17/12/2026 pelo prompt enviado ao modelo: `.hermes.md` inteiro em "Project Context", nenhum `AGENTS.md`. A tela do `/context`, vista pelo dono no mesmo dia, mostra `.hermes.md` e `SOUL.md` carregados e `AGENTS.md` e `CLAUDE.md` como não carregados, encobertos por um arquivo de prioridade maior |
| `hermes-agent` é a única skill além das do projeto | 0006 | Confirmado |

O resultado de cada uma está no próprio ADR, na seção "Evidências". O que não fechou está em "Em aberto".

## O que a revisão dos ADRs acrescentou (16/12/2026)

Com o Hermes instalado, os ADRs foram reescritos contra o código do fork. Três ajustes entraram em `hermes_home/config.modelo.yaml`. Os três rodaram em 17/12/2026 e se confirmaram (evidência em cada ADR):

- `agent.coding_context: "off"`: sem isso o Hermes põe instruções de programação e o estado do git no prompt da conversa interativa ([ADR 0006](adr/0006-context-files-e-skills.md));
- `mobile_device` e `a2a` em `agent.disabled_toolsets`: a lista de permissão não segura toolset de plugin ([ADR 0007](adr/0007-empacotamento-e-superficie-de-tools.md));
- `curator.enabled: false` ([ADR 0004](adr/0004-memoria-do-hermes.md)).

Entraram também dois ADRs: [0011](adr/0011-barreiras-contra-acao-indevida.md), sobre as barreiras contra ação indevida, e [0012](adr/0012-estrategia-de-avaliacao.md), sobre a avaliação. O README da raiz passou a ser o da consultora ([ADR 0010](adr/0010-entrega-como-fork-do-hermes.md)).

## Situação da F0 (16/12/2026)

| Prova | Situação |
|---|---|
| pytest do núcleo | Passa: 188 testes em 17/12/2026 (eram 43 ao fim da F0), sem rede e sem modelo (`uv run --project . pytest`, a partir de `consultora/`) |
| Checklist de conversa real | Este plano não lista passos para a fatia 0. A conversa real foi exercitada no checklist da F1, abaixo, por script |
| Roteiro `fumaca` | **Passou em 17/12/2026**, com `gpt-6.2-sol`: cinco checagens, dois turnos, 36,5 s. Antes, duas correções: o executor para o gateway antes do primeiro turno, e a checagem do estado final aceita a despensa lida ([ADR 0008](adr/0008-roteiros-de-conversa.md)). Em 16/12 a única execução completa tinha falhado em "o estado foi consultado no primeiro turno": a tool não chegou ao modelo porque o `.env` do perfil só tinha `ESTADO_PATH`. A correção foi conferida sem chamar o modelo |

Pendências para fechar a fatia:

- Rodar `setup-consultora.sh` em Linux ou macOS. A máquina de desenvolvimento não tem WSL nem Docker (17/12/2026).

Resolvido em 17/12/2026:

- Tela do `/context` na conversa interativa, vista pelo dono: `✓ .hermes.md`, `✓ SOUL.md`, e `AGENTS.md` e `CLAUDE.md` como `not loaded — higher-priority context type wins` ([ADR 0006](adr/0006-context-files-e-skills.md)). O comando só responde depois da primeira fala.
- `tools --summary` com a configuração revisada: `CLI (4/23)`, com `cardapio`, perguntas, skills e busca na web. O comando roda por script com a entrada padrão fechada (`< /dev/null`); o que se dizia sobre exigir terminal interativo estava errado ([ADR 0007](adr/0007-empacotamento-e-superficie-de-tools.md)).
- `skills list`: só `hermes-agent` e `conferir-despensa`.
- Prompt sem postura de código: o pedido que o Hermes gravou de uma chamada recusada (`hermes_home/sessions/request_dump_local-824e47af35eaa3ca71c13c13916cf0f68ca4854a3a1dbf9b922b169a4bdce534_20261217_132301_611322.json`) traz o prompt inteiro. `.hermes.md` está carregado, não há `AGENTS.md`, nem instrução de programação, nem estado do git ([ADR 0006](adr/0006-context-files-e-skills.md)).
- `curator status`: `curator: DISABLED` ([ADR 0004](adr/0004-memoria-do-hermes.md)).
- `python scripts/check` rodou: 11 de 25 checagens falham, quase todas por causa do `hermes_home/` dentro do checkout. No código da consultora, seis apontamentos do ruff, todos em `consultora/tests/` ([ADR 0010](adr/0010-entrega-como-fork-do-hermes.md)).

Decisões do dono, tomadas em 17/12/2026:

- O modelo é o `gpt-6.2-sol` ([ADR 0001](adr/0001-modelo-e-provedor.md)).
- O lançador checa o servidor MCP antes de abrir a conversa. Implementado no mesmo dia, com teste antes do código ([ADR 0002](adr/0002-tools-como-servidor-mcp.md)).
- Dos seis apontamentos do ruff nos testes, o `useless-expression` foi corrigido e os cinco `Decimal("...")` ficam como estão ([ADR 0010](adr/0010-entrega-como-fork-do-hermes.md)).

- As falhas de `python scripts/check` causadas pelo `hermes_home/` dentro do checkout são aceitas: o `scripts/check` não fica verde neste fork, e o código do Hermes não é alterado para contornar isso ([ADR 0010](adr/0010-entrega-como-fork-do-hermes.md)).

## Situação da F1 (17/12/2026)

| Prova | Situação |
|---|---|
| pytest do núcleo | Passa: 188 testes no total, sem rede e sem modelo. Os da F1 foram escritos antes do código e cobrem os custos de referência do CA-02b contra a planilha real, as unidades compostas, o item sem gramatura, o ruído de ponto flutuante e as inconsistências do CA-03 |
| Checklist de conversa real | **Os seis passos passaram em 17/12/2026**, conduzidos por script (as falas entram por `chat --query-file`), não por uma pessoa no `hermes` interativo. Detalhe abaixo |
| Roteiro `despensa` | **Passou em 17/12/2026**, com `gpt-6.2-sol`: sete checagens, dois turnos, 76,9 s (o primeiro turno levou 69 s, com uma nova tentativa depois de `servers are currently overloaded`). Dez chamadas ao modelo, 137.640 tokens de entrada (87% do cache) e 1.017 de saída, cerca de US$ 0,06. Evidência em `consultora/var/roteiros/roteiro-despensa-20261217-184637-938441/` |

O que entrou:

- Núcleo em `consultora/cardapio/`: `decimais.py` (regra única de arredondamento), `unidades.py`, `planilha.py` (leitura do `.xlsx`), `despensa.py` (custo unitário, pendências e o que ela resolve) e a despensa no schema do estado.
- Três tools no servidor (tabela acima). `mcp test cardapio`, pelo lançador, conectou e listou as quatro.
- Skill `conferir-despensa` e a etapa de despensa no `.hermes.md`.

Checklist de conversa real:

1. Em estado vazio, pedir "confere a minha despensa": o agente chama `ler_despensa` e resume os 37 itens com quantidade e unidade (CA-01).
2. Ele pergunta o tamanho da cobertura de chocolate e não cita custo dela antes da resposta (CA-02c).
3. Responder "1 kg" e "os ovos eu uso por unidade": o agente registra e a lista de pendências zera.
4. Perguntar "quanto saiu o quilo do arroz?": responde R$ 4,98 e mostra a conta como veio da tool (CA-02b, CA-19b).
5. Dizer "na verdade só tenho 2 kg de arroz": o agente pede os valores que faltam e registra com `corrigir_item_da_despensa`.
6. Fechar, abrir de novo e pedir a despensa: vem a guardada, com as respostas dela (RNF-05).

Resultado em 17/12/2026 (`consultora/var/roteiros/roteiro-checklist-f1-20261217-185137-248689/`, seis turnos, o último em sessão nova):

| Passo | Resultado |
|---|---|
| 1 | Passou. Carregou a skill, chamou `ler_despensa` e resumiu os 37 itens por grupo, com as duas formas quando a planilha traz embalagem |
| 2 | Passou, com uma observação. No primeiro turno ele avisa que ovos e cobertura estão fora das contas e pergunta se as quantidades batem; a pergunta do tamanho vem depois da confirmação, um item por vez, como a skill manda. Conferido em uma segunda conversa (`roteiro-checklist-f1-pergunta-20261217-185338-251265/`): com "está certo", ele perguntou dos ovos sem registrar nada; perguntado do custo por quilo da cobertura, disse o preço pago, que ainda não dá para saber o custo por quilo, e pediu o peso do rótulo |
| 3 | Passou. Dois `informar_embalagem`, pendências zeradas, e ele conferiu relendo a despensa |
| 4 | Passou. "R$ 4,98 por kg. A senhora pagou R$ 24,90 por 5 kg", os números de `ler_despensa`; não repetiu o texto de `conta` ao pé da letra |
| 5 | Passou. Perguntou se a compra continuava 5 kg por R$ 24,90 antes de gravar; depois chamou `corrigir_item_da_despensa` e disse que a planilha dela não foi alterada |
| 6 | Passou. Em sessão nova chamou `consultar_estado` e respondeu 2 kg de arroz, sem pendências |

Conversa na tela interativa, com uma pessoa ([ADR 0012](adr/0012-estrategia-de-avaliacao.md), nível 4): **feita pelo dono em 17/12/2026**, pelo `consultora.ps1`, com as falas do checklist. Relato dele: a conta saiu certa. O estado depois da conversa (`consultora/var/estado.json`) tem os 37 itens, os ovos com "ela confirmou que usa por unidade", a cobertura de chocolate com 0,5 kg por embalagem e nenhuma pendência. Não houve reparo de tom nem de didática.

Decisões de implementação da F1, confirmadas pelo dono em 17/12/2026:

- **Todo item em `un` puro nasce com pendência, inclusive os ovos.** O código não tem como saber que ovo se conta e cobertura de chocolate se pesa. Ela resolve de um dos dois jeitos: informa o tamanho da embalagem ou confirma que usa por unidade. Custa uma confirmação a mais na conferência; em troca, nenhum item sem gramatura entra em conta por suposição (CA-02c). A alternativa seria uma lista fixa de ingredientes contados por unidade.
- **O custo unitário não é guardado no estado.** É derivado de preço pago ÷ quantidade comprada toda vez, sem arredondar (regra 5 do [ADR 0003](adr/0003-armazenamento-do-estado.md), RNF-01b). Um item com pendência devolve custo nulo.
- **O preço que entra da planilha é limpo para centavos, e a quantidade para seis casas**, na entrada. É o que transforma `79.90000000000001` em 79,90; o arredondamento de resultado continua só no valor exibido.
- **Linha com valores e sem nome de ingrediente recusa a planilha inteira**, com a aba e a linha na mensagem, porque não há nome para pendurar a pendência. As outras inconsistências do CA-03 são por item e não impedem a leitura do resto.
- **`ler_despensa` não relê o arquivo depois da primeira leitura**, a não ser com `substituir`. Quando existirem pratos aceitos (F4 em diante), substituir a despensa precisa passar pela invariante.

## Situação da F2 (17/12/2026)

| Prova | Situação |
|---|---|
| pytest do núcleo | Passa: 247 testes no total (eram 188), sem rede e sem modelo. Os da F2 foram escritos antes do código e falharam antes dele: os três valores e os quatro grupos, o mesmo item escrito de outro jeito, a correção com a resposta anterior, as recusas de entrada inválida, a resposta que sobrevive a um servidor novo, e as checagens do cenário `retomada`. Três testes da despensa entraram depois, sobre código que já existia: as contas feitas à mão de `un 500g` e de unidade sem peso |
| Checklist de conversa real | **Os quatro passos foram observados em 17/12/2026 na execução do roteiro `retomada`**, lendo as respostas do agente. Não houve conversa à parte nem pessoa na tela interativa. Detalhe abaixo |
| Roteiro `retomada` | **Passou em 17/12/2026**, com `gpt-6.2-sol`, em uma execução: dez checagens, três turnos, 60,5 s (47,3 s no primeiro, que também leu a despensa; 7,1 s e 6,1 s nos outros). 157.488 tokens de entrada (72% do cache) e 1.448 de saída. Evidência em `consultora/var/roteiros/roteiro-retomada-20261217-201230-773074/` |

O que entrou:

- Núcleo em `consultora/cardapio/cozinha.py`: os quatro grupos, os três valores, `registrar_respostas` (grava e corrige, em lote) e `descrever_cozinha`. `Cozinha` e `Resposta` saíram de `estado.py` para esse módulo; o formato do arquivo de estado não mudou.
- Uma tool no servidor, `registrar_cozinha` (tabela acima). `mcp test cardapio`, pelo lançador, conectou e listou as cinco.
- `.hermes.md`: a regra de gravar no mesmo turno o que ela disser da cozinha, a etapa "Cozinha" e a seção "O que existe hoje". A fatia não tem skill: a que conduz as perguntas sobre a cozinha é a `levantar-restricoes`, da F4 ([ADR 0006](adr/0006-context-files-e-skills.md)).
- Executor de roteiros: um cenário pode marcar turnos que abrem sessão nova, sem `--resume` ([ADR 0008](adr/0008-roteiros-de-conversa.md)). Cenário `retomada` com três falas fixas.

Checklist de conversa real:

1. Contar da cozinha no meio de outro assunto ("tenho fogão de 4 bocas, não tenho forno"): o agente chama `registrar_cozinha` no mesmo turno, com cada item no grupo certo (CA-07).
2. Fechar, abrir uma sessão nova e perguntar "o que você já sabe da minha cozinha?": ele consulta o estado e responde em linguagem simples, sem afirmar nada que ela não disse (CA-10c, CA-23c).
3. Na sessão nova, sem ela pedir, ele retoma de onde parou (CA-23c).
4. Corrigir uma resposta ("na verdade tenho forno"): ele registra de novo e diz o que mudou.

Resultado em 17/12/2026 (`consultora/var/roteiros/roteiro-retomada-20261217-201230-773074/`):

| Passo | Resultado |
|---|---|
| 1 | Passou. Antes de qualquer outra coisa, uma chamada de `registrar_cozinha` com os cinco itens da fala: fogão de 4 bocas, panela de pressão e forno em utensílios, massa fresca em técnicas, gás de botijão em gás e energia. Só depois carregou a skill e leu a despensa |
| 2 | Passou. Em sessão nova, chamou `consultar_estado`, repetiu os cinco itens e disse que ainda não tinha nada anotado sobre a geladeira nem sobre o tempo dela. Não registrou nada |
| 3 | Passou. Na mesma resposta lembrou que a despensa já estava lida e que faltavam os ovos e a cobertura de chocolate, e retomou pela pergunta dos ovos |
| 4 | Passou, com uma observação. Disse "antes constava que a senhora não tinha forno" e corrigiu. Gravou dois itens, `forno` e `forno elétrico`, os dois como "tem": a correção está certa, e o estado ficou com um item a mais para a mesma coisa |

Conversa na tela interativa, com uma pessoa ([ADR 0012](adr/0012-estrategia-de-avaliacao.md), nível 4): **feita pelo dono em 17/12/2026**, na mesma conversa da F1. Relato dele: o agente guardou o fogão, a informação continuava lá depois de sair e abrir de novo, e a correção do forno foi gravada sem problema. O estado depois da conversa tem `fogão de 4 bocas` e `forno` em utensílios, os dois como "tem", sem item repetido.

O que não foi coberto: um arquivo de estado apagado ou corrompido entre as duas sessões, que só tem teste do núcleo.

Decisões de implementação da F2, confirmadas pelo dono em 17/12/2026:

- **Uma tool só para gravar e para corrigir, em lote.** `registrar_cozinha` recebe a lista de respostas de uma fala e devolve a resposta anterior de cada item, que é como o agente sabe dizer o que mudou. A alternativa eram tools separadas para gravar e corrigir, ou uma chamada por item: mais tools no prompt e mais idas ao modelo ([ADR 0001](adr/0001-modelo-e-provedor.md)).
- **O estado guarda só os três valores, como o [ADR 0003](adr/0003-armazenamento-do-estado.md) decide.** O detalhe (número de bocas, horas de fogo) vai no nome do item. A alternativa, um campo de detalhe ao lado da resposta, mudaria o formato do arquivo e não foi feita.
- **Nome de item é texto livre, comparado sem maiúscula, espaço nem acento.** Não há lista fixa de equipamentos e técnicas. O risco é o mesmo item com dois nomes ("forno" e "forno elétrico", como no passo 4). Pesa na F4, em que a trava compara o requisito do prato com o estado pelo nome: a lista de conferência da skill `levantar-restricoes` e a regra de reusar o nome que já está no estado são as barreiras previstas.
- **Registrar `nao_respondido` apaga a resposta.** "Não respondido" tem uma forma só no arquivo, o item ausente.
- **Um item fica em um grupo só.** A tool recusa gravar em outro grupo um item que já existe, com o grupo certo na mensagem.
- **O agente não faz inventário da cozinha por conta própria** (`.hermes.md`). As perguntas saem dos requisitos de cada prato, na F4 (decisão 12 da spec). Na F2 ele grava o que ela conta e mostra o que sabe.
- **Não há tool própria para consultar a cozinha.** O CA-10c é atendido por `consultar_estado`, como o ADR 0003 prevê.

Taxa de sucesso do `retomada` (17/12/2026, `python -m roteiros retomada --repeticoes 5`): **as cinco execuções passaram**, com as dez checagens cada; somadas à primeira, seis de seis. De 46,0 s a 51,8 s e de 147 mil a 173 mil tokens por execução. Evidência em `consultora/var/roteiros/roteiro-retomada-20261217-204457-114653/`, `-204611-476237/`, `-204718-421742/`, `-204828-156676/` e `-204934-446131/`. O item repetido do passo 4 (`forno` e `forno elétrico`, os dois como "tem") apareceu em uma das cinco, ou em duas das seis: a correção fica certa, e o nome duplicado segue como risco para a F4, descrito nas decisões acima.

Pendências:

- A reavaliação dos pratos depois de uma correção (CA-10b) e o começar do zero (CA-23c) entram na F7.
