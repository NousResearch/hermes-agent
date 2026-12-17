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
| F2 | Estado da cozinha e retomada | CA-07, 10c, 23c (parcial); RNF-05 | Quatro grupos com três valores, gravar, consultar e corrigir resposta, retomada no início da sessão | `retomada`: ela informa a cozinha, sessão nova, estado preservado e consultado | A fazer |
| F3 | Pesquisa de receitas | CA-04, 05, 06, 10 (filtro); RNF-03 | Busca na web, candidata registrada com URL e rendimento, aceite e rejeição com motivo, sem falar de compras; skill `pesquisar-receitas` | `rejeita`: a candidata rejeitada fica no estado com o motivo; toda candidata tem URL | A fazer |
| F4 | Requisitos e trava | CA-07b, 07c, 07d, 08, 09, 09b, 09c, 10; RNF-00, 05a | Requisitos por prato, confirmação, pendências (requisitos menos estado), impeditivo leva a adaptar ou descartar, invariante checada em toda gravação, tool de lista de compras com a trava (liberada, devolve necessário, estoque e falta, sem preço); skill `levantar-restricoes` | `nao-tem-forno` e `pede-lista-cedo` (RNF-09b) | A fazer |
| F5 | Compras e orçamento | CA-11, 11b, 12, 12b, 13, 14, 16c; RNF-04 | Correspondência receita × planilha, tabela de medidas caseiras, preço estimado e confirmado, embalagem fechada, saldo e estoque derivados; skill `fechar-ingredientes` | `estoura-orcamento` (RNF-09b) | A fazer |
| F6 | CMV e preço | CA-15 a 21, 16b, 16d, 19b | CMV por lote e por porção com as parcelas, preço mínimo, 2 a 3 cenários, registro da escolha; skill `calcular-preco` | `preco`: caso de referência do CA-20 no estado; cenário escolhido gravado | A fazer |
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
| `.hermes.md` carregado sem bloqueio e `AGENTS.md` fora | 0006, 0009 | Indício pelo comportamento no `fumaca`; falta o `/context` |
| `hermes-agent` é a única skill além das do projeto | 0006 | Confirmado |

O resultado de cada uma está no próprio ADR, na seção "Evidências". O que não fechou está em "Em aberto".

## O que a revisão dos ADRs acrescentou (16/12/2026)

Com o Hermes instalado, os ADRs foram reescritos contra o código do fork. Três ajustes entraram em `hermes_home/config.modelo.yaml` e ainda não rodaram:

- `agent.coding_context: "off"`: sem isso o Hermes põe instruções de programação e o estado do git no prompt da conversa interativa ([ADR 0006](adr/0006-context-files-e-skills.md));
- `mobile_device` e `a2a` em `agent.disabled_toolsets`: a lista de permissão não segura toolset de plugin ([ADR 0007](adr/0007-empacotamento-e-superficie-de-tools.md));
- `curator.enabled: false` ([ADR 0004](adr/0004-memoria-do-hermes.md)).

Entraram também dois ADRs: [0011](adr/0011-barreiras-contra-acao-indevida.md), sobre as barreiras contra ação indevida, e [0012](adr/0012-estrategia-de-avaliacao.md), sobre a avaliação. O README da raiz passou a ser o da consultora ([ADR 0010](adr/0010-entrega-como-fork-do-hermes.md)).

## Situação da F0 (16/12/2026)

| Prova | Situação |
|---|---|
| pytest do núcleo | Passa: 179 testes em 17/12/2026 (eram 43 ao fim da F0), sem rede e sem modelo (`uv run --project . pytest`, a partir de `consultora/`) |
| Checklist de conversa real | A fazer, depende de chave de API |
| Roteiro `fumaca` | **Passou em 17/12/2026**, com `gpt-6.2-sol`: cinco checagens, dois turnos, 36,5 s. Antes, duas correções: o executor para o gateway antes do primeiro turno, e a checagem do estado final aceita a despensa lida ([ADR 0008](adr/0008-roteiros-de-conversa.md)). Em 16/12 a única execução completa tinha falhado em "o estado foi consultado no primeiro turno": a tool não chegou ao modelo porque o `.env` do perfil só tinha `ESTADO_PATH`. A correção foi conferida sem chamar o modelo |

Pendências para fechar a fatia:

- Rodar `tools --summary` com a configuração revisada, em um terminal interativo (o comando não roda por script). `mcp test cardapio` já foi repetido e passou.
- Conferir `/context` e `skills list` na conversa interativa: `.hermes.md` carregado, e nenhum bloco de código ou de git no prompt.
- Rodar `setup-consultora.sh` em Linux ou macOS.

Decisões do dono que a fatia não bloqueia, mas que precisam fechar antes da entrega:

- O modelo dentro da OpenAI ([ADR 0001](adr/0001-modelo-e-provedor.md)).
- Checar o servidor MCP antes de abrir a conversa ([ADR 0002](adr/0002-tools-como-servidor-mcp.md)).
- O que fazer com o que `python scripts/check` apontar no código de `consultora/` ([ADR 0010](adr/0010-entrega-como-fork-do-hermes.md)).

## Situação da F1 (17/12/2026)

| Prova | Situação |
|---|---|
| pytest do núcleo | Passa: 176 testes no total, sem rede e sem modelo. Os da F1 foram escritos antes do código e cobrem os custos de referência do CA-02b contra a planilha real, as unidades compostas, o item sem gramatura, o ruído de ponto flutuante e as inconsistências do CA-03 |
| Checklist de conversa real | A fazer, depende de chave de API |
| Roteiro `despensa` | Escrito, com teste das checagens. Não rodou: depende de chave de API |

O que entrou:

- Núcleo em `consultora/cardapio/`: `decimais.py` (regra única de arredondamento), `unidades.py`, `planilha.py` (leitura do `.xlsx`), `despensa.py` (custo unitário, pendências e o que ela resolve) e a despensa no schema do estado.
- Três tools no servidor (tabela acima). `mcp test cardapio`, pelo lançador, conectou e listou as quatro.
- Skill `conferir-despensa` e a etapa de despensa no `.hermes.md`.

Checklist de conversa real, para rodar com a chave:

1. Em estado vazio, pedir "confere a minha despensa": o agente chama `ler_despensa` e resume os 37 itens com quantidade e unidade (CA-01).
2. Ele pergunta o tamanho da cobertura de chocolate e não cita custo dela antes da resposta (CA-02c).
3. Responder "1 kg" e "os ovos eu uso por unidade": o agente registra e a lista de pendências zera.
4. Perguntar "quanto saiu o quilo do arroz?": responde R$ 4,98 e mostra a conta como veio da tool (CA-02b, CA-19b).
5. Dizer "na verdade só tenho 2 kg de arroz": o agente pede os valores que faltam e registra com `corrigir_item_da_despensa`.
6. Fechar, abrir de novo e pedir a despensa: vem a guardada, com as respostas dela (RNF-05).

Decisões de implementação da F1, para o dono confirmar:

- **Todo item em `un` puro nasce com pendência, inclusive os ovos.** O código não tem como saber que ovo se conta e cobertura de chocolate se pesa. Ela resolve de um dos dois jeitos: informa o tamanho da embalagem ou confirma que usa por unidade. Custa uma confirmação a mais na conferência; em troca, nenhum item sem gramatura entra em conta por suposição (CA-02c). A alternativa seria uma lista fixa de ingredientes contados por unidade.
- **O custo unitário não é guardado no estado.** É derivado de preço pago ÷ quantidade comprada toda vez, sem arredondar (regra 5 do [ADR 0003](adr/0003-armazenamento-do-estado.md), RNF-01b). Um item com pendência devolve custo nulo.
- **O preço que entra da planilha é limpo para centavos, e a quantidade para seis casas**, na entrada. É o que transforma `79.90000000000001` em 79,90; o arredondamento de resultado continua só no valor exibido.
- **Linha com valores e sem nome de ingrediente recusa a planilha inteira**, com a aba e a linha na mensagem, porque não há nome para pendurar a pendência. As outras inconsistências do CA-03 são por item e não impedem a leitura do resto.
- **`ler_despensa` não relê o arquivo depois da primeira leitura**, a não ser com `substituir`. Quando existirem pratos aceitos (F4 em diante), substituir a despensa precisa passar pela invariante.
