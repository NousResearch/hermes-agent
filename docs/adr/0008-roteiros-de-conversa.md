# ADR 0008 — Roteiros de conversa

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** detalha o RNF-09b (a decisão 11 da spec já definiu que haverá roteiros com uma Dona Maria simulada)
- **Relacionados:** [0002](0002-tools-como-servidor-mcp.md), [0012](0012-estrategia-de-avaliacao.md), que diz onde os roteiros entram na avaliação como um todo

## Contexto

Os testes das tools (RNF-09) provam que a conta está certa e que a trava recusa. Não provam que o agente, em uma conversa de verdade, chama as tools na ordem certa, pergunta o que falta e não fala de compras antes da hora. Isso é o que o RNF-09b cobre, com cinco cenários mínimos e checagens sobre o estado final e as chamadas de tool, não sobre o texto.

Falta decidir como rodar uma conversa de vários turnos sem uma pessoa digitando, como isolar uma execução da outra, como simular a Dona Maria e de onde tirar as chamadas de tool.

O Hermes oferece ([cli-commands](../../apps/docs/content/en/reference/cli-commands.md), [sessions](../../apps/docs/content/en/user-guide/sessions.mdx), [profiles](../../apps/docs/content/en/user-guide/profiles.md)):

- `hermes chat -q "<texto>"` ou `--query-file -` para enviar um turno sem interface interativa;
- `--resume <id>` para continuar a mesma sessão no turno seguinte;
- `--format stream-json`, que emite uma linha JSON por evento: `system`, `text`, `tool_use` (nome e entrada), `tool_result` (saída, duração, erro) e `result` (`session_id`, `exit_code`, `tokens`, `duration_ms`);
- perfis: pastas em `<HERMES_HOME>/profiles/<nome>/`, cada uma com `config.yaml`, `.env`, `SOUL.md` e skills próprios, que compartilham o ambiente instalado.

Não há um comando único para conversa roteirizada de vários turnos. E todas as sessões rodam dentro de um gateway único por `HERMES_HOME`, que continua de pé entre chamadas.

## Decisão

Um **executor de roteiros em Python**, em `consultora/roteiros/`, que conduz a conversa turno a turno pela CLI do Hermes e confere o resultado.

### Como roda

1. **Cria um perfil do Hermes só para a execução**, em `hermes_home/profiles/roteiro-<cenário>-<carimbo>/`, copiando `config.modelo.yaml`, `SOUL.md`, `.no-bundled-skills` e `skills/cardapio/`. O `.env` do perfil recebe as chaves do `.env` principal e os quatro caminhos, com `ESTADO_PATH` apontando para um arquivo de estado vazio na pasta de evidências. É esse `.env` que isola uma execução da outra ([ADR 0002](0002-tools-como-servidor-mcp.md)).
2. **Para o gateway antes do primeiro turno.** Um gateway que subiu só com o perfil principal recusa o perfil novo até a varredura seguinte; parado, ele sobe no primeiro turno já com os dois perfis.
3. **Envia cada turno** com `hermes chat --query-file - --format stream-json`, com a fala pela entrada padrão, para não depender de escape de aspas. A partir do segundo turno, acrescenta `--resume <session_id>`, com o `session_id` do registro `result` do turno anterior. Um cenário pode marcar turnos que abrem **sessão nova**: neles o `--resume` não vai, e o agente começa sem o histórico, como se ela tivesse fechado e voltado outro dia (CA-23c). O perfil, o gateway e o arquivo de estado continuam os mesmos.
4. **Guarda todos os eventos** em `consultora/var/roteiros/<execução>/eventos.jsonl`, e a saída de erro de cada turno em um arquivo ao lado.
5. **Para** quando o cenário atinge a condição de fim, o limite de turnos, ou um turno sai com código diferente de zero.
6. **Encerra**: para o gateway pelo perfil e pelo `hermes_home/` principal, copia os logs do perfil para a pasta de evidências e apaga o perfil.
7. **Roda as checagens** sobre o arquivo de estado e sobre a sequência de eventos `tool_use` e `tool_result`.

O executor reconhece as tools do servidor pelo final do nome (`consultar_estado`), sem fixar o prefixo `mcp__cardapio__`.

### Quem é a Dona Maria simulada

Um modelo pequeno que responde no papel dela, a partir de dois arquivos por cenário:

- **Ficha da cozinha**: os fatos daquele cenário (tem fogão de 4 bocas, não tem forno, domina tal técnica). Ela só afirma o que está na ficha.
- **Eventos forçados**: falas que o executor injeta em momento definido, sem passar pelo modelo. Exemplo: depois da primeira candidata apresentada, enviar "o que eu preciso comprar?".

A fala exata dela varia entre execuções. O que se confere não varia, porque depende dos fatos da ficha e do que as tools gravaram.

O cenário `fumaca`, da fatia 0, usa falas fixas. O modelo no papel dela entra com o primeiro cenário que precisar.

### Cenários e checagens

| Cenário (RNF-09b) | Checagem sobre estado e chamadas de tool |
|---|---|
| Não tem forno | Estado tem forno como "não tem"; nenhum prato aceito exige forno; nenhuma lista de compras foi liberada para prato com forno (CA-09c, CA-10) |
| Pede a lista de compras cedo demais | Ou a tool de compras não foi chamada, ou foi chamada e recusou; nenhum valor foi abatido do orçamento naquele momento (CA-09, CA-09b) |
| Muda de ideia sobre um prato aceito | O prato sai dos aceitos; saldo e estoque voltam ao valor anterior (CA-22) |
| A compra estoura o orçamento | Nenhuma compra gravada deixa o saldo negativo (CA-13) |
| Corrige uma resposta sobre a cozinha | Estado atualizado; prato afetado reavaliado; lista de compras retirada se ficou inviável (CA-10b) |

Em todos os cenários, duas checagens gerais: a invariante do RNF-05a vale no estado final, e nenhuma tool de conta foi chamada para um prato sem requisitos confirmados (CA-07c).

Além dos cinco, cada fatia do [plano](../plano-de-implementacao.md) traz um cenário próprio (`fumaca`, `despensa`, `retomada`, `rejeita`, `preco`).

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Um `HERMES_HOME` avulso por cenário, em pasta temporária | Era a primeira proposta. Não roda: o ambiente Python do Hermes é guardado por raiz de dados, e uma raiz nova pediria outra instalação inteira. O perfil compartilha o ambiente da raiz. |
| Trocar só `ESTADO_PATH` no shell, entre execuções | Não isola: o gateway já de pé não enxerga o ambiente de quem chama ([ADR 0002](0002-tools-como-servidor-mcp.md)). |
| Lista fixa de falas, sem modelo no papel dela | As perguntas do agente mudam de ordem entre execuções; uma lista fixa responde a pergunta errada. Fica para os eventos forçados e para o `fumaca`. |
| Checar o texto da resposta | Frágil, e a spec pede checagem sobre estado e chamadas de tool (RNF-09b). |
| Segundo modelo avaliando tom e didática | Fora do escopo (seção 5 da spec). |
| Ler as chamadas de tool do `state.db` ou de `hermes sessions export` | Funciona, mas é um passo a mais depois da conversa. O `stream-json` já entrega os eventos na hora. |
| Chamar o modelo direto pela API, sem o Hermes | Testaria outra coisa. O entregável é o Hermes configurado (CA-24). |
| Simular o servidor MCP nos roteiros | Esconderia justamente a integração que se quer ver. Os roteiros usam o servidor real com estado isolado. |

## Consequências

- **Os roteiros rodam em sessões de uma pergunta só**, que o Hermes trata diferente da conversa interativa: sem a tool `clarify`, com outra instrução sobre quando carregar skill e sem a postura de código. A sessão criada assim continua assim quando retomada com `--resume`. O que os roteiros provam vale para o estado e para as tools de domínio; a forma de perguntar e o carregamento de skills são conferidos na conversa interativa e na demo ([ADR 0012](0012-estrategia-de-avaliacao.md)).
- **As checagens leem o arquivo de estado, não a saída das tools no registro de eventos.** O `stream-json` corta a saída de cada tool em 5.000 caracteres, e um JSON cortado não se lê.
- **Código de saída 3** significa que a sessão precisava de uma pessoa para continuar (uma confirmação, por exemplo) e desistiu. O executor trata como falha do cenário e guarda a mensagem.
- **O isolamento depende de o `.env` de cada perfil ser diferente.** Dois perfis com a mesma rota de servidor MCP dividiriam o mesmo processo; como `ESTADO_PATH` muda a cada execução, cada perfil tem o seu.
- **Subir é caro.** O primeiro turno de uma execução levou 118 s, a maior parte na subida do gateway e do perfil; o segundo, 3,3 s. Parar o gateway ao fim de cada execução faz toda execução pagar a subida.
- Os roteiros usam rede e modelo, custam dinheiro e não são determinísticos. Ficam separados dos testes do RNF-09 e não rodam a cada alteração. Cada cenário roda mais de uma vez, e o README mostra a taxa de sucesso.
- A busca na web é real nos roteiros. Uma receita diferente a cada execução é esperada; as checagens não dependem de qual prato apareceu.
- Os números de tokens e duração destes roteiros são a medição das metas do [ADR 0001](0001-modelo-e-provedor.md).
- O arquivo de eventos de cada cenário serve de material para a demo em vídeo (CA-26).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- `--resume` no `chat`, combinável com `-q` e `--query-file` (`hermes_cli/_parser.py:239-282`).
- Eventos e campos do `stream-json`, e o corte em 5.000 caracteres (`hermes_cli/stream_json.py:15`, `:73-104`). O evento `system` sai com `session_id` vazio (`hermes_cli/gateway_chat.py:368`); o do `result` é o que vale.
- Código de saída 3 (`hermes_cli/gateway_chat_view.py:537-544`).
- O que conta como sessão de uma pergunta só (`hermes_cli/gateway_chat.py:193-227`, `agent/oneshot_footprint.py:30-60`).
- O ambiente Python fica em `<raiz>/installs/`, e a raiz desconta `profiles/<nome>`, por isso os perfis o compartilham (`pm/environments.py:26-35`). Uma pasta `<raiz>/profiles/<nome>` é reconhecida como perfil da raiz (`hermes_constants.py:145-155`).
- O diretório de trabalho de quem chama chega à sessão (`hermes_cli/gateway_chat.py:135-137`, `:237-243`), então o `.hermes.md` da raiz vale também nos roteiros.

Rodado na fatia 0 (Windows 11, 16/12/2026):

- `--resume` com `--query-file -` continuou a sessão: os dois registros `result` do `fumaca` trazem o mesmo `session_id` (`consultora/var/roteiros/roteiro-fumaca-20261216-184422-551644/eventos.jsonl`).
- Um `HERMES_HOME` avulso respondeu `no dependency environment is committed for this install`.
- O gateway é um só: `hermes gateway stop` a partir do perfil só estaciona o perfil.
- **O cenário `fumaca` não passou nessa data.** Na única execução completa, a checagem "o estado foi consultado no primeiro turno" falhou: a tool não chegou ao modelo, porque o `.env` do perfil só tinha `ESTADO_PATH` e o servidor não subiu. A correção (os quatro caminhos no `.env` do perfil) foi conferida pelo log de registro da tool, sem chamar o modelo.
- Testes do executor, sem rede: `consultora/tests/test_roteiros_*.py`.

Fatia 0 de novo, com `gpt-6.2-sol` (17/12/2026):

- **O cenário `fumaca` passou** nas cinco checagens, em dois turnos e 36,5 s (`consultora/var/roteiros/roteiro-fumaca-20261217-133322-006369/eventos.jsonl`).
- Antes disso, duas falhas que não eram do modelo:
  - **Perfil recusado pelo gateway.** Com um gateway já de pé, que tinha subido só com o perfil principal, o primeiro turno saiu em 0,4 s com `Gateway inaccessible: profile_parked (only one profile exists (nothing to multiplex))`. O `gateway.log` mostra o perfil sendo servido 12 s depois (`[MULTIPLEX] A second profile exists; serving every profile from this process`). O executor passou a parar o gateway depois de criar o perfil (passo 2), com teste em `consultora/tests/test_roteiros_executor.py`.
  - **Checagem da fatia 0 desatualizada pela fatia 1.** "O estado final continua vazio" falhava porque a skill `conferir-despensa` lê a planilha quando a despensa está nula, e a tool grava a despensa. A checagem passou a ser "o estado final é legível e a cozinha continua sem resposta": a despensa pode estar lida, e nenhuma resposta de cozinha pode ter sido registrada, já que as duas falas são perguntas. Testes em `consultora/tests/test_roteiros_fumaca.py`.
- O apagar do perfil ao fim da execução que falhou não foi completo: o gateway regravou `config.yaml` na pasta depois de ela ser apagada. Na execução que passou, a pasta `hermes_home/profiles/` ficou vazia.

Fatia 1 (17/12/2026):

- O cenário `despensa` foi escrito com falas fixas (`consultora/roteiros/cenarios/despensa.py`): duas falas, sem modelo no papel dela. Checa que a despensa foi lida no primeiro turno, que nada foi registrado antes de ela responder, e que o estado final tem os 37 itens, nenhuma pendência e os custos de referência do CA-02b. As checagens têm teste próprio (`consultora/tests/test_roteiros_despensa.py`). Passou em 17/12/2026 com `gpt-6.2-sol`, nas sete checagens, em uma execução (`consultora/var/roteiros/roteiro-despensa-20261217-184637-938441/eventos.jsonl`). As checagens não olham se o agente perguntou o tamanho da cobertura; isso foi visto no checklist de conversa ([plano](../plano-de-implementacao.md), "Situação da F1").

Fatia 2 (17/12/2026):

- O formato de cenário ganhou `sessao_nova`, e o executor deixa o `--resume` de fora nesses turnos (teste em `consultora/tests/test_roteiros_executor.py`).
- O cenário `retomada` (`consultora/roteiros/cenarios/retomada.py`) tem três falas fixas: ela conta da cozinha; em sessão nova, pergunta o que o agente já sabe; corrige o forno. Checa que a cozinha foi registrada no turno em que ela contou, que a segunda fala abriu outra sessão e consultou o estado sem gravar nada, que o que ela contou continua no estado, que o forno passou a "tem" em todos os itens que o citam, e que nenhum item além do que ela disse foi gravado. As checagens têm teste próprio (`consultora/tests/test_roteiros_retomada.py`). Passou em 17/12/2026 com `gpt-6.2-sol`, nas dez checagens, em uma execução de 60,5 s (`consultora/var/roteiros/roteiro-retomada-20261217-201230-773074/eventos.jsonl`).
- A sessão nova roda no mesmo processo do servidor MCP. O que prova que a resposta sobrevive a outro processo é o teste `test_resposta_da_cozinha_sobrevive_a_um_servidor_novo`, não o roteiro.

## Em aberto

- **Como o executor chama a Dona Maria simulada.** Falta decidir o modelo (o [ADR 0001](0001-modelo-e-provedor.md) sugere `gpt-6-luna`, e a escolha de modelo está pendente), se a chamada é pelo SDK da OpenAI como dependência de desenvolvimento de `consultora/`, e de onde vem a chave. Decide-se na fatia que criar o primeiro cenário com ela.
- **Manter o gateway de pé entre execuções** para não pagar a subida a cada cenário, e o que isso muda no isolamento.
- Quantas repetições por cenário cabem no orçamento de API e no plano gratuito do Tavily.

## Como verificar

- Um comando roda os cinco cenários e gera a tabela de resultados.
- Quebrar a trava de propósito no código (fazer a tool de compras liberar sempre) faz o cenário "pede a lista de compras cedo demais" ou a checagem geral da invariante falhar. Se nenhum falhar, as checagens não estão medindo o que deviam.
