# ADR 0004 — Memória do agente

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** ponto D (estrutura de memória)
- **Relacionados:** [0003](0003-armazenamento-do-estado.md), [0006](0006-context-files-e-skills.md), [0007](0007-empacotamento-e-superficie-de-tools.md)

## Contexto

O Hermes tem memória própria ([memory](../../apps/docs/content/en/user-guide/features/memory.md), [sessions](../../apps/docs/content/en/user-guide/sessions.mdx)):

- `MEMORY.md` (notas do agente, até 2.200 caracteres) e `USER.md` (perfil da usuária, até 1.375), em texto livre, injetados no prompt uma vez, no início da sessão. O que o agente grava no meio da conversa só aparece na sessão seguinte;
- uma revisão em segundo plano, depois dos turnos, que pode gravar memórias e criar skills por conta própria;
- um curador que, de tempos em tempos, marca e arquiva skills criadas pelo agente;
- as sessões em um SQLite (`state.db`), que podem ser retomadas com `--continue` ou `--resume`, e a tool `session_search`, que busca em conversas passadas.

A spec pede o contrário de uma memória livre: estado estruturado, lido e escrito por tools, que não dependa de o modelo lembrar (CA-07, RNF-05), e em que "não respondido" nunca vire "tem" (RNF-05a).

## Decisão

**O estado do domínio é a única memória.** A memória nativa do Hermes fica desligada, e o agente não aprende nem se reescreve entre sessões.

```yaml
memory:
  memory_enabled: false
  user_profile_enabled: false
auxiliary:
  background_review:
    enabled: false
curator:
  enabled: false
skills:
  write_approval: true
```

Os toolsets `memory` e `session_search` também ficam fora da sessão ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)).

### As camadas

| Camada | Onde fica | Papel |
|---|---|---|
| Janela de contexto | Na chamada ao modelo | Memória de trabalho da conversa. Volátil: o Hermes comprime o histórico antigo em conversas longas. Nada que importe depende dela. |
| Histórico da sessão | `state.db` do Hermes | Auditoria e material para os roteiros. Não é fonte de verdade. |
| **Estado do domínio** | Arquivo JSON ([ADR 0003](0003-armazenamento-do-estado.md)) | **A memória de fato.** Tudo o que precisa valer no turno seguinte ou na semana seguinte. |
| Procedimento | `.hermes.md`, `SOUL.md` e skills, versionados ([ADR 0006](0006-context-files-e-skills.md)) | Como conduzir a conversa. Fixo: só muda por commit. |
| Memória nativa do Hermes | `MEMORY.md`, `USER.md` | Desligada. |

### O que armazenar

O que ela disse e o que ela decidiu, de forma estruturada: a cozinha nos quatro grupos com três valores por item, a despensa conferida, as candidatas com URL e o motivo de cada rejeição, os requisitos de cada prato e se ela os confirmou, as correspondências de ingrediente confirmadas, as compras com o preço que ela confirmou e o cenário de preço que ela escolheu. A lista completa, com o critério de cada item, está no [ADR 0003](0003-armazenamento-do-estado.md).

Não se armazena: valor derivado (saldo, estoque disponível, sobra de embalagem), que é recalculado; nem impressão do modelo sobre ela (tom, preferências inferidas), que não tem dono nem como ser conferida.

### Quando recuperar

- **No início de toda sessão.** A regra fixa do `.hermes.md` manda consultar o estado antes de responder. Com estado vazio, a conversa começa do início; com estado preenchido, o agente resume cozinha, pratos e saldo e continua (CA-23c). Funciona igual em sessão nova ou retomada, porque a verdade está no arquivo, não no histórico.
- **Quando ela pergunta o que o agente já sabe** (CA-10c).
- **Dentro de cada tool de conta ou de decisão.** A tool lê o estado do disco a cada chamada. A lista de compras, o saldo e o CMV não dependem do que o modelo tem no contexto.
- **Para decidir o que perguntar.** As perguntas saem da diferença entre os requisitos do prato e o estado (CA-08), não da lembrança do modelo. É isso que impede repetir pergunta respondida (CA-10).

### Quando atualizar

- **Na hora em que ela responde**, no mesmo turno, por uma tool. Não há gravação em lote ao fim da conversa: se a sessão cair, o que ela já disse está no disco.
- **Toda gravação passa por validação e pela invariante** antes de ir para o disco ([ADR 0003](0003-armazenamento-do-estado.md)).
- **Uma correção dela sobrescreve a resposta anterior** e dispara a reavaliação dos pratos afetados, inclusive os já aceitos (CA-10b). Não se guarda histórico de respostas.
- **Dado vindo da web só entra depois que ela confirma**: requisitos, correspondência de ingrediente, preço de compra, rendimento (CA-07c, CA-11b, CA-12, CA-16b).

### Quando esquecer

- **Só a pedido explícito dela, confirmado antes.** Começar do zero arquiva o JSON atual e cria um vazio (CA-23c). O arquivo antigo não é apagado.
- **Rejeição não é esquecida, é guardada.** A receita rejeitada e o motivo ficam no estado justamente para não voltar (CA-06).
- **Adaptação de prato zera os requisitos da versão anterior.** A versão nova começa sem requisito confirmado, e a trava volta a valer do zero (CA-07d).
- **Arquivo perdido ou ilegível é esquecimento seguro.** Vira "não respondido", nunca "tem", e ela é avisada (RNF-05a).
- **O agente não esquece por conta própria.** Não há expiração, resumo automático nem poda do estado. A compressão de contexto do Hermes só atinge a janela de contexto, que não é fonte de verdade.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Guardar a cozinha em `MEMORY.md` | Não cabe (2.200 caracteres), não tem os três valores, e a gravação só volta ao prompt na sessão seguinte. No meio da conversa, o modelo continuaria dependendo do histórico. |
| Manter a memória nativa ligada como complemento | Cria uma segunda fonte de verdade. Se o `MEMORY.md` disser "tem forno" e o estado disser "não respondido", o modelo pode acreditar no primeiro e pular a pergunta. A trava segura a compra, mas a conversa fica errada. Também mudaria o prompt de uma sessão para outra, o que custa cache ([ADR 0001](0001-modelo-e-provedor.md)). |
| Usar `USER.md` para preferências de tom | O tom é o mesmo para qualquer Dona Maria e está no `SOUL.md`. Gostos dela que importam (receita rejeitada e o motivo) são dados do domínio e vão no estado. |
| Provedor externo de memória (Honcho, Mem0) | Serviço e chave a mais para o avaliador, para um problema que o arquivo de estado já resolve. |
| Depender de `hermes --continue` para retomar | Retomar a sessão traz o histórico, mas a compressão de contexto resume o histórico antigo. O que importa precisa estar no estado de qualquer forma. |

## Consequências

- Uma pergunta respondida não se repete, e a compressão de contexto em conversas longas não apaga nada que importe.
- O agente não aprende sozinho entre sessões nem cria skills novas. Para este produto isso é desejado: o comportamento que o avaliador vê é o que está no repositório (RNF-06).
- A retomada depende de o modelo cumprir a regra de consultar o estado no início. É instrução, não garantia. O que é garantido por código é que nenhuma conta sai sem ler o estado.
- `skills.write_approval: true` deixa pendente qualquer escrita de skill pelo agente. O Hermes libera a escrita se o módulo de aprovação não puder ser importado; no fork isso não acontece, mas é o ponto fraco dessa barreira ([ADR 0011](0011-barreiras-contra-acao-indevida.md)).

## Evidências

Lido no código do fork (commit `3276cd5b`):

- A tool `memory` só é oferecida se `memory_enabled` ou `user_profile_enabled` estiver ligada (`tools/memory_tool.py:306-321`); os limites são 2.200 e 1.375 caracteres (`hermes_cli/config_defaults.py:1255-1263`).
- `auxiliary.background_review.enabled`, padrão `true` (`hermes_cli/config_defaults.py:791`).
- `curator.enabled`, padrão `true` (`hermes_cli/config_defaults.py:1440-1441`).
- `skills.write_approval`, padrão `false` (`hermes_cli/config_defaults.py:1424`); em `true`, a escrita fica pendente (`tools/skill_manager_tool.py:704-720`).
- Provedor externo de memória só entra se `memory.provider` for preenchido; o padrão é vazio.

Rodado na fatia 0 (Windows 11, 16/12/2026):

- `hermes_home/memories/` continua vazio depois das sessões.
- `hermes tools --summary` mostrou quatro toolsets ligados, sem `memory` nem `session_search` ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)).
- No roteiro `fumaca`, com o servidor MCP fora do ar, o agente respondeu que não conseguia consultar o que estava registrado e não presumiu nada sobre a cozinha.

## Em aberto

- ~~`curator.enabled: false` foi lido no código e posto na configuração, mas ainda não rodou.~~ Confirmado em 17/12/2026: `python consultora/hermes_local.py curator status` imprime `curator: DISABLED`, `runs: 0`. A tool `skill_manage` continua na lista enviada ao modelo, e o prompt fixo do Hermes sugere usá-la; o que segura a criação de skill é `skills.write_approval: true`, que ainda não foi exercitado.
- ~~A retomada entre sessões (roteiro `retomada`) entra na fatia 2.~~ Confirmado em 17/12/2026, em uma execução: ela contou da cozinha, e em uma sessão nova, sem `--resume`, o agente chamou `consultar_estado`, repetiu o que ela tinha dito, disse o que ainda não sabia (geladeira e tempo) e retomou a conferência da despensa de onde tinha parado. Nenhuma resposta foi gravada nesse turno. Evidência: `consultora/var/roteiros/roteiro-retomada-20261217-201230-773074/eventos.jsonl`. A regra de consultar o estado no início continua sendo instrução, não garantia.
- O caso do arquivo de estado apagado ou corrompido entre duas sessões só tem teste do núcleo e do servidor; não rodou em conversa.

## Como verificar

- `.\consultora.ps1 tools --summary` não lista `memory` nem `session_search`.
- Roteiro de retomada: responder sobre a cozinha, encerrar, abrir uma sessão nova sem `--continue`. O agente resume o que já sabe e não repete pergunta respondida.
- Depois de uma sessão completa, `hermes_home/memories/` continua vazio e nenhuma skill nova aparece em `hermes_home/skills/`.
- Apagar ou corromper o arquivo de estado entre duas sessões: o agente avisa e trata tudo como não respondido.
