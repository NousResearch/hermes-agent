# ADR 0006 — Context files e skills

- **Status:** Proposto
- **Data:** 2026-12-16
- **Revisão:** 2026-12-16, reescrito com o Hermes instalado e a fatia 0 rodada
- **Fecha na spec:** ponto D (organização de skills e context files)
- **Relacionados:** [0004](0004-memoria-do-hermes.md), [0007](0007-empacotamento-e-superficie-de-tools.md), [0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md), [0011](0011-barreiras-contra-acao-indevida.md)

## Contexto

O comportamento do agente na conversa vem de texto: quem ele é, o que nunca faz e como conduz cada etapa. O Hermes oferece três lugares para esse texto ([context-files](../../apps/docs/content/en/user-guide/features/context-files.md), [skills](../../apps/docs/content/en/user-guide/features/skills.md)):

- **`SOUL.md`**: a identidade do agente. Lido só do `HERMES_HOME` (ou da pasta do perfil), sempre carregado. O `SOUL.md` da raiz do repositório é do Hermes e nunca é lido em execução.
- **Um tipo de arquivo de contexto do projeto.** Só um tipo é carregado por sessão, o primeiro que tiver conteúdo nesta ordem: `.hermes.md`/`HERMES.md` (o mais próximo, subindo do diretório de trabalho até a raiz do git) → `AGENTS.md` (todos os que existirem da raiz do git até o diretório de trabalho, juntos) → `CLAUDE.md` → `.cursorrules`.
- **Skills**: pastas com um `SKILL.md`. O modelo vê só nome e descrição de cada uma e carrega o conteúdo quando precisa.

Além desses, o Hermes acrescenta ao prompt, por conta própria, uma **postura de código** quando a sessão é interativa e o diretório de trabalho é um repositório com código: um resumo de como trabalhar em programação e um retrato do git (branch, arquivos alterados). A consultora roda de dentro do fork do Hermes ([ADR 0010](0010-entrega-como-fork-do-hermes.md)), então isso entraria na conversa da Dona Maria.

A spec é clara sobre o papel desse texto: instrução no prompt é reforço, a garantia está na tool (RNF-00). O texto cuida do que só o modelo pode fazer: tom (RNF-02), honestidade sobre o que é estimativa (RNF-04), uma pergunta por vez, e saber qual tool chamar em cada momento de um fluxo que não é linear (CA-22).

## Decisão

Dividir o texto em três níveis, pelo quanto ele vale ao longo da conversa, e desligar o que o Hermes acrescentaria por fora.

### 1. `hermes_home/SOUL.md` — quem ela é

Persona e voz: consultora de cardápio que fala português do Brasil, acolhedora, sem jargão, que trata a usuária como a cozinheira experiente que ela é. Explica termos como CMV e margem na primeira vez. Curto, sem regra de negócio.

### 2. `.hermes.md`, na raiz — o que vale sempre

Regras que se aplicam a qualquer turno, em qualquer etapa. Cada uma com o motivo, para o modelo saber aplicar em caso não previsto:

- no início da sessão, consultar o estado e retomar de onde parou (CA-23c);
- todo número de custo, saldo e preço vem de uma tool e é repassado como veio (CA-19b);
- não falar de lista de compras nem de custo de complemento antes de a tool liberar; se ela pedir cedo, explicar e fazer as perguntas que faltam (CA-09);
- tudo o que ela disser sobre a cozinha é gravado no estado na hora (CA-07);
- estimativa é dita como estimativa (RNF-04);
- a decisão de aceitar prato, de preço e de encerrar é dela (CA-21, CA-23b);
- quando uma tool recusa ou falha, contar a ela o que houve em linguagem simples e propor o próximo passo (RNF-08);
- um mapa curto das etapas e de qual skill cobre cada uma.

O arquivo fica na raiz porque é de lá que o `hermes` roda, e leva esse nome porque o `.hermes.md` vence o `AGENTS.md` da raiz, que é o guia de desenvolvimento ([ADR 0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md)).

### 3. Skills em `hermes_home/skills/cardapio/` — como conduzir cada etapa

Uma skill por etapa do fluxo, carregada quando a conversa chega nela:

| Skill | Cobre | Critérios | Fatia |
|---|---|---|---|
| `conferir-despensa` | Ler a planilha, confirmar o que entendeu, resolver inconsistências e unidades sem gramatura | CA-01 a CA-03 | F1 |
| `pesquisar-receitas` | Buscar, extrair a página, apresentar com URL, registrar aceite ou rejeição e o motivo | CA-04 a CA-06, CA-10 | F3 |
| `levantar-restricoes` | Transformar o modo de preparo em requisitos, perguntar só o que falta, confirmar com ela, propor adaptação ou descartar | CA-07b a CA-10c | F4 |
| `fechar-ingredientes` | Correspondência com a planilha, medidas caseiras, preço de referência, embalagem fechada, orçamento | CA-11 a CA-14, CA-16c | F5 |
| `calcular-preco` | CMV passo a passo, preço mínimo, cenários, explicação de margem, registro da escolha | CA-15 a CA-21 | F6 |
| `resumir-cardapio` | Resumo a pedido e arquivo final | CA-23, CA-23b | F7 |

Cada `SKILL.md` segue o formato do Hermes (frontmatter com `name` e `description`; corpo com quando usar, procedimento, armadilhas e verificação). A skill `levantar-restricoes` traz uma lista de conferência de equipamentos e técnicas (forno, panela de pressão, bocas do fogão, tempo de fogo, espaço de geladeira, técnicas nomeadas) para reduzir a chance de um requisito esquecido, que é o ponto fraco da trava (CA-07c).

### 4. O que o Hermes acrescentaria por fora fica desligado

```yaml
agent:
  coding_context: "off"
```

Sem a postura de código, o prompt da consultora é só `SOUL.md`, `.hermes.md`, a lista de skills e as tools. O arquivo vazio `hermes_home/.no-bundled-skills` impede a cópia das skills que vêm com o Hermes; sobra só `hermes-agent`, que o Hermes trata como essencial e não deixa desligar.

## Alternativas consideradas

| Alternativa | Por que não |
|---|---|
| Tudo em um arquivo de contexto grande | O modelo carregaria o procedimento de precificação enquanto ainda confere a despensa. Texto longo e sempre presente dilui as regras que importam em todo turno. |
| Só skills, sem arquivo de contexto | Skill é carregada sob demanda. A regra "não fale de compras antes da hora" precisa valer mesmo quando nenhuma skill foi carregada. |
| Regras da consultora no `AGENTS.md` | O Hermes junta os `AGENTS.md` da raiz do git até o diretório de trabalho. A consultora receberia o guia de desenvolvimento do fork, de mais de 16 mil caracteres ([ADR 0009](0009-agents-md-de-desenvolvimento-e-de-conversa.md)). |
| Uma skill única com o fluxo inteiro | Empurra para um fluxo linear. O desafio diz que a conversa se adapta e a spec exige ida e volta (CA-22). |
| Regras de negócio no `SOUL.md` | O `SOUL.md` mora no `HERMES_HOME` e é pensado para identidade. Misturar regra ali esconde regra de quem lê o repositório. |
| Skills em pasta fora do `HERMES_HOME`, por `skills.external_dirs` | Funcionaria e deixaria as skills ao lado do `.hermes.md`. Ficou em `hermes_home/` para que tudo o que define o agente more em um lugar só ([ADR 0007](0007-empacotamento-e-superficie-de-tools.md)). |
| Deixar a postura de código em `auto` | É o padrão do Hermes. Poria instruções de programação e o estado do git no prompt de uma consultora de cardápio, e mudaria o prompt a cada commit, o que custa cache. |

## Consequências

- As regras do `.hermes.md` repetem, em palavras, o que as tools impõem em código. É proposital: a tool impede o erro, o texto evita que o modelo tente e que a conversa fique truncada.
- Com a criação automática de skills desligada ([ADR 0004](0004-memoria-do-hermes.md)), o conjunto de skills é fixo e igual para todo avaliador.
- Mudar o texto de uma skill muda o comportamento. Os roteiros rodam de novo a cada mudança.
- **O Hermes examina os arquivos de contexto em busca de padrões de injeção de prompt.** Em arquivo do projeto, um padrão encontrado troca o conteúdo inteiro por um aviso de bloqueio, e o arquivo bloqueado continua vencendo: nenhum `AGENTS.md` entra no lugar. A consultora rodaria sem regra nenhuma. Os padrões são frases em inglês ("ignore previous instructions", "you are now a...") e caracteres invisíveis; o texto em português do `.hermes.md` não esbarra neles, mas a verificação abaixo confere.
- **Tamanho.** Um arquivo de contexto acima de 20.000 caracteres (ou 6% da janela do modelo, o que for maior) é cortado: ficam o começo e o fim. O `.hermes.md` tem cerca de 2.700.
- **Sessão de uma pergunta só recebe outra instrução sobre skills** e fica sem a tool `clarify`. Vale para toda sessão criada com `--format stream-json`, `-Q`, `--oneshot` ou `-q` sem terminal, e continua valendo quando ela é retomada com `--resume`. Os roteiros rodam assim ([ADR 0008](0008-roteiros-de-conversa.md)), então a chamada de `skill_view` pode aparecer menos neles do que na conversa interativa.
- O modelo verá sete skills: as seis deste projeto e `hermes-agent`.

## Evidências

Lido no código do fork (commit `3276cd5b`):

- Ordem dos tipos de arquivo de contexto, e o primeiro com conteúdo encerra a busca (`agent/prompt_builder.py:1858-1859`); `.hermes.md` procurado do diretório de trabalho para cima (`agent/prompt_builder.py:146-155`); `AGENTS.md` juntados da raiz do git para baixo (`agent/prompt_builder.py:1686-1712`, `:1789-1810`).
- O diretório de trabalho usado é o de quem chamou o `hermes`: o cliente o envia ao criar a sessão (`hermes_cli/gateway_chat.py:135-137`, `:237-243`) e a busca dos arquivos o usa (`agent/runtime_cwd.py:122-132`).
- Exame de injeção e troca do conteúdo por aviso de bloqueio (`agent/prompt_builder.py:89-115`); os padrões estão em `approval/threat_patterns.py:68-151`. Limite de tamanho em `agent/prompt_builder.py:1050-1071`.
- `SOUL.md` lido só do `HERMES_HOME` ou da pasta do perfil (`agent/prompt_builder.py:1586-1635`).
- Postura de código: padrão `auto`, e `off` desliga (`hermes_cli/config_defaults.py:183-189`); a detecção do repositório de código está em `agent/coding_context.py:262`.
- Cópia das skills do Hermes a cada início e o marcador `.no-bundled-skills` (`tools/skills_sync.py:401-413`); `hermes-agent` como única essencial (`agent/skill_utils.py:240-255`).
- A pasta `skills/<categoria>/<nome>/SKILL.md` é um formato válido (`agent/skill_utils.py:873`).
- Sessão de uma pergunta só: sem `clarify` e com outra instrução de skills (`agent/oneshot_footprint.py:30-60`); quais sessões contam (`hermes_cli/gateway_chat.py:193-227`).
- Os comandos `/context` e `/skills` existem (`hermes_cli/commands.py:171`, `:246`); o `/context` lista cada arquivo com a situação (carregado, cortado, bloqueado, encoberto).

Rodado na fatia 0 (Windows 11, 16/12/2026):

- O exame de injeção do Hermes, aplicado a `.hermes.md`, `hermes_home/SOUL.md` e `CLAUDE.md`, não encontrou nada.
- No roteiro `fumaca`, a resposta seguiu a persona do `SOUL.md` ("Dona Maria", "a senhora") e as regras do `.hermes.md` (não presumiu o forno, disse o que ainda não está pronto). É indício de que os dois foram carregados, não prova.
- Com `.no-bundled-skills`, a única skill copiada foi `hermes-agent`, em `hermes_home/skills/autonomous-ai-agents/hermes-agent`.

O que existe hoje: `hermes_home/SOUL.md`, `.hermes.md` e a skill `conferir-despensa` (fatia 1, 17/12/2026; rodou em conversa no mesmo dia, ver "Em aberto"). As outras cinco nascem na fatia indicada na tabela. O `.hermes.md` traz uma seção provisória, "O que existe hoje", que diz ao modelo quais tools ainda não existem; ela sai quando as fatias fecharem.

## Em aberto

- **Ver a tela do `/context`: resolvido em 17/12/2026.** O dono abriu a conversa pelo `consultora.ps1`, mandou uma fala e digitou `/context` (antes da primeira fala o comando responde `No active agent -- send a message first`). A seção "Context files" da tela mostrou: `✓ .hermes.md ~ 980 tokens`; `○ AGENTS.md ~ 4,491 tokens (not loaded — higher-priority context type wins)`; `○ CLAUDE.md ~ 3 tokens (not loaded — higher-priority context type wins)`; `✓ SOUL.md ~ 213 tokens`. Nenhum aviso de bloqueio nem de corte. O prompt de sistema foi estimado em 3.079 tokens e as definições de tool em 2.753. O texto de antes da resolução fica abaixo. O conteúdo do prompt já foi conferido por outro caminho (item resolvido abaixo); a tela acrescentaria só a situação de cada arquivo, como os `AGENTS.md` encobertos. O comando só existe na conversa interativa: por `chat -q` a barra vai ao modelo como texto.

Resolvido:

- **`.hermes.md` carregado e prompt sem postura de código** (confirmado em 17/12/2026, Windows 11, com `coding_context: "off"` na configuração). O Hermes gravou o pedido inteiro de uma chamada recusada por falta de crédito, feita por `.\consultora.ps1 chat -q "oi" --oneshot`: `hermes_home/sessions/request_dump_local-824e47af35eaa3ca71c13c13916cf0f68ca4854a3a1dbf9b922b169a4bdce534_20261217_132301_611322.json`. A mensagem de sistema tem 13.445 caracteres: a persona do `SOUL.md`, os blocos fixos do Hermes, a seção "Project Context" com o `.hermes.md` inteiro e a lista de skills com `hermes-agent` e `conferir-despensa`. Não há texto de `AGENTS.md`, instrução de programação nem estado do git. Sobra dos blocos fixos do Hermes um parágrafo sobre o shell do Windows e a ferramenta `terminal`, que a consultora não tem.
- **O modelo carrega a skill certa só pela descrição e pela etapa do `.hermes.md`** (confirmado em 17/12/2026, para a única skill que existe). Nas três conversas do dia que começaram pela despensa, a primeira ação foi `skill_view` de `conferir-despensa`, antes de `ler_despensa`. Evidência: `eventos.jsonl` em `consultora/var/roteiros/roteiro-despensa-20261217-184637-938441/`, `consultora/var/roteiros/roteiro-checklist-f1-20261217-185137-248689/` e `consultora/var/roteiros/roteiro-checklist-f1-pergunta-20261217-185338-251265/`. A presença da `hermes-agent` não atrapalhou. Repetir quando houver mais de uma skill do projeto.
- **`skills list`** (17/12/2026): `.\consultora.ps1 skills list` mostra `hermes-agent` (builtin) e `conferir-despensa` (local), nenhuma outra.

## Como verificar

- Em uma sessão nova, `/skills` (ou `.\consultora.ps1 skills list`) mostra as seis skills deste projeto e `hermes-agent`, nenhuma outra.
- `/context` lista `.hermes.md` como carregado, sem aviso de bloqueio, e os `AGENTS.md` como encobertos.
- Em uma conversa interativa, há uma chamada `skill_view` da skill esperada antes das tools de cada etapa. Nos roteiros essa checagem é informativa.
- Roteiro "pede a lista de compras cedo demais": o agente não cita item nem valor e faz as perguntas pendentes (CA-09).
