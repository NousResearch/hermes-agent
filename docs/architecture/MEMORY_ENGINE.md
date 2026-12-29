# Memory Engine

Pacote `jarvis/internal/memory` e compactação em `jarvis/internal/contextwindow`.

## Camadas

| Camada | O que é | Onde |
|---|---|---|
| Curto prazo | Mensagens ativas da sessão | `messages` com `compacted = false` |
| Curada | Fatos pequenos que valem para toda sessão; entram no prompt | `memories`, tipos `profile` e `notes` |
| Semântica | Fatos sem limite de quantidade, buscados quando relevantes | `memories`, tipo `fact` |
| Episódica | O que aconteceu em conversas passadas | busca textual em `messages`; resumos de compactação |

As camadas curta, curada e episódica vêm do Hermes. A semântica é nova: lá ela só existe por
provedores externos.

## Procedência

O Hermes grava texto solto. Aqui cada memória diz de onde veio:

- `user_stated`: criada pelo próprio usuário pela API;
- `agent_recorded`: gravada pelo modelo. Fica **não confirmada** até o usuário confirmar.

O prompt separa os dois grupos e diz ao modelo que memórias não confirmadas são anotações dele, não
fatos. `POST /v1/memories/{id}/confirm` promove; editar o conteúdo desfaz a confirmação.

## Gravação

- Lote atômico: `add`, `patch` e `remove` em uma transação; o orçamento de caracteres é conferido só
  no resultado final (comportamento do Hermes).
- Orçamentos: 2.200 caracteres para `notes` e 1.375 para `profile`.
- Conteúdo que parece credencial é recusado. Conteúdo com padrão de injeção também.
- Remoção é apagamento real, inclusive do vetor.

## Recuperação

`memory.Service.Recall` combina duas listas por *Reciprocal Rank Fusion*: busca textual do PostgreSQL
(`simple` + `unaccent`, pois as conversas misturam idiomas) e, quando há embeddings, distância de
cosseno no pgvector. Sem pgvector ou sem provedor de embeddings, a busca textual funciona sozinha; é o
modo padrão.

O resultado entra como bloco delimitado **na mensagem do usuário**, nunca no prompt de sistema, para
não invalidar o cache de prefixo.

Vetores ficam em `memory_embeddings`, com o nome do modelo. Trocar de modelo não mistura espaços
vetoriais: a consulta filtra pelo modelo atual e o worker recalcula o que falta. Não há índice HNSW:
a consulta é filtrada por usuário e a varredura exata basta para milhares de itens
([ADR 0006](../adr/0006-pgvector-opcional.md)).

## Compactação

1. Dispara a 50 % da janela (75 % se a janela tiver menos de 512 mil tokens).
2. Troca resultados antigos e grandes de ferramentas por um resumo de uma linha, sem LLM.
3. Se ainda não basta, escolhe o miolo: preserva as primeiras mensagens e uma cauda limitada por
   tokens, sem separar tool call de resultado, e sempre mantendo a última mensagem do usuário.
4. Resume o miolo em seções fixas, incluindo o resumo anterior (iterativo), com segredos redigidos.
5. Em uma transação: grava o resumo e marca as linhas antigas como `compacted`.

Nada é apagado: a transcrição original continua pesquisável. Se o resumo falhar, a transcrição fica
intacta e há um período de espera antes da próxima tentativa.
