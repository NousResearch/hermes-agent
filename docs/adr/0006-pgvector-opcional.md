# ADR 0006: pgvector opcional e sem índice aproximado

**Status:** aceito · 29/12/2026

## Decisão

- A migração do vetor só roda se a extensão estiver disponível no servidor. Sem ela, a recuperação usa
  a busca textual.
- A coluna é `vector` sem dimensão fixa, com o nome do modelo ao lado, porque o modelo de embeddings é
  configuração.
- Não há índice HNSW. Toda consulta filtra por usuário e modelo, e a varredura exata de alguns milhares
  de vetores leva milissegundos, sem perda de recall. Um índice exigiria dimensão fixa.

## Quando rever

Passando de cerca de 50 mil memórias por usuário: fixar o modelo, criar uma coluna com dimensão e o
índice HNSW.
