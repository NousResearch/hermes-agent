# ADR 0004: Runs duráveis, retomáveis em qualquer processo

**Status:** aceito · 29/12/2026

## Contexto

O Hermes bloqueia uma thread durante todo o turno, inclusive esperando a aprovação humana. Isso não
funciona em Vercel Functions, nem sobrevive a um deploy.

## Decisão

Um turno é uma linha em `runs`. Cada passo é gravado antes de o próximo começar. O motor pode parar em
qualquer fronteira de passo (fim da fatia, aprovação, queda) e outro processo continua a partir do
banco. Antes de executar uma ferramenta, grava-se `tool_executions` como `running`.

## Consequências

- Aprovações podem levar horas sem ocupar recurso.
- Mais gravações por turno (algumas dezenas de milissegundos por passo, desprezíveis perto da
  inferência).
- Uma ferramenta com efeito, interrompida no meio, vira "efeito desconhecido" e o modelo é instruído a
  verificar. Exatamente uma vez não é possível sem cooperação do sistema externo.
- O texto de uma chamada ao modelo interrompida é perdido e a chamada é refeita. Isso custa tokens,
  mas nunca efeitos.
