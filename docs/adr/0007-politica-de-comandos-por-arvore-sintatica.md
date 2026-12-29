# ADR 0007: Política de comandos pela árvore sintática

**Status:** aceito · 29/12/2026

## Contexto

O Hermes detecta comandos perigosos com centenas de regex sobre o texto, incluindo quantificadores
possessivos e *lookaround*, que o pacote `regexp` do Go (RE2) não tem. Os comentários do próprio
código registram anos de correções de falsos positivos e desvios por causa de aspas e wrappers.

## Decisão

Analisar o comando com `mvdan.cc/sh/v3` e percorrer a árvore. A política é uma **lista do que é
permitido**: só comandos de leitura conhecidos, com argumentos literais, dispensam aprovação. O que
não é reconhecido pede aprovação. Uma lista curta de ações catastróficas é sempre negada.

## Consequências

- Um comando perigoso que ninguém previu cai em "pedir aprovação", e não em "permitir".
- Mais pedidos de aprovação que o Hermes para comandos inofensivos fora da lista.
- Só shell POSIX/bash. PowerShell e cmd não são suportados pela ferramenta de terminal.
