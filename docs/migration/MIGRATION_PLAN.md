# Plano de migração

## Princípio

Migrar **comportamento observável do núcleo agêntico**, não arquivos. O Python fica intacto até que o
componente Go equivalente esteja implementado, testado e validado contra um provedor real.

## Fases

| Fase | Entrega | Critério de saída |
|---|---|---|
| 0. Engenharia reversa | Documentos deste diretório e de `docs/architecture` | Cada comportamento citado aponta para o arquivo de origem |
| 1. Fundação | Módulo, configuração, HTTP com Go kit, PostgreSQL, migrações, CI | API sobe, migra e responde `/readyz`; testes de integração contra PostgreSQL real |
| 2. Agent Core | Provedor, NVIDIA NIM, loop, sessões, streaming | Turno com várias chamadas de ferramenta; erro, retry, fallback e cancelamento cobertos |
| 3. Tool Engine | Registro, execução, permissões, aprovações, ferramentas seguras | Ferramenta nova não altera o motor; ação sensível para e continua após aprovação |
| 4. Memória | Compactação, memória curada, busca textual e vetorial | Conversa maior que a janela continua; fato gravado em uma sessão é achado em outra |
| 5. Autonomia | Tarefas, skills, subagentes, agendamentos, retomada | Matar o worker no meio de um run não perde nem duplica trabalho |
| 6. Automação | Dispositivos, Wake-on-LAN, gateway local, navegador, contrato ESP32 | Comando atravessa API → fila → gateway e o resultado observado volta |
| 7. Consolidação | Comparação com o Hermes, correções, remoção do Python substituído | Matriz de paridade sem lacunas nos itens do núcleo e uso real por um período |

## Riscos

| Risco | Impacto | Mitigação |
|---|---|---|
| Escopo: o Hermes tem mais de 1,3 milhão de linhas de produção | Nunca terminar | Matriz de paridade separa núcleo, adiado e fora de escopo |
| Endpoint de prototipagem da NVIDIA (limites, termos, disponibilidade) | Agente para | Fallback entre provedores; Ollama local; redação antes do envio |
| Modelo escolhido sai do catálogo | Agente para | Modelo é configuração; o motor não o conhece |
| Limite de duração em serverless | Run cortado no meio | Fatias e retomada; worker independente |
| Efeito duplicado após queda | Dano real (desligar, apagar) | Registro antes de executar; efeito desconhecido não é repetido |
| Regex de shell do Hermes não portáveis para RE2 | Lacuna de segurança | Análise pela árvore sintática com política de negar o desconhecido |
| Divergir do upstream | Conflitos ao sincronizar | Go isolado em `jarvis/`; nada do Python é alterado |

## Dependências externas

PostgreSQL ≥ 15 com `unaccent`; pgvector opcional; chave da NVIDIA para inferência; Chromium opcional
para o navegador.

## Quando remover Python

Um componente só pode ser removido se, na matriz de paridade, todos os seus critérios estiverem
validados **com provedor real**, e nada fora dele o importar. Como o Hermes é muito acoplado
(`gateway`, `cron` e `hermes_cli` importam `agent`), a remoção será por último e em blocos grandes, não
arquivo a arquivo. Enquanto o fork quiser receber atualizações do upstream, manter o Python é mais
barato do que removê-lo.
