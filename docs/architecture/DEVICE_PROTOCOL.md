# Protocolo de dispositivos

Dois protocolos independentes: o da nuvem com o gateway doméstico e o do gateway com aparelhos simples,
como um ESP32.

## Gateway doméstico

`cmd/gateway` roda dentro da casa (um Raspberry Pi ou o próprio computador), não abre porta nenhuma e só
faz conexões de saída. O arquivo de configuração dele define o que existe e o que pode ser feito. A API
conhece apenas nomes de dispositivos e ações: endereços, MACs e linhas de comando nunca saem da casa.

```yaml
devices:
  - name: desktop            # outro computador da rede: Wake-on-LAN e observação
    driver: computer
    mac: "aa:bb:cc:dd:ee:ff" # sem mac, só observa
    broadcast: 192.168.0.255:9
    probe: 192.168.0.10:22   # serviço que está sempre no ar quando ele está ligado
    wake_timeout: 2m
  - name: desktop            # em outro gateway: o computador onde ele roda
    driver: host
    allow_shutdown: true     # sem isto a ação nem é anunciada
    allow_restart: true
  - name: luz
    driver: http             # ESP32 ou similar, só em endereço da rede local
    url: http://192.168.0.50/
    token_file: /run/secrets/luz
```

(Num mesmo arquivo os nomes são únicos. O exemplo mostra o mesmo computador visto por dois gateways.)

| Chamada (token `jvg_…`) | Efeito |
|---|---|
| `PUT /v1/gateway` | Anuncia instância, boot e dispositivos. Resolve o que a instância anterior deixou pela metade |
| `POST /v1/gateway/lease` | Espera até 25 s por um comando; `204` se não houver. Também é o sinal de vida |
| `POST /v1/gateway/commands/{id}/start` | Último aviso antes de agir. `409`: o comando venceu ou é de outro, não execute |
| `POST /v1/gateway/commands/{id}/result` | `succeeded`, `failed` ou `unknown`, com o estado observado |

### Como cada resultado é confirmado

| Ação | Prova de sucesso | Sem prova |
|---|---|---|
| Ligar (Wake-on-LAN) | O `probe` aceitou uma conexão | `failed`: os pacotes saíram, mas nada respondeu |
| Reiniciar | O gateway daquele computador voltou com outro `boot_id` | `unknown` |
| Desligar | Outro gateway vê o computador desligado | `unknown`: silêncio não prova nada |
| Ligar ou desligar aparelho | O aparelho informa o novo estado ao ser consultado | `failed` ou `unknown` |

- Conexão recusada **não** prova que o computador está ligado: um firewall no caminho responde igual.
- O `boot_id` existe em Linux e macOS. No Windows, reiniciar termina como `unknown`.
- Um comando não retirado em 90 s vence e nunca é executado.
- Desligar e reiniciar nunca são reenviados depois de uma interrupção. Os demais podem ser.

## Aparelhos simples (ESP32)

Um recurso HTTP na rede local representa o aparelho:

```
GET /            → 200 {"state":"on"}      ou "off": o estado real do relé, não o último pedido
PUT /            ← {"state":"off"}         → 2xx
Authorization: Bearer <token>              se houver token_file
```

O gateway sempre lê o estado depois de escrever. Todo o protocolo está coberto por testes com um servidor
HTTP real; o firmware do ESP32 ainda não existe neste repositório. MQTT, infravermelho, TVs e
ar-condicionado entram como novos drivers de `internal/gateway`, sem mudar API, fila ou ferramentas.
