# tars-tor: cliente Tor (SOCKS 9050) e proxy de saída onion-only (privoxy, 8118) para o TARS.
# Uma imagem, dois containers no compose: "tor" (command: tor) e "onion-proxy" (command: privoxy).
FROM alpine:3.22

# tor: rede Tor; privoxy: encaminha só *.onion para o Tor e o resto direto;
# su-exec: baixa privilégios depois de ajustar o dono do DataDirectory; curl: healthchecks.
RUN apk add --no-cache tor privoxy su-exec curl ca-certificates tini \
    && tor --version && privoxy --version

COPY torrc /etc/tor/torrc
COPY privoxy.conf /etc/privoxy/config
COPY entrypoint.sh /usr/local/bin/tars-tor-entrypoint
# Protege contra checkout com CRLF no Windows.
RUN sed -i 's/\r$//' /etc/tor/torrc /etc/privoxy/config /usr/local/bin/tars-tor-entrypoint \
    && chmod 0755 /usr/local/bin/tars-tor-entrypoint \
    && su-exec tor tor --verify-config -f /etc/tor/torrc \
    && privoxy --config-test /etc/privoxy/config

ENTRYPOINT ["/sbin/tini", "--", "/usr/local/bin/tars-tor-entrypoint"]
CMD ["tor"]
