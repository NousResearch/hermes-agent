#!/bin/sh
# Entrypoint da imagem tars-tor. "tor" ou "privoxy"; qualquer outra coisa é executada como está.
set -eu

case "${1:-tor}" in
    tor)
        # O DataDirectory vem de /srv/tars/tor (bind): o Tor exige dono tor e modo 700.
        mkdir -p /var/lib/tor
        chown -R tor:tor /var/lib/tor
        chmod 700 /var/lib/tor
        exec su-exec tor tor -f /etc/tor/torrc
        ;;
    privoxy)
        exec su-exec privoxy privoxy --no-daemon /etc/privoxy/config
        ;;
    *)
        exec "$@"
        ;;
esac
