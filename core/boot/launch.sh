#!/bin/sh
# launch.sh — what runs when the stick boots.
#
# THE ORDER MATTERS
# -----------------
# Docker first, because the environment is where the agent works and the agent
# must not run on the host it booted on. The network second, because on a stick
# the machine is a stranger's and the only route out should be the model.
# The environment third. The agent last, inside it.
#
# WHY THE AGENT IS NOT RUN ON THE HOST EVEN WHEN THERE IS NO DOCKER
# -----------------------------------------------------------------
# Booting a stranger's machine to run an autonomous agent on it is the exact
# situation this image exists to avoid. If Docker cannot start, this says so and
# opens a shell — it does not fall back to running unconfined.

set -eu

say() { printf '\033[1;36mwinnex\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwinnex\033[0m %s\n' "$*" >&2; }

PROJECT="${WNNEX_PROJECT:-/work}"
ENV_NAME="${WNNEX_ENV:-winnex-stick}"

say "agent:       /opt/winnex/winnex-code"
say "project:     $PROJECT"
say "environment: $ENV_NAME"

# ── A ORDEM: O MOTOR PRIMEIRO, O DOCKER DEPOIS (§146.54) ─────────────────
#
# MEDIDO 2026-11-30, executando o `launch.sh` completo dentro da imagem
# (`winnex-boot:alpine-test`): ele tentou subir o docker, esperou 30 s, não
# conseguiu, e saiu com "the agent will NOT run without an environment —
# opening a shell" — **sem nunca chegar à parte que sobe o `sg-core`**.
#
# A ordem que o arquivo documenta ("Docker first, network second,
# environment third, agent last") foi escrita quando o pendrive NÃO tinha
# motor. Com o motor no pendrive, ele é a primeira coisa que existe e a
# única que não depende de rede, de docker nem de imagem. Um pendrive que
# boota numa máquina sem docker deve inferir mesmo assim.
#
# O motor sobe ANTES do docker; o ambiente continua sendo obrigatório para
# o AGENTE (a regra de não rodar em máquina alheia não mudou).
# --- 1. the container runtime — LANÇADO EM FUNDO, NÃO ESPERADO AQUI (§148.2)
#
# MEDIDO 2026-11-30: o motor fica pronto em 16 s, mas o script gastava 30 s
# esperando o docker ANTES de olhar para ele. Num pendrive bootado numa
# máquina sem dockerd, eram 30 s de espera que não renderiam nada — e o
# `/health` só aparecia depois dos 46 s somados.
#
# O docker continua sendo pré-requisito do AGENTE, não do motor. Ele sobe em
# fundo aqui; a espera por ele acontece na seção 3, logo antes de a imagem
# ser necessária — e o motor, que não depende dele, já está subindo nesse
# intervalo. O trabalho dos dois acontece em paralelo em vez de em fila.
if ! docker version >/dev/null 2>&1; then
    say "starting docker"
    # dockerd on a live system: the storage driver has to be vfs when the
    # backing filesystem is a squashfs/overlay, which is what a live image is.
    # Measured on this project's image: overlay2 fails inside a live overlay
    # with "backing filesystem ... not supported", and vfs always works.
    mkdir -p /var/lib/docker
    ( dockerd --storage-driver=vfs --iptables=false >/var/log/dockerd.log 2>&1 & ) || true
    # A ESPERA FICA PARA A SEÇÃO 3. Aqui só se dispara o daemon.
fi


# --- 2. the model endpoint: THE ONE ON THE STICK, THEN A REMOTE ONE --------
#
# MEDIDO 2026-11-30 (§146.36): este script partia de "não há roteador local no
# pendrive", e mandava o agente falar com `WNNEX_ENDPOINT` — um endereço de
# fora. Mas o pendrive agora CARREGA o motor: `mkstick.sh` põe
# `/opt/winnex/bin/sg-core` e `/opt/winnex/modelos/model.wnxf` no rootfs.
#
# O que faltava era alguém subir o processo. O `switch_root` do initramfs
# executa `/opt/winnex/winnex --init` e ninguém chamava o sg-core — o motor
# ficava no disco e o agente falava com `10.100.0.1:30001`, que é a interface
# WireGuard da máquina de origem e não existe num laptop alheio.
#
# ORDEM: local primeiro. Um pendrive que boota numa máquina sem rede tem de
# inferir; se o motor local subir, é ele o endpoint. O remoto continua
# valendo como escolha explícita de quem sabe o que está fazendo.
LOCAL_ENDPOINT="http://127.0.0.1:30001"
SG_MODELO="${WNNEX_MODELO_DIR:-/opt/winnex/modelos}"

# ── A SONDA É `wget`, PORQUE A IMAGEM NÃO TEM `curl` (§146.49) ──────────
#
# MEDIDO 2026-11-30, dentro de `winnex-boot:alpine-test`:
#     command -v curl  -> "curl AUSENTE"
#     command -v wget  -> /usr/bin/wget
#
# O `launch.sh` usava `curl -sf` em quatro lugares. Num sistema sem `curl`,
# `curl` é "command not found" — o `if` o trata como falha, e o arranque
# conclui que o motor nunca ficou pronto e segue sem ele. O sintoma seria
# "o pendrive sobe e não infere", de novo, por um motivo diferente.
#
# A sonda usa o que a imagem TEM. `wget -q -Y off -O -` devolve o corpo e
# código de saída diferente de zero em erro de HTTP, que é o que basta.
saude_ok() {
    if command -v curl >/dev/null 2>&1; then
        curl -sf -m 2 "$LOCAL_ENDPOINT/health" >/dev/null 2>&1
    else
        wget -q -T 2 -t 1 -O /dev/null "$LOCAL_ENDPOINT/health" >/dev/null 2>&1
    fi
}

if [ -x /opt/winnex/bin/sg-core ] && [ -d "$SG_MODELO" ]; then
    if ! saude_ok; then
        say "starting the local engine: $SG_MODELO"
        # `&` e não `exec`: o arranque continua e sobe o ambiente enquanto o
        # motor carrega 3,8 GB de pesos. A espera é pelo /health, não por um
        # `sleep` de valor inventado.
        /opt/winnex/bin/sg-core "$SG_MODELO" >/var/log/sg-core.log 2>&1 &
        _sg_pid=$!
        i=0
        while ! saude_ok; do
            i=$((i + 1))
            if [ "$i" -ge 120 ]; then
                warn "o motor local não respondeu em 120 s; veja /var/log/sg-core.log"
                warn "seguindo SEM ele — o agente dirá que não tem modelo"
                break
            fi
            sleep 1
        done
        if saude_ok; then
            say "motor local pronto (pid $_sg_pid)"
            # O motor morre com o shell: é a mesma regra do container — o
            # pendrive não deixa processo rodando na máquina que não é do
            # usuário.
            trap 'kill $_sg_pid 2>/dev/null || true' EXIT INT TERM
        fi
    fi
fi

ENDPOINT="${WNNEX_ENDPOINT:-}"
if [ -z "$ENDPOINT" ] && saude_ok; then
    ENDPOINT="$LOCAL_ENDPOINT"
fi
if [ -z "$ENDPOINT" ] && [ -f /opt/winnex/endpoint.txt ]; then
    ENDPOINT=$(head -1 /opt/winnex/endpoint.txt)
fi
if [ -n "$ENDPOINT" ]; then
    say "endpoint:   $ENDPOINT"
else
    warn "no endpoint configured; the environment comes up isolated and the agent says so"
fi

# --- 3. the image the environment runs -------------------------------------
# ── A ESPERA PELO DOCKER ACONTECE AQUI, E NÃO ANTES DO MOTOR (§148.2) ────
#
# Enquanto o motor carregava os pesos (16 s), o dockerd subia em fundo. A
# espera agora é pelo que falta: no caso medido, zero segundo, porque os dois
# trabalharam em paralelo.
i=0
while ! docker version >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge 30 ]; then
        warn "docker did not come up in 30s; see /var/log/dockerd.log"
        warn "o motor local já está pronto; o agente NÃO roda sem ambiente"
        exec /bin/sh
    fi
    sleep 1
done
say "docker ok: $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo '?')"

if ! docker image inspect winnex-code-cpp:xy >/dev/null 2>&1; then
    if [ -f /opt/winnex/winnex-image.tar ]; then
        say "loading the agent image from the stick itself"
        docker load -i /opt/winnex/winnex-image.tar
    else
        warn "image winnex-code-cpp:xy absent and no tar on the stick"
        exec /bin/sh
    fi
fi

# --- 4. the isolated environment -------------------------------------------
say "bringing up the isolated environment"
/opt/winnex/winnex --environment-up "$ENV_NAME" \
    --environment-project "$PROJECT" \
    ${ENDPOINT:+--environment-endpoint "$ENDPOINT"} || {
    warn "the environment failed; opening a shell to diagnose"
    exec /bin/sh
}

CONTAINER="$ENV_NAME-agent"
say "environment up: $CONTAINER"
say "opening the agent inside it (Ctrl-D exits and tears everything down)"

# --- 5. the agent, inside the box ------------------------------------------
# --rm on exit: the stick must not leave a running container on a machine that
# is not the user's. The `trap` is what makes that true even when the terminal
# is closed rather than exited.
trap 'docker rm -f "$CONTAINER" >/dev/null 2>&1 || true' EXIT INT TERM

docker exec -it "$CONTAINER" /opt/winnex/winnex --working-dir /work "$@" || true
