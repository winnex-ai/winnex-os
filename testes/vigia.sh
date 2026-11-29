#!/bin/bash
# VIGIA — registra o estado da maquina a cada 2 s enquanto os testes correm.
#
# POR QUE ISTO EXISTE. Em 2026-11-19 a maquina parou as 11:47:57 e so voltou as
# 11:52:46, durante uma rajada de containers. Nao houve OOM, nao houve panic,
# nao houve shutdown: o journal simplesmente acaba. Testar de novo no mesmo
# regime sem instrumentacao e repetir o travamento as cegas.
#
# O QUE A COLUNA DIZ. O ultimo registro antes do silencio foi a desativacao de
# um `var-lib-docker-rootfs-overlayfs-*.mount`. Se `mounts_D` (processos presos
# em I/O) subir junto com o numero de containers, a hipotese do mount ganha
# evidencia. Se for `mem_livre` caindo, e memoria. As duas hipoteses ficam
# separadas na mesma linha, para nao precisar adivinhar depois.
#
# Uso: ./vigia.sh <arquivo-de-saida> [segundos]
# Segundos = 0 (padrao) roda ate alguem matar. Um valor fixo encerra sozinho,
# que e o modo seguro: nao depende de o pai continuar vivo para o arquivo ser
# gravado por inteiro.

SAIDA="${1:-/tmp/vigia.log}"
DURACAO="${2:-0}"
INICIO=$(date +%s)

: > "$SAIDA"
echo "# hora procs threads mem_livre_MB swap_MB carga1 mounts_D docker_rodando winnex_code" >> "$SAIDA"

enquanto() {
    [ "$DURACAO" -eq 0 ] && return 0
    [ $(( $(date +%s) - INICIO )) -lt "$DURACAO" ]
}

while enquanto; do
    hora=$(date +%H:%M:%S)
    procs=$(ps -e --no-headers 2>/dev/null | wc -l)
    threads=$(ps -eLf --no-headers 2>/dev/null | wc -l)
    mem=$(free -m 2>/dev/null | awk '/^Mem:/{print $7}')
    swapu=$(free -m 2>/dev/null | awk '/^Swap:/{print $3}')
    carga=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null)
    # processos presos em I/O ininterrompivel (estado D)
    dcount=$(grep -l "^State:.D" /proc/[0-9]*/status 2>/dev/null | wc -l)
    dr=$(docker ps -q 2>/dev/null | wc -l)
    wc_=$(pgrep -c winnex-code 2>/dev/null || echo 0)
    echo "$hora $procs $threads ${mem:--} ${swapu:--} ${carga:--} $dcount $dr $wc_" >> "$SAIDA"
    sleep 2
done

echo "# vigia encerrado em $(date +%H:%M:%S) apos $(( $(date +%s) - INICIO ))s" >> "$SAIDA"
