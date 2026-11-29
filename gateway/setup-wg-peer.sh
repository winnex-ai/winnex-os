#!/usr/bin/env bash
#
# winnex — configura o peer do VPS no WireGuard do host
# =====================================================
#
# CONTEXTO (levantado em 2026-11-11)
# ----------------------------------
# O port forwarding do roteador JÁ EXISTE e funciona:
#
#     <ip-publico-do-operador>:51820/UDP  →  192.168.1.50:51820/UDP
#
# Comprovado por captura de pacote na interface enp4s0:
#     174.138.179.218.45423 > 192.168.1.50.51820: UDP, length 41
#
# O wg0 do host já escuta nessa porta com estas chaves:
#     public key : B61UjmC7NFPXPJlay3byv7oui+Pr7i3VMT3/YPkbUBs=
#     listen port: 51820
#     address    : 10.100.0.1/24
#
# Falta apenas autorizar o VPS como peer. O peer foi adicionado em memória
# por um container com NET_ADMIN, mas isso NÃO persiste: se a interface
# reiniciar (ou a máquina reiniciar), ele some. Este script corrige isso
# gravando também no arquivo de configuração.
#
# O que ele faz
# -------------
#   1. valida que está rodando como root e que o wg0 existe
#   2. faz backup do /etc/wireguard/wg0.conf
#   3. adiciona o peer na interface em execução (idempotente)
#   4. persiste o peer no arquivo, para sobreviver a restart
#   5. valida a sintaxe do arquivo resultante
#   6. mostra o estado final
#
# É seguro rodar mais de uma vez: se o peer já existir, não duplica.
#
set -euo pipefail

WG_IF="wg0"
VPS_PUB="PuGB0q15tHu7mnpvG8vF2l+RtJ7+e7h4IF0xgPwckww="
VPS_IP="10.100.0.2/32"
CONF="/etc/wireguard/${WG_IF}.conf"

verde() { printf '\033[32m%s\033[0m\n' "$*"; }
verm()  { printf '\033[31m%s\033[0m\n' "$*"; }
info()  { printf '\033[36m%s\033[0m\n' "$*"; }

# ── 1. Pré-condições ───────────────────────────────────────────────────
[[ $EUID -eq 0 ]] || { verm "Rode com sudo:  sudo $0"; exit 1; }

command -v wg >/dev/null || { verm "wireguard-tools não instalado"; exit 1; }

if ! ip link show "$WG_IF" >/dev/null 2>&1; then
    verm "A interface $WG_IF não existe."
    info "Tente:  sudo wg-quick up $WG_IF"
    exit 1
fi

info "== Estado ANTES =="
wg show "$WG_IF" || true
echo

# ── 2. Backup ──────────────────────────────────────────────────────────
if [[ -f "$CONF" ]]; then
    BKP="${CONF}.bak-$(date +%Y%m%d-%H%M%S)"
    cp -a "$CONF" "$BKP"
    chmod 600 "$BKP"
    verde "Backup: $BKP"
else
    verm "Aviso: $CONF não existe. O peer será aplicado só em memória."
    info "Para persistir, primeiro restaure a configuração do wg0."
fi

# ── 3. Peer na interface em execução ───────────────────────────────────
wg set "$WG_IF" peer "$VPS_PUB" allowed-ips "$VPS_IP"
verde "Peer aplicado na interface $WG_IF"

# ── 4. Persistência no arquivo ─────────────────────────────────────────
if [[ -f "$CONF" ]]; then
    if grep -qF "$VPS_PUB" "$CONF"; then
        verde "Peer já constava em $CONF (nada a duplicar)"
    else
        cat >> "$CONF" <<EOF

[Peer]
# VPS Interserver — gateway público do site winnex.com.br
# Adicionado em $(date +%Y-%m-%d) pelo setup-wg-peer.sh
PublicKey = $VPS_PUB
AllowedIPs = $VPS_IP
EOF
        chmod 600 "$CONF"
        verde "Peer persistido em $CONF"
    fi

    # ── 5. Validar sintaxe ─────────────────────────────────────────────
    if wg-quick strip "$WG_IF" >/dev/null 2>&1; then
        verde "Configuração válida (wg-quick strip OK)"
    else
        verm "ERRO: a configuração ficou inválida. Restaure o backup:"
        verm "  sudo cp -a ${BKP:-$CONF} $CONF"
        exit 1
    fi
fi

# ── 6. Estado final ────────────────────────────────────────────────────
echo
info "== Estado DEPOIS =="
wg show "$WG_IF"

echo
info "Aguardando handshake com o VPS (keepalive de 25 s)..."
info "O VPS está discando para <ip-publico-do-operador>:51820. Se o túnel subir,"
info "latest-handshake deixa de ser 0 e 'transfer' mostra bytes recebidos."
