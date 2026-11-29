#!/usr/bin/env bash
# start-demo.sh — sobe a demo pública do Winnex AI.
#
# O QUE ESTE SCRIPT RESOLVE
# -------------------------
# O gateway tem sete variáveis de ambiente que precisam estar certas ao mesmo
# tempo, e quatro delas não têm um padrão útil: o token, o arquivo de
# credenciais do motor, a lista de provedores e o diretório do corpus. Subir
# na mão funcionou depois de três tentativas erradas (token com o nome
# trocado, credencial sem o caminho, `providers.json` sem o caminho), e cada
# erro desses se apresenta como "o motor não responde" — a mesma mensagem para
# três causas diferentes. Este script fixa as quatro num lugar só.
#
# COMO USAR
#   ./start-demo.sh            sobe em 10.100.0.1:8084 (só pelo túnel WireGuard)
#   ./start-demo.sh --public   explica o caminho público (VPS + nginx; sem terceiros)
#   ./start-demo.sh --status   mostra o que está no ar
#   ./start-demo.sh --stop     derruba o gateway
#
# BSL 1.1 | pay@winnex.ai
set -euo pipefail

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$AQUI"

SECRETO="$AQUI/gateway-secret.conf"

# Caminhos por ambiente, sem default de máquina.
#
# Antes tinham "/home/<quem escreveu>/...", que funcionava só nesta máquina e
# num clone apontaria para o vazio. Aqui faltar é um erro dito, não um caminho
# errado usado em silêncio — o checar() abaixo lista o que falta pelo nome.
ENGINE="${WINNEX_ENGINE:-}"
CORPUS="${WINNEX_WORKSPACE:-}"
CRED="${WNNEX_CONFIG:-$HOME/.config/winnex-code/credentials}"
PROVS="${WNNEX_PROVIDERS:-}"
PORTA="${WINNEX_PORT:-8084}"
BIND="${WINNEX_BIND:-10.100.0.1}"

pid_na_porta() {
  ss -lntpH 2>/dev/null | grep ":${PORTA} " | grep -oP 'pid=\K[0-9]+' | head -1 || true
}

parar() {
  local pid; pid="$(pid_na_porta)"
  if [ -n "$pid" ]; then
    kill "$pid" 2>/dev/null || true
    sleep 2
    echo "gateway parado (pid $pid)"
  else
    echo "nada escutando em ${PORTA}"
  fi
}

checar() {
  local faltando=0
  [ -f "$SECRETO" ]                 || { echo "FALTA: $SECRETO (o token do demo)"; faltando=1; }
  [ -x "$ENGINE" ]                  || { echo "FALTA: motor executável em $ENGINE"; faltando=1; }
  [ -d "$CORPUS" ]                  || { echo "FALTA: corpus em $CORPUS"; faltando=1; }
  [ -f "$CRED" ]                    || { echo "FALTA: credenciais em $CRED"; faltando=1; }
  [ -f "$PROVS" ]                   || { echo "FALTA: $PROVS"; faltando=1; }
  return $faltando
}

subir() {
  checar || { echo "corrija o que falta acima e tente de novo"; exit 1; }
  parar >/dev/null 2>&1 || true

  # O token NÃO é escrito em lugar nenhum: ele entra no ambiente do processo,
  # que é o único lugar onde ele precisa existir.
  export WINNEX_GATEWAY_TOKEN="$(cat "$SECRETO")"
  export WNNEX_CONFIG="$CRED"
  export WNNEX_PROVIDERS="$PROVS"
  export WINNEX_ENGINE="$ENGINE"
  export WINNEX_WORKSPACE="$CORPUS"
  export WINNEX_BIND="$BIND"
  export WINNEX_PORT="$PORTA"

  setsid nohup python3 ./gateway.py > /tmp/gw.log 2>&1 < /dev/null &
  sleep 5

  if [ -z "$(pid_na_porta)" ]; then
    echo "não subiu; últimas linhas do log:"
    tail -15 /tmp/gw.log
    exit 1
  fi
  echo "gateway no ar em ${BIND}:${PORTA}"
  curl -s -m 5 "http://${BIND}:${PORTA}/health" || true
  echo
}

status() {
  local pid; pid="$(pid_na_porta)"
  if [ -n "$pid" ]; then
    echo "gateway : rodando (pid $pid) em ${BIND}:${PORTA}"
  else
    echo "gateway : parado (${BIND}:${PORTA})"
  fi
  echo "motor   : $ENGINE"
  echo "corpus  : $CORPUS"
  # O Tailscale foi REMOVIDO em 2026-11-15. O caminho público do gateway é
  # agora exclusivamente WireGuard até o VPS e o nginx dele na 443:
  #   site → https://<IP do VPS>/v1/ → nginx → 10.100.0.1:8084 (pelo túnel)
  # Não há terceiro no caminho, e é assim que fica (decisão de 2026-11-15).
  # se alguém restaurar o backup do Tailscale, o --status diz que ele existe
  # mas não é usado — antes de alguém achar que ele faz parte do caminho.
  if [ -d "$AQUI/.removido-tailscale-20261115" ]; then
    echo "AVISO: há um backup do Tailscale em .removido-tailscale-20261115/,"
    echo "       mas ele NÃO faz parte do caminho. O gateway é publicado pelo"
    echo "       nginx do VPS sobre WireGuard. Ver README."
  fi
  echo "túnel   : $(
    if timeout 3 bash -c "echo > /dev/tcp/10.100.0.2/22" 2>/dev/null; then
      echo "10.100.0.2 (VPS) alcançável"
    else
      echo "10.100.0.2 (VPS) NÃO alcançável — ver 'wg show' e 'setup-wg-peer.sh'"
    fi
  )"
}

publicar() {
  # ANTES: publicava por Tailscale Funnel. REMOVIDO em 2026-11-15 — decisão de
  # não usar serviço de terceiros no caminho de dados; só WireGuard até o VPS.
  #
  # A publicação agora não é feita por este script: o nginx do VPS
  # (174.138.179.218) expõe /health e /v1/ na 443 e faz proxy para
  # 10.100.0.1:8084 pelo túnel. Apontar o site para lá é a publicação.
  cat <<'FIM'
Publicação por serviço de terceiros foi removida (2026-11-15).

O caminho público é o VPS por WireGuard, sem intermediário:

  site  →  https://174.138.179.218/v1/chat/completions
              │  nginx do VPS :443
              ▼
          10.100.0.1:8084   (gateway, pelo túnel wg0)

Para conferir que o caminho está de pé:

  ./start-demo.sh --status
  curl -sk https://174.138.179.218/health
FIM
  return 0
}

case "${1:-}" in
  --stop)   parar ;;
  --status)
    # As variáveis vivem no EnvironmentFile do systemd; sem isto o --status
    # imprime "motor" e "corpus" vazios e parece que nada está configurado.
    #
    # Lido com grep, NÃO com `source`: o arquivo tem `EnvironmentFile=` no
    # formato KEY=VALOR cru, e um valor com `(` é erro de sintaxe para o bash
    # (medido 2026-11-15 — a senha do FTP tem parêntese). O systemd não
    # executa o arquivo, o shell sim; por isso aqui só se lê o que interessa.
    ENVF="$HOME/.config/winnex-demo/env"
    if [ -r "$ENVF" ]; then
      ENGINE="${ENGINE:-$(sed -n 's/^WINNEX_ENGINE=//p' "$ENVF" | head -1)}"
      CORPUS="${CORPUS:-$(sed -n 's/^WINNEX_WORKSPACE=//p' "$ENVF" | head -1)}"
    fi
    status ;;
  # --public não sobe nada: a publicação é o nginx do VPS apontando para cá.
  --public) publicar ;;
  *)        subir ;;
esac
