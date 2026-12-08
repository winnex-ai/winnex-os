#!/bin/sh
# configurador.sh — a tela que aparece antes do agente.
#
# WHY THIS EXISTS AND WHY IT IS NOT A FULL DESKTOP
# ------------------------------------------------
# A stick boots on a machine nobody has seen: unknown network, unknown screen,
# possibly a laptop with no cable. Before anything can be built, two things have
# to be true: the screen works and the machine is on the network. That is a
# configuration tool, not a desktop — a full desktop would be several hundred
# megabytes of browser and office suite that nothing here uses.
#
# After it succeeds, it hands over to the agent. It never opens the agent
# itself: the agent runs from the prompt, and only once the network is up,
# because an agent without a model is a shell with extra steps.

set -eu

say()  { printf '\033[1;36mwinnex\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwinnex\033[0m %s\n' "$*" >&2; }

# --- 1. start the graphical server -----------------------------------------
# The driver is chosen by what the machine has, in order of what works on real
# hardware without configuration: modesetting (kernel KMS) first, then fbdev,
# then vesa as the last resort that always comes up.
start_x() {
    for driver in modesetting fbdev vesa; do
        say "trying video driver: $driver"
        if startx /usr/bin/configurador-tela -- -keeptty -nolisten tcp \
             -logfile /tmp/xorg.log >/dev/null 2>&1; then
            return 0
        fi
        if Xorg :0 -configure >/dev/null 2>&1; then
            Xorg :0 -keeptty >/tmp/xorg.log 2>&1 &
            sleep 2
            return 0
        fi
    done
    return 1
}

# --- 2. the configuration screen -------------------------------------------
# Yad is GTK and present on Alpine; it draws the form and returns the answers as
# one line per field, which a shell can read without a helper library.
configurador_tela() {
    local resposta
    resposta=$(yad --form --title="winnex — setup" \
        --text="<b>Welcome.</b>\n\nConfigure the network and the model. The agent starts afterwards." \
        --field="Network:CB" "dhcp!static!no network" \
        --field="IP:" "" \
        --field="Mask:" "255.255.255.0" \
        --field="Gateway:" "" \
        --field="DNS:" "1.1.1.1" \
        --field="Wi-Fi (SSID):" "" \
        --field="Wi-Fi (password):H" "" \
        --field="Provider:CB" "sg-core!anthropic!openai-local!other" \
        # ── O PADRÃO É O MOTOR LOCAL, NÃO UM TÚNEL (corrigido 2026-12-08) ──
        # Era `http://10.100.0.1:30001`, o endereço do motor dentro de uma VPN
        # concreta. O pendrive carrega o próprio motor e o próprio modelo: um
        # padrão que aponta para fora faz o produto pedir rede a quem o comprou
        # justamente para não depender dela. Este valor é o único que funciona
        # numa máquina que acabou de ligar sem configuração nenhuma.
        --field="Endpoint:" "http://127.0.0.1:30001" \
        --field="Model:" "qwen3-4b" \
        --field="API key:H" "" \
        --button="Cancel:1" --button="Apply:0" \
        --width=520 --height=520 2>/dev/null) || return 1

    # Yad separates fields with | — read them in order.
    echo "$resposta"
}

# --- 3. apply the network ---------------------------------------------------
apply_network() {
    local net="$1" ip="$2" mask="$3" gw="$4" dns="$5" ssid="$6" password="$7"

    # NetworkManager is what gives a screen like any distribution's; it is
    # already running from the init, and nmcli is its command line.
    case "$net" in
        dhcp)
            for iface in $(nmcli -t -f DEVICE device status | cut -d: -f1); do
                [ "$iface" = "lo" ] && continue
                nmcli device connect "$iface" 2>/dev/null || true
            done
            ;;
        static)
            local iface
            iface=$(nmcli -t -f DEVICE device status | cut -d: -f1 | grep -v lo | head -1)
            [ -n "$iface" ] || { warn "nenhuma interface"; return 1; }
            nmcli connection add type ethernet con-name winnex ifname "$iface" \
                ipv4.method manual ipv4.addresses "$ip/$mask" \
                ipv4.gateway "$gw" ipv4.dns "$dns" 2>/dev/null
            nmcli connection up winnex 2>/dev/null
            ;;
        "no network") return 0 ;;
    esac

    if [ -n "$ssid" ]; then
        nmcli device wifi connect "$ssid" password "$password" 2>/dev/null || \
            warn "wifi falhou em $ssid"
    fi

    # Wait for an address, because the next step needs it.
    local i=0
    while [ "$i" -lt 15 ]; do
        if ip -4 addr show | grep -q "inet .*scope global"; then
            return 0
        fi
        i=$((i + 1)); sleep 1
    done
    return 1
}

# --- 4. write the config ----------------------------------------------------
write_config() {
    local provider="$1" endpoint="$2" model="$3" key="$4"
    local conf="${WNNEX_CONFIG:-/boot/winnex.conf}"
    [ -w "$conf" ] || conf=/tmp/winnex.conf

    {
        echo "# escrito pelo configurador em $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "provider=$provider"
        echo "base_url=$endpoint"
        echo "model=$model"
        echo "api_key=$key"
        echo "net_mode=dhcp"
        echo "project_dir=/work"
    } > "$conf"
    say "setup saved to $conf"
}

# --- 5. the flow ------------------------------------------------------------
main() {
    say "starting the graphical setup"
    if ! start_x; then
        warn "could not open the graphical setup (no video driver?)"
        warn "falling back to text setup"
        configurar_texto
        return
    fi

    local linha
    if ! linha=$(configurador_tela); then
        say "setup cancelled; continuing with the configuration already present"
        return 0
    fi

    local net ip mask gw dns ssid password prov endpoint model key
    IFS='|' read -r net ip mask gw dns ssid password prov endpoint model key <<EOF
$linha
EOF

    say "applying the network: $net"
    apply_network "$net" "$ip" "$mask" "$gw" "$dns" "$ssid" "$password" || \
        warn "the network did not confirm an address; the agent will say so"

    write_config "$prov" "$endpoint" "$model" "$key"
    say "done. The agent starts now."
}

# The text fallback: the same questions, for a machine whose screen the
# graphical server could not use. A stick that requires a working GPU to be
# configured is a stick that fails on half the machines it is plugged into.
configurar_texto() {
    printf '\n  Network [dhcp/static/none]: '; read -r net
    printf '  Provider: '; read -r prov
    printf '  Endpoint: '; read -r endpoint
    printf '  Model: '; read -r model
    printf '  API key: '; read -r key
    write_config "${prov:-sg-core}" "${endpoint:-http://127.0.0.1:30001}" \
                 "${model:-qwen3-4b}" "$key"
    apply_network "${net:-dhcp}" "" "" "" "1.1.1.1" "" "" || true
}

main "$@"
