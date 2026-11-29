#!/usr/bin/env bash
# setup.sh — from clone to a working `winnex-code`, in one command.
#
# WHAT THIS DOES, AND IN WHAT ORDER
# ---------------------------------
# Five steps, and the order is not arbitrary:
#
#   1. check the platform        — a wrong platform fails later with a message
#                                 about the wrong thing
#   2. install what is missing   — only what is missing, so a second run is fast
#   3. compile                   — the binary does not come from apt; it comes
#                                 from this source tree
#   4. install                   — puts it in PATH, which is the step everyone
#                                 forgets and then types "command not found"
#   5. ask for the key           — the one thing the install cannot finish
#                                 without, asked once and not echoed
#   6. verify                    — runs the binary it just installed
#
# Every step says what it is about to do before doing it, and a failure names
# the step and what to do next. A setup script that stops silently is worse than
# no setup script.
#
# WHAT IT DOES NOT DO
# -------------------
# It does not install Docker. Docker's repository setup is a policy decision
# (which channel, which version), and doing it unasked is how a machine ends up
# with a second, conflicting Docker. If Docker is missing, the script says so
# and continues: the agent works without it, only the boot image does not.
#
# BSL 1.1 | pay@winnex.ai

set -euo pipefail

# --- output ----------------------------------------------------------------
#
# Colour only when stdout is a terminal, so a log file stays readable.
if [ -t 1 ]; then
    BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[1;31m'
    GREEN=$'\033[1;32m'; CYAN=$'\033[1;36m'; YELLOW=$'\033[1;33m'; OFF=$'\033[0m'
else
    BOLD=""; DIM=""; RED=""; GREEN=""; CYAN=""; YELLOW=""; OFF=""
fi

step()  { printf '\n%s==> %s%s\n' "$CYAN" "$*" "$OFF"; }
info()  { printf '    %s\n' "$*"; }
good()  { printf '    %s✓%s %s\n' "$GREEN" "$OFF" "$*"; }
warn()  { printf '    %s!%s %s\n' "$YELLOW" "$OFF" "$*"; }
fail()  { printf '\n%sERROR:%s %s\n' "$RED" "$OFF" "$*" >&2; exit 1; }

# The root of this checkout, wherever it was called from.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

printf '%s\n' "${BOLD}winnex-code — setup${OFF}"
printf '%s\n' "${DIM}root: $ROOT${OFF}"

# --- 1. platform -----------------------------------------------------------
step "Checking the platform"

case "$(uname -s)" in
    Linux) ;;
    Darwin) fail "macOS is not supported for the boot image: the target is a
Linux image. The agent compiles, but everything under boot/ assumes Linux.
Use a Linux machine." ;;
    *) fail "unsupported system: $(uname -s)" ;;
esac

case "$(uname -m)" in
    x86_64|amd64) ;;
    aarch64|arm64)
        warn "arm64: the agent compiles, but the stick's bootloader is x86_64."
        warn "The stick will not boot from an ARM machine."
        ;;
    *) fail "unsupported architecture: $(uname -m)" ;;
esac
good "Linux $(uname -m)"

if [ "$(id -u)" -eq 0 ]; then
    fail "do not run as root. The script asks for sudo when it needs it, and
compiling as root leaves files only root can delete afterwards."
fi

# --- 2. dependencies -------------------------------------------------------
step "Installing what is missing"

# The packages, and the tool each one provides. Checking the TOOL and not the
# package name means a machine that already has cmake from a snap is not told
# to install it again.
APT_PACKAGES=(
    "build-essential:g++"
    "cmake:cmake"
    "libssl-dev:openssl"
    "squashfs-tools:mksquashfs"
    "cpio:cpio"
    "dosfstools:mkfs.vfat"
    "grub-efi-amd64-bin:grub-mkstandalone"
)

missing=()
for entry in "${APT_PACKAGES[@]}"; do
    package="${entry%%:*}"
    tool="${entry##*:}"
    if ! command -v "$tool" >/dev/null 2>&1; then
        missing+=("$package")
    fi
done

if [ "${#missing[@]}" -eq 0 ]; then
    good "every build tool is already installed"
else
    info "missing: ${missing[*]}"
    if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -qq
        sudo apt-get install -y "${missing[@]}"
        good "installed"
    else
        fail "this machine has no apt-get. Install by hand: ${missing[*]}"
    fi
fi

# Docker is checked and never installed: its repository setup is a decision,
# and a second Docker on a machine is worse than none.
if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then
        good "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo ok)"
    elif sudo docker info >/dev/null 2>&1; then
        warn "docker exists but only answers with sudo."
        warn "Fix with: sudo usermod -aG docker \$USER  (then open a new shell)"
    else
        warn "docker installed but the daemon does not answer. The agent works;"
        warn "the isolated environment and the boot image do not."
    fi
else
    warn "docker not found. The agent compiles and runs; the stick does not."
    warn "To install it: https://docs.docker.com/engine/install/"
fi

# --- 3. build --------------------------------------------------------------
step "Compiling"

# cmake >= 3.20 is what the project requires; an older one fails deep inside
# with a message about a command, not about the version.
CMAKE_VERSION="$(cmake --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' || echo 0.0.0)"
if ! printf '%s\n%s\n' "3.20.0" "$CMAKE_VERSION" | sort -V -C; then
    fail "cmake $CMAKE_VERSION is too old (the project needs 3.20+)."
fi
good "cmake $CMAKE_VERSION"

if [ -f build/CMakeCache.txt ]; then
    info "existing build/ found; reconfiguring"
fi

# The build output is captured, not shown: a first-time user is installing a
# tool, not reading compiler warnings. On failure the log is what gets printed,
# because then it is the only thing worth reading.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/tmp/winnex-configure.log 2>&1 \
    || { cat /tmp/winnex-configure.log; fail "cmake configure failed (log above)"; }
if ! cmake --build build -j"$(nproc)" >/tmp/winnex-build.log 2>&1; then
    grep -E "error" /tmp/winnex-build.log | head -20
    fail "the build failed; full log at /tmp/winnex-build.log"
fi
good "built: build/winnex-code ($(du -h build/winnex-code | cut -f1))"

# The tests are cheap and they catch a broken toolchain before the install.
info "running the tests"
if ctest --test-dir build --output-on-failure >/tmp/winnex-ctest.log 2>&1; then
    good "$(grep -oE '[0-9]+% tests passed, 0 tests failed out of [0-9]+' /tmp/winnex-ctest.log | head -1 || echo 'all tests passed')"
else
    warn "some tests failed — log at /tmp/winnex-ctest.log"
    warn "the binary was built; setup continues"
fi

# --- 4. install ------------------------------------------------------------
step "Installing to $(dirname "$(command -v winnex-code 2>/dev/null || echo /usr/local/bin/x)")"

if ! sudo -n true 2>/dev/null && [ ! -t 0 ]; then
    fail "sudo needs a password and this shell has no terminal.
Run the script from an interactive terminal, or install by hand:
    sudo cmake --install $ROOT/build"
fi
sudo cmake --install build >/dev/null
if command -v winnex-code >/dev/null 2>&1; then
    good "winnex-code $(winnex-code version 2>/dev/null | awk '{print $2}') at $(command -v winnex-code)"
else
    # /usr/local/bin is in PATH on every distribution that matters, but a
    # shell that inherited a restricted PATH would not see it.
    warn "installed, but not found on this shell's PATH"
    warn "add /usr/local/bin to PATH, or use $ROOT/build/winnex-code"
fi

# --- 5. the provider and the key -------------------------------------------
#
# Asked here, once, because it is what the install cannot finish without and
# what a user forgets until the first task fails.
#
# THE PROVIDER IS PART OF IT. Storing a key without the endpoint that key
# belongs to produces a configured install that cannot reach anything —
# measured: a DeepSeek key stored against the default api.anthropic.com, and the
# first task failed with an authentication error that named no cause. A key is
# only meaningful with the endpoint it was issued for.
#
# Skipped when both are already set, and skipped without a terminal: a script
# that blocks on a prompt it cannot answer reads as a hang.
step "The provider and the API key"

# Reads one field from the stored credentials, or empty.
stored_field() {
    winnex-code key 2>/dev/null | sed -n "s/^  $1 *: *//p" | head -1
}

stored_endpoint="$(stored_field "endpoint")"
stored_model="$(stored_field "model")"
endpoint_set=0
key_set=0
case "$stored_endpoint" in
    ""|"(default)"*) endpoint_set=0 ;;
    *) endpoint_set=1 ;;
esac
if ! winnex-code key 2>/dev/null | grep -q "(not set)"; then key_set=1; fi
if [ -n "${WNNEX_API_KEY:-}" ] || [ -n "${DEEPSEEK_API_KEY:-}" ]; then key_set=1; fi
if [ -n "${WNNEX_BASE_URL:-}" ]; then endpoint_set=1; fi

if [ "$key_set" -eq 1 ] && [ "$endpoint_set" -eq 1 ]; then
    good "a provider and a key are already configured"
    info "    $(winnex-code key 2>/dev/null | grep -E 'endpoint|model' | tr -s ' ')"
elif [ ! -t 0 ]; then
    warn "no terminal to ask. Configure later with:"
    warn "    winnex-code key <your-api-key>"
    warn "    winnex-code key --endpoint <url>"
    warn "    winnex-code key --model <name>"
else
    # The list comes from providers.json, not from this script: adding a
    # provider is editing that file, and a menu duplicated in a shell script is
    # a second place to forget.
    info "Which provider is this key for?"
    winnex-code provider 2>/dev/null | sed -n '/^      [0-9]/p' | sed 's/^/  /'
    echo "      $(($(winnex-code provider 2>/dev/null | grep -cE '^      [0-9]') + 1))) other — I will type the endpoint"
    printf '    choice: '
    read -r provider_choice || provider_choice=""

    provider_count=$(winnex-code provider 2>/dev/null | grep -cE '^      [0-9]')
    endpoint=""
    default_model=""

    if [ "$provider_choice" = "$((provider_count + 1))" ]; then
        printf '    endpoint: '; read -r endpoint || endpoint=""
        printf '    model: '; read -r default_model || default_model=""
        if [ -n "$endpoint" ]; then
            winnex-code key --endpoint "$endpoint" >/dev/null 2>&1 \
                && good "endpoint: $endpoint"
            if [ -n "$default_model" ]; then
                winnex-code key --model "$default_model" >/dev/null 2>&1 \
                    && good "model: $default_model"
            fi
        fi
    elif [ -n "$provider_choice" ] && [ "$provider_choice" -ge 1 ] 2>/dev/null &&
         [ "$provider_choice" -le "$provider_count" ] 2>/dev/null; then
        # The id comes from the menu itself, which prints it in brackets. Nothing
        # here maps a display name to an id: that table would go stale the first
        # time the providers file renamed one.
        provider_id=$(winnex-code provider 2>/dev/null | sed -n "/^      ${provider_choice})/p" |
                      sed -E 's/.*\[([a-z0-9_-]+)\].*/\1/')
        if [ -z "$provider_id" ]; then
            warn "could not read the id for choice $provider_choice"
        elif winnex-code key --provider "$provider_id" >/tmp/winnex-provider.log 2>&1; then
            good "$(grep -E 'endpoint  :' /tmp/winnex-provider.log | tr -s ' ' | sed 's/^ //')"
            model_line=$(grep -E 'model     :' /tmp/winnex-provider.log | tr -s ' ' | sed 's/^ //')
            [ -n "$model_line" ] && good "$model_line"
        else
            warn "could not apply \"$provider_id\":"
            sed 's/^/      /' /tmp/winnex-provider.log | head -4
        fi
    else
        warn "no choice made; configure later with: winnex-code key --provider <id>"
    fi

    if [ "$key_set" -eq 1 ]; then
        good "a key is already stored; keeping it"
    else
        printf '    api key: '
        # -s: the key is not echoed, so it does not end up in a scrollback or on
        # a screen someone is sharing.
        read -rs key_value || key_value=""
        printf '\n'
        if [ -n "$key_value" ]; then
            winnex-code key "$key_value" >/dev/null 2>&1 \
                && good "key stored (mode 0600, in ~/.config/winnex-code/credentials)" \
                || warn "could not store the key; set it later with: winnex-code key <api-key>"
            key_value=""
        else
            warn "skipped. Set it later with: winnex-code key <your-api-key>"
        fi
    fi
fi

# A credential without an endpoint is the failure this step exists to prevent,
# so it is reported rather than left for the first task to discover.
if ! winnex-code key 2>/dev/null | grep -q "(not set)" &&
   winnex-code key 2>/dev/null | grep -q "endpoint  : (default)"; then
    warn "a key is stored against the DEFAULT endpoint."
    warn "If that key was not issued by api.anthropic.com, the first task will fail."
    warn "Fix it with:  winnex-code key --endpoint <url>"
fi

# --- 6. verify -------------------------------------------------------------
step "Verifying"

if "$ROOT/build/winnex-code" commands >/dev/null 2>&1; then
    good "the binary answers"
else
    fail "the binary was installed but does not answer 'commands'"
fi

# TWO images, and they are not interchangeable:
#
#   winnex-code-cpp:xy   what `mode: container` runs the agent inside. Small,
#                        built from docker/Dockerfile.
#   winnex-min           what the USB stick carries. Alpine + Xorg + the agent.
#
# The first is what `winnex-code` needs to start in container mode; the second
# is only needed when writing a stick. Measured: a machine that ran setup and
# then `winnex-code` failed with "Unable to find image 'winnex-code-cpp:xy'",
# because setup only built the boot image.
if docker info >/dev/null 2>&1; then
    if docker image inspect winnex-code-cpp:xy >/dev/null 2>&1; then
        good "agent image already built (winnex-code-cpp:xy)"
    else
        # Silent is what makes it look hung: a cold build compiles the whole
        # project inside the container, which is minutes on a laptop with no
        # output at all. Progress is shown, and the log is kept for the failure.
        info "building the agent image (winnex-code-cpp:xy) — a first build compiles"
        info "the project inside the container; this takes minutes and prints below"
        if docker build -f docker/Dockerfile -t winnex-code-cpp:xy . 2>&1 |
               tee /tmp/winnex-agent-image.log |
               grep -E "^#[0-9]+ \[|^#[0-9]+ (DONE|ERROR)|^Step " |
               tail -n 40; then
            good "agent image ready"
        else
            warn "the agent image failed; full log at /tmp/winnex-agent-image.log"
            warn "without it, run with --permission-mode default to work on the host"
        fi
    fi

    if docker image inspect winnex-min >/dev/null 2>&1; then
        good "boot image already built (winnex-min)"
    else
        info "building the boot image (winnex-min, ~876 MB, takes a few minutes)"
        if docker build -f boot/Dockerfile.minimal -t winnex-min . 2>&1 |
               tee /tmp/winnex-boot-image.log |
               grep -E "^#[0-9]+ \[|^#[0-9]+ (DONE|ERROR)|^Step " |
               tail -n 40; then
            good "boot image ready"
        else
            warn "the boot image failed; full log at /tmp/winnex-boot-image.log"
            warn "the agent works without it — only the stick does not"
        fi
    fi
else
    warn "docker does not answer; skipping both images"
fi

# --- what now --------------------------------------------------------------
step "Done"

cat <<EOF

    ${BOLD}The agent${OFF}
      winnex-code key <your-api-key>   ${DIM}store the key once (any provider)${OFF}
      winnex-code key                  ${DIM}what is set, key masked${OFF}
      winnex-code                      ${DIM}interactive interface${OFF}
      winnex-code "write a README"     ${DIM}one task${OFF}
      winnex-code commands             ${DIM}everything that exists${OFF}

    ${BOLD}The stick${OFF}
      winnex-code stick list
      winnex-code stick build --size 6000      ${DIM}(no root)${OFF}
      sudo winnex-code stick write --device /dev/sdX   ${DIM}(needs root)${OFF}

EOF

# A key stored by a previous run counts as configured; only when neither the
# file nor the environment has one is the reminder worth printing.

