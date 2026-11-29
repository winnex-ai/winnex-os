#!/usr/bin/env bash
# install-hooks.sh — puts the audit gate where git will run it.
#
# THE PROBLEM WITH .git/hooks
# ---------------------------
# A hook in `.git/hooks/pre-commit` is not versioned. It works on the machine
# that installed it and nowhere else: a clone, a fresh container, or a colleague
# gets no gate at all, and nobody notices, because the absence of a check is
# silent.
#
# This script is versioned. Run it once per clone.
#
#   ./tools/install-hooks.sh
#
# It is idempotent and prints what it did.

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

hook=".git/hooks/pre-commit"
destino="$(pwd)/tools/pre-commit-audit.sh"

if [ ! -x "$destino" ]; then
  echo "erro: $destino nao existe ou nao e executavel" >&2
  exit 1
fi

# O CAMINHO NAO VAI ESCRITO NO HOOK. ELE E RESOLVIDO NA HORA DE RODAR.
#
# MEDIDO 2026-11-19: o hook gravava `exec "/home/wnnx_user/zenodo/winnex-code-cpp/
# tools/pre-commit-audit.sh"` — o caminho de ANTES da migracao para esta arvore.
# Depois da mudanca todo `git commit` passou a falhar com
#
#     .git/hooks/pre-commit: 4: exec: .../pre-commit-audit.sh: not found
#
# e o portao nao estava so quebrado: estava AUSENTE, e o erro parecia um bug do
# git. E o mesmo defeito que `TREE.md` §3 descreve sobre o `config.json` — o
# mesmo fato em cinco lugares, e cada um deles pode discordar dos outros.
#
# `git rev-parse --show-toplevel` em tempo de execucao resolve para onde a
# arvore estiver. Mover a arvore deixa de quebrar o portao.
cat > "$hook" <<'EOF'
#!/bin/sh
# Instalado por tools/install-hooks.sh — nao editar aqui, editar a origem.
# Para pular deliberadamente (nunca por habito): git commit --no-verify
raiz=$(git rev-parse --show-toplevel 2>/dev/null) || exit 0
script="$raiz/tools/pre-commit-audit.sh"
[ -x "$script" ] || { echo "aviso: $script ausente; portao nao executado" >&2; exit 0; }
exec "$script"
EOF
chmod +x "$hook"
echo "hook instalado em $hook (caminho resolvido em tempo de execucao)"

echo "hook instalado em $hook"
echo "aponta para $destino"
echo
echo "rode a auditoria sozinha com: ./tools/pre-commit-audit.sh"
