#!/usr/bin/env bash
# Encontra links markdown relativos cujo alvo nao existe.
#
# POR QUE ESTE ARQUIVO EXISTE: `README.md` tinha dois defeitos que ninguem via —
# um caminho absoluto de outra maquina (um caminho absoluto de outra árvore) e um link
# para `boot/COMO-GRAVAR.md`, que nao existe. Um link quebrado nao quebra build
# nem teste; ele quebra quem tenta seguir as instrucoes.
#
# A regex e' o jeito certo AQUI e nao viola o §23: ela nao interpreta
# linguagem, ela extrai `](alvo)` de um arquivo de texto. O §23 proibe regex
# para decidir CONTEUDO do documento.
set -u
cd "$(dirname "$0")/.." || exit 1
falhas=0
while IFS= read -r f; do
  while IFS= read -r t; do
    case "$t" in
      http*|mailto:*|'#'*|*\[*|*\]*) continue ;;  # externo, ancora, extra de pip
    esac
    alvo="${t%%#*}"                               # tira a ancora
    [ -z "$alvo" ] && continue
    if [ ! -e "$(dirname "$f")/$alvo" ]; then
      echo "QUEBRADO: $f -> $t"
      falhas=$((falhas + 1))
    fi
  done < <(grep -oE '\]\([^)]+\)' "$f" 2>/dev/null | sed 's/^](//; s/)$//')
done < <(find . -name '*.md' -type f -not -path './build/*' -not -path './.git/*' -not -path './third_party/*' -not -path './.claude/*')
echo "$falhas link(s) quebrado(s)"
[ "$falhas" -eq 0 ] || exit 1
