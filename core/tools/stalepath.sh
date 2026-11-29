#!/usr/bin/env bash
# Caminhos absolutos de outra maquina, em INSTRUCAO VIVA.
#
# MEDIDO 2026-11-25: `README.md` e `docs/mds/README.md` mandavam
#   pip install "/home/wnnx_user/zenodo/winnex-code-cpp/python[tui]"
# — caminho absoluto de outro endereco da arvore, dentro do comando de
# instalacao. Quem seguisse o README pedia um diretorio que nao existe.
#
# ── O QUE ESTE SCRIPT NAO ACUSA ────────────────────────────────────────────
#
# Registro historico. `analises/` e `DEPENDENCIAS.md` citam o caminho antigo de
# proposito: sao o laudo de uma migracao, com data, e o caminho morto E' o
# assunto. Reescrever esses arquivos apagaria a prova. A distincao e' entre
# "faca isto" (vivo) e "isto aconteceu" (datado) — e ela e' o arquivo, nao a
# regex.
#
# ── EXCECOES DECLARADAS, NAO DESCOBERTAS ───────────────────────────────────
#
#   analises/     laudo datado: o caminho morto e' o assunto
#   DEPENDENCIAS.md  inventario do que a arvore ANTIGA tinha
#
# Qualquer outro arquivo que cite o caminho antigo e' instrucao quebrada.
set -u
cd "$(dirname "$0")/.." || exit 1

antigo="zenodo/winnex-code-cpp"
n=0
while IFS= read -r linha; do
  case "$linha" in
    ./analises/*|*DEPENDENCIAS.md:*) continue ;;  # excecoes declaradas acima
  esac
  echo "OBSOLETO: $linha"
  n=$((n + 1))
done < <(grep -rn "$antigo" --include='*.md' . 2>/dev/null \
         | grep -v '/build/\|/third_party/\|/.git/\|/.claude/')

echo "$n instrucao(oes) com caminho obsoleto"
[ "$n" -eq 0 ] || exit 1
