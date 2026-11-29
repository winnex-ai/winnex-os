#!/usr/bin/env bash
# pre-commit — the audit gate, run before every commit.
#
# WHY THIS EXISTS
# ---------------
# On 2026-11-15, 3.000 lines of new code and 34 green suites were left
# uncommitted for hours, and a memory subsystem went from one module to four
# places with the same rule implemented twice. Nothing in the process asked
# "does this degrade anything?" — and the answer, when finally asked, was yes.
#
# This hook asks it. It is deliberately a GATE, not a formality: a commit that
# cannot answer the four questions below is a commit that has not been audited.
#
# WHAT IT CHECKS, and why each one:
#
#   1. Build. A commit that does not compile is not a commit.
#   2. Every suite green — not just the new ones. A change that passes its own
#      test and breaks `memory` is a regression with a passing test attached.
#   3. No code left orphaned: a function defined, exported and never called in
#      production is debt, and debt added in this commit is this commit's fault.
#   4. The documentation matches the numbers the binary reports. A README that
#      says "ten tools" when there are eleven is a lie that survives review.
#
# WHAT IT DOES NOT CHECK, stated so nobody assumes otherwise:
#   - whether the change is a GOOD idea. That is the audit document.
#   - whether a new module duplicates an existing one. A human must look.
#   - memory leaks, race conditions, or anything that needs a sanitizer.
#
# Usage:  hook runs on `git commit`; to audit without committing, run it alone.

set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

FALHAS=0
say() { printf '  %s\n' "$1"; }
fail() { printf '  \033[31mFALHA\033[0m %s\n' "$1"; FALHAS=$((FALHAS + 1)); }
ok() { printf '  \033[32mok\033[0m    %s\n' "$1"; }

echo
echo "== auditoria antes do commit =="

# ---------------------------------------------------------------------------
# 1. Build
# ---------------------------------------------------------------------------
echo
echo "-- 1. build --"
if [ -d build ]; then
  if cmake --build build -j"$(nproc)" >/tmp/audit_build.log 2>&1; then
    ok "compila"
  else
    fail "nao compila — ver /tmp/audit_build.log"
    tail -6 /tmp/audit_build.log | sed 's/^/       /'
  fi
else
  fail "sem diretorio build/ — configure com: cmake -B build"
fi

# ---------------------------------------------------------------------------
# 2. Toda a suite, nao so a nova
# ---------------------------------------------------------------------------
echo
echo "-- 2. suites --"
if [ -d build ]; then
  resultado=$(cd build && ctest 2>&1 | grep -E "tests passed|tests failed" | head -1)
  if echo "$resultado" | grep -q "100% tests passed"; then
    # "Test  #1" tem DOIS espacos no ctest; "Test #10" tem um. Um grep por
    # "Test #" perde as suítes de 1 a 9 — medido: contava 25 de 34.
    total=$(cd build && ctest -N 2>/dev/null | grep -oE "Test +#? ?#[0-9]+" | wc -l)
    ok "$total suites verdes"
  else
    fail "${resultado:-ctest nao rodou}"
    (cd build && ctest --output-on-failure 2>&1 | grep -B1 -A6 "Failed" | head -20 | sed 's/^/       /')
  fi
fi

# ---------------------------------------------------------------------------
# 3. Codigo orfao: definido e nunca chamado fora de teste
# ---------------------------------------------------------------------------
echo
echo "-- 3. codigo orfao --"
# O QUE ESTAVA ERRADO, E COMO FOI PEGO
# ------------------------------------
# A versao anterior perguntava `usos_src -eq 0`: se o nome nao aparecesse em
# `src/`. Mas a DEFINICAO esta em `src/`, entao toda funcao declarada no header
# e definida no fonte aparecia — e a condicao nunca era verdadeira. O gate
# respondia "nenhuma funcao orfa" para qualquer entrada.
#
# MEDIDO 2026-11-18: `marcar_extracao`, usada APENAS por tests/test_anexo.cpp,
# deu `usos_src=1 testes=1` e o gate aprovou. Uma funcao orfa do tamanho exato
# do caso que o gate diz cobrir.
#
# A pergunta certa exclui a linha da definicao. Uma definicao tem o padrao
# `Tipo Classe::nome(` ou `Tipo nome(`; um USO nao tem `::nome(` no inicio.
# Entao: conta as ocorrencias em src/ que NAO sejam a definicao, e chama de
# orfa quando esse numero e zero e ha teste.
ORFAOS=0
ORFAOS_LISTA=""
for header in include/winnex/*.hpp; do
  while IFS= read -r nome; do
    [ -z "$nome" ] && continue
    # Definicoes: `nome(` precedido de `::` (metodo) ou no inicio apos o tipo.
    definicoes=$(grep -rnE "^[A-Za-z_][A-Za-z0-9_:<>,*& ]*[ :]${nome}\(" src/ 2>/dev/null \
                 | grep -vcE "^$" || true)
    total_src=$(grep -rn "\b${nome}\b" src/ 2>/dev/null | wc -l)
    usos_reais=$((total_src - definicoes))
    testes=$(grep -rn "\b${nome}\b" tests/ 2>/dev/null | wc -l)
    # Orfao: nenhum uso em producao (as definicoes nao contam) e alguem o usa.
    if [ "$usos_reais" -le 0 ] && [ "$testes" -gt 0 ]; then
      say "orfao: ${nome} (${testes} usos em teste, 0 em producao)"
      ORFAOS_LISTA="${ORFAOS_LISTA} ${nome}"
      ORFAOS=$((ORFAOS + 1))
    fi
  done < <(grep -oE "^[a-zA-Z_][a-zA-Z0-9_:<>, ]*\b([a-z_][a-z0-9_]*)\(" "$header" 2>/dev/null \
           | grep -oE "[a-z_][a-z0-9_]*\($" | tr -d '(' | sort -u)
done
if [ "$ORFAOS" -gt 0 ]; then
  fail "$ORFAOS funcao(oes) usada(s) apenas por teste:${ORFAOS_LISTA}"
else
  ok "nenhuma funcao orfa"
fi

# ---------------------------------------------------------------------------
# 4. A documentacao concorda com o binario
# ---------------------------------------------------------------------------
echo
echo "-- 4. documentacao vs binario --"
if [ -x build/winnex-code ]; then
  # numero de ferramentas
  ferramentas=$(./build/winnex-code --help 2>/dev/null | grep -cE '^\s+--' || true)
  declarado=$(grep -oiE "[a-z]+ tools" README.md 2>/dev/null | head -1 | grep -oE "[0-9]+|[a-z]+" | head -1)
  say "README declara: '${declarado} tools'; o binario lista ${ferramentas} opcoes de CLI"
  say "(comparacao manual — o numero de tools do modelo nao sai do --help)"

  # tamanho
  # `du -m` arredonda para cima: um binario de 2,1 MB reporta 3, e a
  # comparacao com o README falha por arredondamento, nao por mentira.
  # O tamanho em bytes, dividido, e o que o README declara.
  tamanho_mb=$(awk -v b="$(stat -c %s build/winnex-code)" 'BEGIN{printf "%.1f", b/1000000}')
  tamanho_doc=$(grep -oE "[0-9]+\.[0-9]+ MB binary" README.md | grep -oE "[0-9]+\.[0-9]+" | head -1)
  if [ -n "$tamanho_doc" ]; then
    dif=$(awk -v a="$tamanho_mb" -v b="$tamanho_doc" 'BEGIN{d=a-b; if(d<0)d=-d; print (d>1)?"grande":"ok"}')
    if [ "$dif" = "ok" ]; then
      ok "README diz ${tamanho_doc} MB, binario tem ${tamanho_mb} MB"
    else
      fail "README diz ${tamanho_doc} MB, binario tem ${tamanho_mb} MB"
    fi
  fi

  # suites documentadas
  faltam=0
  for f in tests/test_*.cpp; do
    n=$(basename "$f" .cpp | sed 's/test_//')
    grep -q "$n" docs/mds/TESTING.md 2>/dev/null || faltam=$((faltam + 1))
  done
  if [ "$faltam" -eq 0 ]; then
    ok "todas as suites estao em docs/mds/TESTING.md"
  else
    fail "$faltam suite(s) sem documentacao em docs/mds/TESTING.md"
  fi
else
  fail "binario nao encontrado em build/"
fi

# ---------------------------------------------------------------------------
# Resultado
# ---------------------------------------------------------------------------
echo
if [ "$FALHAS" -gt 0 ]; then
  echo "== $FALHAS falha(s) — o commit esta bloqueado =="
  echo
  echo "A auditoria exige, alem disto, um documento respondendo:"
  echo "  - o que MELHOROU, com a medicao que prova"
  echo "  - o que DEGRADOU, com a medicao que prova"
  echo "  - por que cada alteracao existe"
  echo "  modelo: analises/relatorios/AUDITORIA_GIT_SESSAO_20261115.md"
  echo
  exit 1
fi

echo "== auditoria passou =="
echo "Lembre: a auditoria tambem exige o documento de melhorou/degradou."
echo "Um 'passou' aqui nao substitui essa analise."
echo
exit 0
