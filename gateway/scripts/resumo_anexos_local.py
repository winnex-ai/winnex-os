"""Resumo dos anexos da sessão local, na mesma ordem e com as mesmas regras
de `WINNEX_ENGINE --resumo-anexos` (anexos.hpp): ordem análise desc,
resposta desc, nome asc; frações de um todo; `medidas == 0` => "—" (não 0%).

Uso: python3 scripts/resumo_anexos_local.py [dir da sessão, default .anexos]
Serve só para inspecionar à mão quando o binário do motor não está instalado.
"""
import json
import sys
from pathlib import Path

base = Path(sys.argv[1] if len(sys.argv) > 1 else ".anexos")
registro = base / "anexos.jsonl"
if not registro.is_file():
    sys.exit(f"sem {registro}")

docs = [json.loads(l) for l in registro.read_text().splitlines() if l.strip()]
docs.sort(key=lambda a: (-(a.get("contribuicao_analise") or 0.0),
                         -(a.get("contribuicao_resposta") or 0.0),
                         a.get("nome", "")))


def frac(a, campo, medidas):
    return None if not a.get(medidas) else a.get(campo)


print(f"{'nome':<14}{'tipo':<11}{'bytes':>6} {'análise':>8}{'resposta':>9}"
      f"{'força_a':>8}{'força_r':>8}  med a/r  cit")
for a in docs:
    fa, fr = frac(a, "contribuicao_analise", "medidas_analise"), \
        frac(a, "contribuicao_resposta", "medidas_resposta")
    txt_a = "—" if fa is None else f"{fa:.0%}"
    txt_r = "—" if fr is None else f"{fr:.0%}"
    print(f"{a.get('nome', ''):<14}{a.get('media_type', ''):<11}"
          f"{a.get('bytes', 0):>6} {txt_a:>8}{txt_r:>9}"
          f"{a.get('forca_analise', 0.0):>8.2f}{a.get('forca_resposta', 0.0):>8.2f}"
          f"  {a.get('medidas_analise', 0)}/{a.get('medidas_resposta', 0)}"
          f"     {a.get('citacoes', 0)}")

soma_a = sum(a.get("contribuicao_analise") or 0.0 for a in docs)
soma_r = sum(a.get("contribuicao_resposta") or 0.0 for a in docs)
print(f"\nsoma frações: análise {soma_a:.3f}  resposta {soma_r:.3f}"
      f"  | documentos: {len(docs)}")
