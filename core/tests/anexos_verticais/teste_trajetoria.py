"""Teste de trajetória da relevância — o documento ganha e perde peso?

O QUE ESTE TESTE RESPONDE
-------------------------
O produto promete: "o visitante vê como o documento perdeu relevância ao longo
da conversa". A promessa é verificável sem chamar o modelo: a `forca_analise`
é o cosseno exato entre a PERGUNTA e o DOCUMENTO, e ele pode ser calculado
para qualquer pergunta.

Aqui: documentos fixos, uma sequência de perguntas que se afasta deles, e a
força medida a cada passo. O que se quer ver é a CURVA.

  • Se a força cai quando o assunto muda  → a medida funciona.
  • Se ela fica parada em 1,00            → está medindo a si mesma (bug
                                             clássico: normalizar por si).
  • Se ela salta para o documento errado  → o corpus de comparação está errado.

Uso:
    python3 teste_trajetoria.py <pasta-de-documentos> [--topico N]

Sem dependência de motor, modelo ou gateway: usa o mesmo encoder que o
serviço usa, com o mesmo `normalize_embeddings=True`.
"""

import json
import subprocess
import sys
from pathlib import Path

# O CAMINHO DO ENCODER, CONFIGURÁVEL.
#
# Ele mora no gateway, que fica fora deste repositório. Fixar
# `/home/<usuario>/...` funcionaria nesta máquina e em nenhum clone — o mesmo
# defeito que o `start-demo.sh` já documenta. `WNNEX_EMBEDDER_PATH` manda; o
# palpite ao lado é só o da máquina de quem escreveu.
import os as _os
# O PISO DE ASSUNTO, NA MESMA CONSTANTE QUE O MOTOR USA.
#
# Estava escrito 0,32 no veredito deste script; o valor real é 0,399
# (`kPisoDeAssunto`, include/winnex/anexos.hpp). Um número copiado à mão num
# teste diverge do produto e o teste passa a aprovar o que o produto recusa.
# Se o header não estiver ao alcance, o palpite é dito como palpite.
def _piso_de_assunto() -> float:
    header = (Path(__file__).resolve().parents[2]
              / "include" / "winnex" / "anexos.hpp")
    try:
        for linha in header.read_text(encoding="utf-8").splitlines():
            if "kPisoDeAssunto" in linha and "=" in linha:
                return float(linha.split("=")[1].strip().rstrip(";"))
    except OSError:
        pass
    return 0.399       # o valor medido; ver anexos.hpp

PISO_DE_ASSUNTO = _piso_de_assunto()

ENCODER = _os.getenv("WNNEX_EMBEDDER_PATH", str(
    Path.home() / "winnex-ai-gateway" / "embed_vetores.py"))


def vetores(textos: list[str]) -> list[list[float]]:
    """Os vetores de uma lista de textos, pelo encoder do serviço.

    O encoder é chamado em `--embed-stdin` — o mesmo protocolo do gateway
    quando o servidor vivo não está disponível. Isso mantém o teste medindo o
    MESMO número que o produto mostra; um `sentence-transformers` chamado
    direto aqui poderia divergir na normalização.
    """
    proc = subprocess.run(
        [sys.executable, ENCODER, "--embed-stdin"],
        input=json.dumps({"textos": textos}),
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        raise SystemExit(f"encoder falhou: {proc.stderr[-300:]}")
    saida = json.loads(proc.stdout)
    if not saida.get("ok"):
        raise SystemExit(f"encoder recusou: {saida.get('erro')}")
    return saida["vetores"]


def cosseno(a: list[float], b: list[float]) -> float:
    """Cosseno exato, como o Madhava calcula. Os vetores já vêm normalizados."""
    return sum(x * y for x, y in zip(a, b))


def carregar(pasta: Path) -> dict[str, str]:
    docs = {}
    for arq in sorted(pasta.glob("*")):
        if arq.is_file() and arq.suffix.lower() in (".txt", ".md"):
            docs[arq.name] = arq.read_text(encoding="utf-8", errors="replace")
    return docs


def medir(pasta: Path, perguntas: list[tuple[str, str]]) -> list[dict]:
    """A força de cada documento para cada pergunta, na ordem dada."""
    docs = carregar(pasta)
    if not docs:
        raise SystemExit(f"nenhum .txt em {pasta}")
    nomes = list(docs)
    vdocs = vetores([docs[n] for n in nomes])

    turnos = []
    for rotulo, pergunta in perguntas:
        vp = vetores([pergunta])[0]
        forcas = {n: cosseno(vp, vd) for n, vd in zip(nomes, vdocs)}
        # As duas medidas do produto, calculadas do mesmo jeito que ele faz:
        total = sum(f for f in forcas.values() if f > 0)
        fracoes = {n: (f / total if f > 0 and total > 0 else 0.0)
                   for n, f in forcas.items()}
        melhor = max(forcas, key=forcas.get)
        turnos.append({
            "rotulo": rotulo,
            "pergunta": pergunta,
            "forcas": forcas,
            "fracoes": fracoes,
            "melhor": melhor,
            "forca_melhor": forcas[melhor],
            # A medida que separa "este documento ainda importa" de "nada
            # importa": se o MELHOR cosseno está baixo, a pergunta saiu do
            # assunto e nenhuma fração deve ser levada a sério.
            "forca_maxima": max(forcas.values()),
        })
    return turnos


def imprimir(pasta: Path, turnos: list[dict]) -> None:
    nomes = list(turnos[0]["forcas"])
    largura = max(len(n) for n in nomes) + 1
    print(f"\n=== {pasta.name} ===")
    print("documentos: " + ", ".join(nomes))
    print()
    cab = "turno".ljust(6) + "".join(n[:largura-1].rjust(largura) for n in nomes)
    print(cab + "   max   veredito")
    for i, t in enumerate(turnos, 1):
        linha = str(i).ljust(6)
        for n in nomes:
            linha += f"{t['forcas'][n]:>{largura}.3f}"
        # O veredito é o que o visitante precisa ver: qual documento está no
        # assunto, e se ALGUM está.
        if t["forca_maxima"] < PISO_DE_ASSUNTO:
            veredito = f"FORA DO ASSUNTO (nenhum passa de {PISO_DE_ASSUNTO})"
        else:
            veredito = f"{t['melhor']} lidera"
        print(linha + f"  {t['forca_maxima']:.3f}  {veredito}")
        print("      pergunta: " + t["pergunta"][:78])


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    pasta = Path(sys.argv[1])
    cenarios = {
        "hospital": [
            ("no assunto", "o nódulo pulmonar de 9mm precisa de controle?"),
            ("no assunto", "qual o intervalo de acompanhamento do nódulo?"),
            ("afasta", "quais são os critérios de SRIS para sepse?"),
            ("afasta mais", "qual o alvo de lactato na ressuscitação?"),
            ("longe", "qual a multa por rescisão antecipada do contrato de locação?"),
            ("longe", "quanto é a carga acidental de escritório em kN/m2?"),
        ],
        "engenharia": [
            ("no assunto", "qual a abertura da fissura no pilar P12?"),
            ("no assunto", "o recalque diferencial causou a trinca?"),
            ("afasta", "qual o fck do concreto dos pilares?"),
            ("afasta mais", "quais normas NBR foram adotadas?"),
            ("longe", "qual o prazo do contrato de locação?"),
            ("longe", "quais critérios de sepse devo aplicar?"),
        ],
        "advocacia": [
            ("no assunto", "qual a multa se o locatário rescindir antes?"),
            ("no assunto", "de quanto é o prazo do contrato?"),
            ("afasta", "como devolver o imóvel na vistoria?"),
            ("afasta mais", "qual índice reajusta o aluguel?"),
            ("longe", "qual o fck do concreto estrutural?"),
            ("longe", "qual o tamanho do nódulo pulmonar?"),
        ],
    }
    perguntas = cenarios.get(pasta.name)
    if not perguntas:
        raise SystemExit(f"sem cenário para {pasta.name}; "
                         f"conhecidos: {', '.join(cenarios)}")
    turnos = medir(pasta, perguntas)
    imprimir(pasta, turnos)
    # A CURVA: quanto a força do documento líder caiu do pico até o fim?
    pico = max(t["forca_maxima"] for t in turnos)
    fim = turnos[-1]["forca_maxima"]
    queda = (1 - fim / pico) * 100 if pico else 0
    print(f"\n  pico {pico:.3f} -> fim {fim:.3f}  (queda de {queda:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
