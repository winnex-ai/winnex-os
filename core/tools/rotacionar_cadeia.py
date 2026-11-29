#!/usr/bin/env python3
"""rotacionar_cadeia.py — arquiva a cadeia WORM quebrada e abre uma nova verificável.

O QUE ESTE ARQUIVO FAZ, E POR QUE ELE EXISTE
===========================================
MEDIDO 2026-11-24, sobre `~/.winnex-agent/worm`:

    2.419 blocos em 5 arquivos diários
    3 pontos de fork: seq 1031 -> {6d4c1eaf, 51d7d389}
                      seq 1063 -> {dfad7ab0, e9ed9b5c}
                      seq 1109 -> {afbb6f81, 2bc8e5ea}
    4 pontas: seq 1035, 1063, 1112, 2409 — todas com raiz no seq 1
    `Worm::verify()` -> false, no bloco 1032

São três corridas de escrita ANTES do `flock` (corrigido em 18/11). Os dois
ramos de cada fork têm a mesma sequência, então não há como escolher "o" ramo
pelo conteúdo — só pela profundidade. A cadeia canônica (a mais funda) termina
no seq 2409.

A DECISÃO QUE ESTE ARQUIVO TOMA, E A ALTERNATIVA QUE RECUSA
-----------------------------------------------------------
A alternativa é fazer o `verify()` entender grafos e validar uma rotação em
vigor. Foi recusada por um motivo medido: `core/tools/checklist.py:359`
reimplementa a regra de verificação em Python porque não havia comando, e
carrega a nota de que "o dia em que elas divergirem é o dia em que uma das duas
está errada". Rotação em vigor criaria uma TERCEIRA regra para divergir.

Arquivar não cria nenhuma. A cadeia antiga sai do `base_` (o `daily_files()`
varre o diretório recursivamente, então "arquivar dentro" não arquivaria nada),
e a nova começa vazia — `verify()` já devolve `true` para ela sem uma linha de
mudança no C++.

O QUE FICA EM DISCO
-------------------
    ~/.winnex-agent/worm/                     a cadeia NOVA, começando no genesis
    ~/.winnex-agent/worm/2026/11/24/          primeiro bloco diário
    ~/.winnex-agent/arquivo-2026-11-<data>/   a cadeia antiga, intacta, fora do base_
    ~/.winnex-agent/worm-anchors.jsonl        a âncora externa (append-only)

O bloco de rotação é o `seq 1` da cadeia nova, `kind="rotation"`. O
`prev_hash` dele é vazio (é o genesis), e o `payload` commitа:

    reason          por que a cadeia anterior foi encerrada
    from_base       onde o arquivo está
    from_canonical  o hash da ponta canônica (a mais funda)
    from_blocks     quantos blocos a cadeia antiga tinha
    from_tips       TODAS as quatro pontas, não só a promovida
    from_verify     o diagnóstico do `verify()` sobre a cadeia antiga
    anchor          onde a âncora externa foi gravada

`from_tips` com as quatro pontas é o ponto que uma primeira versão deste
desenho errava: commitar só a canônica faria o documento mentir por omissão
sobre as outras três.

A ÂNCORA EXTERNA, E POR QUE ELA NÃO É DECORAÇÃO
-----------------------------------------------
Se o único lugar onde `b7a5c642` aparece é dentro do bloco que ele ancora, a
âncora não ancora nada: quem reescrevesse a cadeia reescreveria os dois. A
âncora é um segundo meio — `~/.winnex-agent/worm-anchors.jsonl`, fora do
`base_`, append-only — e o `checklist.py` a confere contra o `seq 1` da cadeia
viva. Ainda é o mesmo disco; ela eleva o custo de reescrita de "editar um
arquivo" para "editar dois, em diretórios diferentes". Não é imutabilidade —
é o que este projeto tem, e o `NaoProva` abaixo diz o resto.

A ASSINATURA
------------
O corpo hasheado continua sendo `{seq, kind, payload, prev_hash, timestamp}`
(`worm.cpp:160`). A assinatura NÃO entra nele: o header do Madhava
(`winnex_madhava.hpp:300`) já estabelece que a chave fica FORA do binário C++,
e o `verify()` não deve precisar dela para verificar a cadeia.

Por isso a assinatura é um SEGUNDO registro, `kind="rotation_signature"`,
cujo payload carrega `{rotation_hash, alg, pubkey, sig}`. A cadeia verifica
sem a chave; quem tem a privada assina por cima.

Se não houver chave, a rotação roda SEM assinatura e DIZ isso (`assinado` =
false no relatório). Inventar uma chave aqui seria pior: um certificado
assinado por uma chave gerada no mesmo comando que o emite não prova nada
sobre quem o emitiu.

USO
---
    rotacionar_cadeia.py --dry-run     mostra o que faria (padrão)
    rotacionar_cadeia.py --aplicar     move, cria o genesis, ancora, assina
    rotacionar_cadeia.py --aplicar --reason "texto"

O `--dry-run` é o padrão porque mover uma cadeia de auditoria é irreversível.

BSL 1.1 | pay@winnex.ai
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HOME = Path.home()
BASE = HOME / ".winnex-agent" / "worm"
ANCORAS = HOME / ".winnex-agent" / "worm-anchors.jsonl"


# ---------------------------------------------------------------------------
# A leitura da cadeia — a MESMA regra do `Worm::verify()`
# ---------------------------------------------------------------------------
#
# Reimplementada aqui de propósito NESTE arquivo, e só nele: é uma ferramenta de
# manutenção, roda uma vez na vida da instalação, e depende de o binário poder
# estar quebrado (é justamente o que ela conserta). O `checklist.py` deixou de
# ter a sua cópia e passou a chamar `--auditar`, que é o dono da regra.
def _blocos(base: Path) -> list[dict]:
    saida = []
    if not base.exists():
        return saida
    for arquivo in sorted(base.rglob("records.jsonl")):
        for linha in arquivo.read_text(encoding="utf-8", errors="replace").splitlines():
            linha = linha.strip()
            if not linha:
                continue
            try:
                saida.append(json.loads(linha))
            except json.JSONDecodeError:
                saida.append({"__ilegivel__": linha[:80]})
    return saida


def _verifica(blocos: list[dict], ignora: set[int] | None = None) -> tuple[bool, str]:
    """Replay linear: prev_hash e seq, exatamente como `worm.cpp:207`."""
    ignora = ignora or set()
    anterior = ""
    esperado = 1
    vistos = 0
    for i, b in enumerate(blocos):
        if i in ignora:
            continue
        vistos += 1
        if "__ilegivel__" in b:
            return False, f"bloco {vistos} não é JSON"
        prev = b.get("prev_hash") or ""
        if prev != anterior:
            return False, (f"bloco {vistos} (seq {b.get('seq')}) não liga: prev é "
                           f"{prev[:16] or '(vazio)'}, esperado {anterior[:16] or '(vazio)'}")
        if b.get("seq") != esperado:
            return False, (f"bloco {vistos} tem seq {b.get('seq')}, esperado {esperado}")
        anterior = b.get("block_hash") or ""
        esperado += 1
    return True, f"cadeia intacta: {vistos} blocos"


def _analisa(blocos: list[dict]) -> dict:
    """As pontas e os forks. É a informação que o bloco de rotação commita."""
    por_hash = {b.get("block_hash"): b for b in blocos if b.get("block_hash")}
    filhos: dict[str, list[dict]] = {}
    for b in blocos:
        filhos.setdefault(b.get("prev_hash") or "", []).append(b)

    citados = {b.get("prev_hash") for b in blocos if b.get("prev_hash")}
    pontas = [b for b in blocos if b.get("block_hash") not in citados]

    forks = []
    for prev, fs in filhos.items():
        if len(fs) > 1:
            forks.append({
                "prev": prev,
                "filhos": [{"seq": f.get("seq"), "hash": f.get("block_hash")} for f in fs],
            })

    # A canônica é a ponta MAIS FUNDA. Não é uma escolha semântica: os dois
    # ramos de cada fork têm a mesma seq, então o conteúdo não distingue;
    # a profundidade distingue, e é o único critério defensável sem inventar.
    def profundidade(b: dict) -> int:
        n, cur, vistos = 0, b, set()
        while cur and cur.get("block_hash") not in vistos:
            vistos.add(cur.get("block_hash"))
            n += 1
            cur = por_hash.get(cur.get("prev_hash"))
        return n

    pontas.sort(key=profundidade, reverse=True)
    # A ponta é O BLOCO INTEIRO, não um resumo: quem consome precisa do
    # `block_hash`, e um resumo que troca o nome do campo (era `hash`) fez o
    # primeiro `--aplicar` gravar `from_canonical: null` sem falhar. Um campo
    # que pode ser null não pode ser o único registro de qual ramo foi
    # promovido.
    return {
        "blocos": len(blocos),
        "forks": forks,
        "pontas": [{"seq": b.get("seq"), "hash": b.get("block_hash"),
                    "profundidade": profundidade(b)} for b in pontas],
        "canonica": pontas[0] if pontas else None,
        "canonica_hash": pontas[0].get("block_hash") if pontas else None,
    }


# ---------------------------------------------------------------------------
# O bloco de rotação — o shape EXATO que `worm.cpp:160` hasheia
# ---------------------------------------------------------------------------
def _hash_do_bloco(corpo: dict) -> str:
    """SHA3-256 do corpo SEM o próprio hash, na mesma serialização do C++.

    `nlohmann::json::dump()` ordena as chaves alfabeticamente e usa `,`/`:`
    sem espaços. O `json.dumps` com `sort_keys=True` e os separadores abaixo
    produz a mesma string — e há um teste que compara os dois contra o mesmo
    vetor, porque duas serializações que "deveriam" coincidir não coincidem.
    """
    texto = json.dumps(corpo, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False)
    return hashlib.sha3_256(texto.encode("utf-8")).hexdigest()


def _bloco(corpo: dict) -> str:
    """A linha JSON como o C++ a escreve, com o block_hash por último."""
    h = _hash_do_bloco(corpo)
    completo = dict(corpo)
    completo["block_hash"] = h
    return json.dumps(completo, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _assinatura(payload_da_rotacao: str, hash_da_rotacao: str) -> dict | None:
    """Assina o hash da rotação com Ed25519, se HOUVER chave.

    A chave mora FORA da árvore e fora do gateway, em
    `~/.winnex-agent/rotation.key` (0600). Sem ela, devolve None — e a rotação
    roda sem assinatura e DIZ isso. Gerar a chave aqui seria circular: um
    certificado assinado pela chave que o próprio comando criou não prova nada
    sobre quem o emitiu.
    """
    chave = HOME / ".winnex-agent" / "rotation.key"
    if not chave.exists():
        return None
    try:
        from nacl.signing import SigningKey          # noqa: PLC0415
    except ImportError:
        return None
    semente = bytes.fromhex(chave.read_text().strip())
    sk = SigningKey(semente)
    sig = sk.sign(hash_da_rotacao.encode("ascii")).signature
    return {
        "alg": "ed25519",
        "pubkey": bytes(sk.verify_key).hex(),
        "sig": sig.hex(),
        "rotation_hash": hash_da_rotacao,
    }


# ---------------------------------------------------------------------------
# O plano, e a aplicação
# ---------------------------------------------------------------------------
def planeja(origem: Path) -> dict:
    blocos = _blocos(origem)
    ok, detalhe = _verifica(blocos)
    analise = _analisa(blocos)
    return {
        "origem": str(origem),
        "verify_ok": ok,
        "verify_detalhe": detalhe,
        **analise,
    }


def aplica(plano: dict, reason: str, aplicar: bool) -> dict:
    origem = Path(plano["origem"])
    # O NOME DO ARQUIVO NÃO CARREGA DOIS ANOS.
    #
    # A primeira versão usava `arquivo-2026-11-%s` com `%Y-%m-%d`, e produziu
    # `arquivo-2026-11-2026-11-24`. Corrigido para só a data; a rotação é um
    # evento, e o nome diz QUANDO ele aconteceu.
    arquivo = HOME / ".winnex-agent" / f"arquivo-{time.strftime('%Y-%m-%dT%H%M%S')}"

    if origem.exists() and plano["blocos"] == 0:
        raise SystemExit("a base existe mas não tem blocos: nada a arquivar")

    canonica_hash = plano.get("canonica_hash")
    # UM CAMPO VAZIO AQUI É UM DEFEITO, NÃO UM CASO.
    #
    # O primeiro `--aplicar` gravou `from_canonical: null` porque o resumo da
    # ponta usava `hash` e o código lia `block_hash`. Não falhou, e o bloco
    # ficou sem o registro de qual ramo foi promovido — que é a informação
    # inteira que a rotação existe para preservar. Se a cadeia tem blocos,
    # tem ponta, e a ponta tem hash.
    if plano["blocos"] > 0 and not canonica_hash:
        raise SystemExit("a cadeia tem blocos mas nenhuma ponta: recusando "
                         "gravar um genesis com from_canonical vazio")

    payload = {
        "rotation": {
            "reason": reason,
            "from_base": str(arquivo),
            "from_canonical": canonica_hash,
            "from_blocks": plano["blocos"],
            # TODAS as pontas, não só a promovida: commitar uma só faria o
            # documento mentir por omissão sobre as outras.
            "from_tips": [
                {"seq": t["seq"], "hash": t["hash"], "profundidade": t["profundidade"]}
                for t in plano["pontas"]
            ],
            "from_forks": plano["forks"],
            "from_verify": plano["verify_detalhe"],
            "anchor": {"kind": "file", "path": str(ANCORAS)},
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }
    corpo = {
        "seq": 1,
        "kind": "rotation",
        "payload": json.dumps(payload, sort_keys=True, ensure_ascii=False),
        "prev_hash": "",
        "timestamp": float(int(time.time())),
    }
    linha = _bloco(corpo)
    hash_rotacao = json.loads(linha)["block_hash"]

    relatorio = {
        "aplicaria": not aplicar,
        "arquivo_de": str(arquivo),
        "base_nova": str(origem),
        "bloco_de_rotacao": json.loads(linha),
        "ancora": str(ANCORAS),
        "assinado": False,
    }

    if not aplicar:
        sig = _assinatura(json.dumps(payload), hash_rotacao)
        relatorio["assinaria"] = bool(sig)
        return relatorio

    # 1. ARQUIVAR — fora do `base_`, senão o `daily_files()` recursivo continua
    #    vendo a cadeia velha e o `verify()` segue vermelho.
    if origem.exists():
        if arquivo.exists():
            raise SystemExit(f"o arquivo de destino já existe: {arquivo}")
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(origem), str(arquivo))
    origem.mkdir(parents=True, exist_ok=True)

    # 2. O GENESIS, na cadeia nova.
    diario = origem / time.strftime("%Y/%m/%d") / "records.jsonl"
    diario.parent.mkdir(parents=True, exist_ok=True)
    with diario.open("a", encoding="utf-8") as f:
        f.write(linha + "\n")
        f.flush()
        os.fsync(f.fileno())

    # 3. A ÂNCORA EXTERNA, append-only, fora do `base_`.
    ANCORAS.parent.mkdir(parents=True, exist_ok=True)
    entrada = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rotation_hash": hash_rotacao,
        "from_canonical": canonica_hash,
        "from_blocks": plano["blocos"],
        "from_tips": [t["hash"] for t in plano["pontas"]],
        "arquivado_em": str(arquivo),
    }
    with ANCORAS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entrada, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())

    # 4. A ASSINATURA, como SEGUNDO bloco (a cadeia verifica sem a chave).
    sig = _assinatura(json.dumps(payload), hash_rotacao)
    relatorio["assinado"] = bool(sig)
    if sig:
        corpo_sig = {
            "seq": 2,
            "kind": "rotation_signature",
            "payload": json.dumps(sig, sort_keys=True),
            "prev_hash": hash_rotacao,
            "timestamp": float(int(time.time())),
        }
        with diario.open("a", encoding="utf-8") as f:
            f.write(_bloco(corpo_sig) + "\n")
            f.flush()
            os.fsync(f.fileno())

    # 5. CONFERIR, com a MESMA ferramenta que o produto usa.
    novo = _blocos(origem)
    ok, detalhe = _verifica(novo)
    relatorio["verify_novo"] = {"ok": ok, "detalhe": detalhe}
    return relatorio


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default=str(BASE))
    p.add_argument("--aplicar", action="store_true",
                   help="move, cria o genesis, ancora e assina (padrão: só mostra)")
    p.add_argument("--dry-run", action="store_true", help="o padrão; explícito")
    p.add_argument("--reason", default=(
        "3 escritas concorrentes antes do flock ramificaram a cadeia; "
        "arquivada e reaberta com genesis-v2 (ver TREE.md §18)"))
    a = p.parse_args()

    plano = planeja(Path(a.base))
    if plano["verify_ok"]:
        print(json.dumps({"nada_a_fazer": True, "plano": plano},
                         indent=2, ensure_ascii=False))
        return 0

    rel = aplica(plano, a.reason, aplicar=a.aplicar and not a.dry_run)
    print(json.dumps({"plano": plano, "resultado": rel}, indent=2, ensure_ascii=False))
    if a.aplicar and not a.dry_run:
        return 0 if rel.get("verify_novo", {}).get("ok") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
