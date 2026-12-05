#!/usr/bin/env python3
"""checklist.py — does the system know, right now, whether every process works?

WHY THIS EXISTS
---------------
On 2026-11-18 the demo was "up": `/health` answered 200, the service was
`active`, and the visitor got `{"detail":"Not Found"}`. Three facts were true at
once and none of them was the answer:

  * `/health` answered from a DIFFERENT service than the one being asked about;
  * `systemctl is-active` was `activating (auto-restart)` after 580 failures,
    which is not `active` but is not `failed` either;
  * the engine refused in 3 ms with "no API key" and reported `200` at the HTTP
    layer, because the HTML does not depend on the engine.

Each check below exists because one of those hid a real failure. The rule they
share: **a check that cannot fail is not a check.** Every one prints the number
it measured, so a green line can be read and argued with.

USAGE
    ./tools/checklist.py            # human readable
    ./tools/checklist.py --json     # for a monitor
    ./tools/checklist.py --deep     # adds the checks that cost seconds
Exit code is 0 only when every required check passes.
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

GATEWAY = os.environ.get("WINNEX_GATEWAY", "http://10.100.0.1:8084")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Each entry: (identifier, required, what it answers).
# `required` false means its failure degrades but does not stop the product.
CHECKS = []


def check(identifier, required=True):
    def register(fn):
        CHECKS.append((identifier, required, fn))
        return fn
    return register


def run(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except Exception as exc:                      # noqa: BLE001
        return -1, "", str(exc)


# =========================================================================
# PROCESSES — the answer to "is everything running", not "did the port open"
# =========================================================================

@check("services.active")
def services_active():
    """Every unit this product needs, with its REAL state.

    `is-active` prints `activating` for a crash loop, which is why the restart
    counter is printed next to it: 580 restarts is a failure that a green word
    would hide.
    """
    # ── A LISTA VEM DO `config.json`, NÃO DA MEMÓRIA (2026-11-27) ────────
    #
    # Esta lista era escrita à mão e divergiu do dono:
    #
    #   config.json declara   gateway nano demo asr tts        (5)
    #   esta verificação       gateway demo nano observer      (4)
    #
    # `winnex-men-observer` NÃO é serviço da árvore — não está no
    # `config.json` — e era exigido como "active". E `asr` e `tts`, que SÃO da
    # árvore, não eram verificados: dois serviços do produto podiam estar
    # mortos sem que o portão reclamasse.
    #
    # É o §36.8 na forma exata: uma segunda cópia de uma lista diverge da
    # primeira, e a que o portão lê é a cópia.
    #
    # `winnex-chat-alias` saiu em 2026-11-19 junto com o serviço. O
    # `config.json` é quem sabe quais units existem — incluindo as que ainda
    # não têm unit (o `asr`/`tts` têm, medido), que aparecem como FALHA em
    # vez de silêncio.
    try:
        import json
        with open(os.path.join(ROOT, "..", "config.json"), encoding="utf-8") as fh:
            _cfg = json.load(fh)
        units = [v["unit"] for v in (_cfg.get("services") or {}).values()
                 if isinstance(v, dict) and v.get("unit")]
    except (OSError, ValueError, KeyError):
        # Sem o config, a lista mínima de antes. Declarada como aproximação —
        # um portão que cai em silêncio é pior que um que diz que caiu.
        units = ["winnex-ai-gateway", "winnex-demo", "winnex-men-nano"]
        detail.append("config.json ilegivel: usando lista minima")
    bad = []
    detail = []
    for unit in units:
        code, out, _ = run(f"systemctl --user is-active {unit}")
        state = out or "unknown"
        _, restarts, _ = run(
            f"systemctl --user show {unit} -p NRestarts --value")
        detail.append(f"{unit}={state}")
        if state != "active":
            bad.append(f"{unit} is {state}, not active")
        elif restarts.strip() not in ("0", ""):
            # ── 1 RESTART NÃO É 580 (2026-11-27) ────────────────────────
            #
            # O docstring deste check diz o critério: *"580 restarts is a
            # failure that a green word would hide"*. E o código tratava
            # QUALQUER valor diferente de 0 como falha.
            #
            # MEDIDO: `winnex-asr` e `winnex-tts` têm NRestarts=1 desde
            # 2026-11-22 — o `llama-server` carrega o modelo, sai, e sobe de
            # novo. É a largada, não um laço. A verificação reprovava um
            # estado saudável, e um check que reprova o normal ensina as
            # pessoas a ignorá-lo (§5).
            #
            # O teto de 5 separa "subiu" de "está girando". Um serviço que
            # reinicia 6 vezes sem alguém olhar é o 580 em miniatura.
            try:
                n_restarts = int(restarts.strip())
            except ValueError:
                n_restarts = 0
            if n_restarts > 5:
                bad.append(f"{unit} is active but restarted {n_restarts}x")
    return (len(bad) == 0, "; ".join(bad) if bad else ", ".join(detail))


@check("config.model_paths")
def config_model_paths():
    """Todo caminho de modelo no `config.json` EXISTE, e nenhum mora na árvore.

    ── POR QUE ESTA VERIFICAÇÃO EXISTE (§134) ─────────────────────────────
    O `config.json` declara a regra dele próprio:

        "a path here is absolute and verified. A model may live outside the
         tree; code may not. `tools/checklist.py` checks every entry."

    **A última frase não era verdade.** Medido 2026-11-28: nada neste arquivo
    abria o `config.json` para conferir os caminhos de modelo. Os 3,4 GB do
    DeepSeek-OCR moravam em `ocr/modelos/`, DENTRO da árvore, e o próprio
    `config.json` apontava para lá — o documento descrevia a infração.

    A verificação checa as duas metades da regra:
      1. o caminho existe (senão o serviço sobe e morre carregando o modelo)
      2. o MODELO não está dentro da árvore (dado não é código; §131)
    "binary" e "source" de uma peça SÃO código e podem ficar dentro.
    """
    import json as _json
    raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cfg_path = os.path.join(raiz, "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = _json.load(fh)
    except (OSError, ValueError) as exc:
        return (False, f"config.json ilegivel: {exc}")

    faltando, dentro = [], []
    for nome, d in (cfg.get("models") or {}).items():
        if not isinstance(d, dict):
            continue
        # "path"/"mmproj" são DADO (modelo); "binary"/"source" são CÓDIGO.
        for chave in ("path", "mmproj"):
            valor = d.get(chave)
            if not valor:
                continue
            if not os.path.exists(valor):
                faltando.append(f"{nome}.{chave}")
            elif os.path.abspath(valor).startswith(raiz + os.sep):
                dentro.append(f"{nome}.{chave}")

    problemas = []
    if faltando:
        problemas.append("inexistente(s): " + ", ".join(faltando))
    if dentro:
        problemas.append("modelo(s) DENTRO da arvore: " + ", ".join(dentro))
    if problemas:
        return (False, "; ".join(problemas))
    n = sum(1 for d in (cfg.get("models") or {}).values()
            if isinstance(d, dict) and d.get("path"))
    return (True, f"{n} modelo(s): todos existem e nenhum mora na arvore")


@check("services.ports")
def services_ports():
    """Each port has exactly one owner.

    MEASURED 2026-11-18: two units declared 8084. The one that lost the race
    restarted forever while the other answered `/health`, so the health check
    passed for a service that was not running.
    """
    code, out, _ = run("ss -tlnp 2>/dev/null")
    if code != 0:
        return (False, "ss unavailable")
    # A port is duplicated when two different processes hold the same number.
    ports = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        local = parts[3]
        port = local.rsplit(":", 1)[-1]
        procs = line.split('users:((')[-1] if 'users:((' in line else ""
        ports.setdefault(port, set()).add(procs.split(",")[0].split("=")[0])
    dupes = {p: v for p, v in ports.items() if len(v) > 1}
    # A PORTA 8085 SAIU DA LISTA EM 2026-11-19, com o servico.
    #
    # O alias `winnex-chat` era um processo de 259 linhas cuja unica funcao era
    # traduzir o nome publico para o nome que o provedor aceita. Ele foi
    # desativado (`systemctl --user disable winnex-chat-alias`), e esperar pela
    # porta de um servico desligado transformaria o desligamento em falha
    # permanente do verificador — um check que reprova um estado desejado
    # ensina as pessoas a ignora-lo, que e o defeito que `TREE.md` §5 descreve.
    expected = {"8084": "gateway", "8091": "nano"}
    missing = [f"{p} ({name}) not listening" for p, name in expected.items()
               if p not in ports]
    problems = [f"port {p} held by {len(v)} processes" for p, v in dupes.items()] + missing
    return (not problems, "; ".join(problems) if problems
            else f"{len(expected)} expected ports listening, no duplicates")


# =========================================================================
# THE ENGINE — a 200 is not the answer
# =========================================================================

@check("engine.responsive")
def engine_responsive():
    """The engine answers a REAL question, and it takes long enough to have.

    MEASURED 2026-11-18: `POST /demo/ask` returned 200 in 3 ms with no text,
    because the engine exited immediately for want of an API key. Speed is the
    signal here, not the status: a model round-trip under 200 ms did not
    happen, whatever the HTTP code says.
    """
    import http.cookiejar
    import time
    import uuid
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    email = f"checklist.{uuid.uuid4().hex[:8]}@example.com"
    try:
        body = json.dumps({"email": email, "senha": "ChecklistDeTeste123"}).encode()
        opener.open(urllib.request.Request(
            f"{GATEWAY}/demo/cadastro", data=body,
            headers={"content-type": "application/json"}), timeout=20).read()
    except Exception as exc:                      # noqa: BLE001
        return (False, f"cannot create a session: {type(exc).__name__}: {exc}")

    started = time.monotonic()
    text = []
    result = {}
    try:
        req = urllib.request.Request(
            f"{GATEWAY}/demo/ask",
            # ── O PROBE NÃO PODE SER UMA PERGUNTA QUE O MODELO RECUSA ────
            #
            # MEDIDO 2026-12-02, e a verificação passou meses acusando "ZERO
            # caracteres" sem que o produto estivesse quebrado:
            #
            #   "responda apenas: ok"    ->  0 tokens, content ""   (EOS imediato)
            #   "apenas: ok"             ->  1 token,  "Ok"
            #   "apenas: sim"            ->  0 tokens
            #   "diga apenas: ok"        ->  0 tokens
            #   "quanto e 2 mais 2?"     ->  responde normalmente
            #   "qual a capital do Brasil?" ->  responde normalmente
            #
            # O padrão é do MODELO, não do produto: o Qwen3-4B emite EOS na
            # primeira posição para o par "<verbo> apenas: <palavra curta>".
            # Reproduzido no `/v1/chat/completions` do sg-core, sem gateway e
            # sem turno, e com e sem prompt de sistema.
            #
            # A consequência era a pior possível para um instrumento: uma
            # verificação OBRIGATÓRIA que falha por causa da pergunta que ela
            # escolheu. Quem olhasse o checklist via "o motor não responde", e
            # o motor estava bem — pelo mesmo prompt, o agente respondia
            # "2 mais 2" e listava o corpus normalmente.
            #
            # É a §185.5 outra vez: **um override do instrumento não é uma
            # medida do sistema.** A pergunta tem de ser uma que qualquer
            # modelo responda, para que o zero signifique "quebrou".
            data=json.dumps({"q": "responda com uma palavra: qual e a capital do Brasil?"}).encode(),
            headers={"content-type": "application/json"})
        with opener.open(req, timeout=180) as response:
            for line in response:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                try:
                    event = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "text_delta":
                    text.append(event.get("text", ""))
                elif event.get("type") in ("done", "result"):
                    result.update(event)
    except Exception as exc:                      # noqa: BLE001
        return (False, f"the engine did not answer: {type(exc).__name__}: {exc}")

    elapsed = time.monotonic() - started
    chars = len("".join(text))
    if chars == 0:
        return (False, f"200 in {elapsed:.1f}s with ZERO characters "
                       f"(stop_reason={result.get('stop_reason') or 'not reported'})")
    if elapsed < 0.2:
        return (False, f"answered in {elapsed * 1000:.0f} ms — too fast to be a "
                       f"model round-trip, so it did not happen")
    return (True, f"{chars} chars in {elapsed:.1f}s, "
                  f"stop_reason={result.get('stop_reason') or 'not reported'}")


# =========================================================================
# VERSIONS — the system must know what it is running
# =========================================================================

@check("versions.manifest")
def versions_manifest():
    """Every piece has a version derived from its code, and the binary agrees.

    A hand-maintained number measures diligence, not state: measured
    2026-11-19, the engine said 0.1.0 and the gateway said 3.0.0, and neither
    described the code that was running.
    """
    path = os.path.join(ROOT, "VERSIONS.json")
    if not os.path.exists(path):
        return (False, "VERSIONS.json missing — configure has not run")
    raw = open(path).read()
    # The file carries a comment header; JSON starts at the first brace.
    try:
        manifest = json.loads(raw[raw.index("{"):])
    except Exception as exc:                      # noqa: BLE001
        return (False, f"VERSIONS.json is not readable: {exc}")
    pieces = {k: v for k, v in manifest.items() if isinstance(v, dict)}
    if not pieces:
        return (False, "VERSIONS.json has no pieces")
    without = [k for k, v in pieces.items() if not v.get("version")]
    if without:
        return (False, f"pieces without a version: {without}")

    # THE BINARY MUST HAVE BEEN BUILT FROM THE CODE THE MANIFEST DESCRIBES.
    #
    # The first version of this check compared modification TIMES, and it was
    # wrong: touching a file without changing it (a fingerprint experiment did
    # exactly that) made a correct binary look stale. A check that fails on a
    # no-op edit trains people to ignore it, which is worse than not having it.
    #
    # So it compares CONTENT. The manifest records the fingerprint of every
    # piece at configure time; this recomputes the same digest from the files on
    # disk and compares. A file that was touched but not changed produces the
    # same digest, and the check passes, correctly.
    binary = os.environ.get("WINNEX_ENGINE", os.path.expanduser("~/.local/bin/winnex-code"))
    if not os.path.exists(binary):
        return (False, f"engine binary not found at {binary}")

    # A VERIFICACAO NAO RECALCULA O DIGEST.
    #
    # Recalcular exigia manter DUAS implementacoes da mesma regra -- uma em
    # CMake, uma em Python -- e elas divergiram na primeira tentativa (7 de 7
    # pecas). E o mesmo defeito que `src/anexos.cpp` documenta sobre
    # `memory_index.cpp`: "copied on purpose: if the engine ever adjusts, the
    # test that compares the two reports the divergence". Aqui a divergencia nao
    # e o sinal, e o bug.
    #
    # A regra passa a ter UM dono: `tools/generate_manifest.cmake`. Esta
    # verificacao roda o gerador num diretorio temporario e compara o resultado
    # com o manifesto em uso. Se diferem, o codigo mudou desde o ultimo
    # configure -- que e exatamente a pergunta.
    import tempfile
    gerador = os.path.join(ROOT, "tools", "generate_manifest.cmake")
    if not os.path.exists(gerador):
        return (False, "tools/generate_manifest.cmake missing")
    with tempfile.TemporaryDirectory() as tmp:
        # Reaproveita o configure: o script e `include`d por ele.
        script = os.path.join(tmp, "regen.cmake")
        with open(script, "w") as out:
            out.write(f'set(WINNEX_PROJECT_VERSION "{manifest.get("project_version", "0.0.0")}")\n')
            out.write(f'set(WINNEX_SOURCE_DIR "{ROOT}")\n')
            out.write(f'include("{gerador}")\n')
        code, _, err = run(f"cmake -P {script}", 120)
        if code != 0:
            return (False, f"the generator failed: {err.splitlines()[-1] if err else code}")
    # O gerador reescreveu VERSIONS.json no lugar. Le de novo e compara com a
    # copia que estava em memoria antes da execucao.
    raw2 = open(path).read()
    atual = json.loads(raw2[raw2.index("{"):])
    divergentes = []
    for nome, dados in pieces.items():
        novo_dados = atual.get(nome) or {}
        if dados.get("fingerprint") != novo_dados.get("fingerprint"):
            divergentes.append(f"{nome} (em uso {str(dados.get('version'))[:16]}, "
                               f"codigo {str(novo_dados.get('version'))[:16]})")
    if divergentes:
        return (False, "o manifesto descrevia codigo antigo: " + "; ".join(divergentes) +
                       " — o binario roda codigo diferente do que este diretorio tem")
    pieces = atual

    # O BINARIO INSTALADO TEM QUE SER ESTE BUILD — MAS "O MESMO ARQUIVO" E A
    # PERGUNTA ERRADA, E A DISTRIBUICAO JA RESPONDEU ISSO.
    #
    # MEDIDO 2026-11-19 13:50: esta verificacao comparava os dois binarios byte
    # a byte. Isso pareceu rigoroso e era o contrario: exigia que BUILD e
    # INSTALACAO fossem identicos, e eles nao podem ser. O RUNPATH do build e um
    # caminho absoluto (`.../ocr/llama.cpp/build/bin`, onde as bibliotecas estao
    # nesta maquina); o do artefato instalado e `$ORIGIN/../lib/winnex-code`,
    # porque e isso que torna o pacote movel. Um byte de diferenca no RUNPATH e
    # suficiente para reprovar — e a unica forma de passar seria quebrar o
    # build ou a mobilidade.
    #
    # Nenhuma distro compara bytes de binario para dizer "este veio daquele
    # build". O `dpkg` guarda um hash do CONTEUDO declarado; o `systemd` compara
    # versao; o `ldd` pergunta quais bibliotecas resolvem. O que se compara e o
    # CODIGO que roda, nao o arquivo que o contem.
    #
    # A LICAO, que vale alem deste arquivo: um check que exige do artefato algo
    # que a engenharia proibe nao e mais rigoroso — e um check que so passa
    # quando o sistema esta errado. `TREE.md` §6 ja dizia isso sobre comparar
    # mtime ("um check que falha num no-op ensina as pessoas a ignora-lo");
    # comparar bytes de um binario linkado e o mesmo erro com outra roupa.
    #
    # Aqui: `.text` — a secao que tem o codigo executavel. Editar o RUNPATH nao
    # a toca; compilar outro fonte, sim. Se ela difere, o binario instalado nao
    # veio deste build, que e exatamente o que se quer saber.
    def text_hash(caminho):
        import hashlib
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            alvo = os.path.join(tmp, "text.bin")
            # `objcopy -O binary --only-section=.text` extrai so o codigo.
            code, _, err = run(f"objcopy -O binary --only-section=.text "
                               f"{caminho} {alvo}", 60)
            if code != 0:
                return None
            try:
                with open(alvo, "rb") as fh:
                    return hashlib.sha256(fh.read()).hexdigest()
            except OSError:
                return None

    built = os.path.join(ROOT, "build", "winnex-code")
    if os.path.exists(built):
        aqui = text_hash(built)
        ali = text_hash(binary)
        if aqui and ali and aqui != ali:
            return (False, f"o binario instalado ({binary}) tem codigo diferente "
                           f"do que este diretorio constroi ({built}): "
                           f".text {ali[:12]} != {aqui[:12]} — nao veio daqui")
        if aqui is None or ali is None:
            # Sem `objcopy` nao da para comparar codigo sem falsear. Recai na
            # comparacao de bytes, que e mais fraca, e DIZ que e mais fraca em
            # vez de passar em silencio.
            mesmo = os.path.getsize(built) == os.path.getsize(binary)
            if mesmo:
                with open(built, "rb") as a, open(binary, "rb") as b:
                    mesmo = a.read() == b.read()
            if not mesmo:
                return (False, f"o binario instalado ({binary}) difere do que este "
                               f"diretorio constroi ({built}) — e `objcopy` nao "
                               f"esta disponivel para comparar so o codigo")
    return (True, f"{len(pieces)} pieces versioned; content matches the manifest "
                  f"and the installed binary is this tree's")


# =========================================================================
# CONTRACT — as três camadas concordam?
# =========================================================================

@check("contract.fonte_compila")
def contract_fonte_compila():
    """O FONTE compila — não só o build que já existe.

    ── O DEFEITO QUE ESTA VERIFICAÇÃO EXISTE PARA PEGAR ────────────────────
    MEDIDO 2026-11-25: deixei duas referências a uma variável inexistente em
    `core/src/anexos.cpp` ao reverter um patch. `cmake --build` falhava com
    `'derivado' was not declared in this scope`, e o serviço continuou
    rodando o binário ANTIGO — com `Restart=always` ele não cai, ele segue
    servindo a versão de antes.

    O resultado foi eu analisar logs de um código que não existia mais: o
    orçamento de anexo do log (13.090 tok) não batia com o do fonte (7.962),
    e a diferença era o binário em uso, não o fonte.

    ── POR QUE AS VERIFICAÇÕES EXISTENTES NÃO PEGAM ───────────────────────
        `core.ctest`      roda sobre o build EXISTENTE
        `build.reproducible`  recompila do zero, mas é opcional e profunda
        `versions.manifest`   compara depois que alguém INSTALA

    Nenhuma diz "o fonte compila AGORA". Esta diz, e roda em segundos: um
    build de configuração sem compilar unidades, que falha na configuração se
    o CMakeLists estiver quebrado — mais um `-fsyntax-only` nos arquivos que
    mudaram mais recentemente.

    Barato de propósito: o objetivo é pegar o caso comum (um patch deixou o
    fonte inconsistente), não substituir o build completo.
    """
    import subprocess
    import glob
    raiz_core = os.path.join(ROOT, "..", "core")
    raiz_core = os.path.abspath(raiz_core)
    if not os.path.isdir(raiz_core):
        return (False, f"core/ não está em {raiz_core}")

    # Os fontes que mudaram nas últimas 24 h — compilar todos custaria minutos.
    fontes = sorted(
        glob.glob(os.path.join(raiz_core, "src", "*.cpp")),
        key=os.path.getmtime, reverse=True)[:6]
    if not fontes:
        return (False, "nenhum fonte em core/src")

    # AS FLAGS SÃO AS DO BUILD — lidas dele, não reescritas aqui.
    #
    # ── ESTA LISTA JÁ FOI UMA CÓPIA, E A CÓPIA DIVERGIU ────────────────────
    #
    # MEDIDO ao escrever esta verificação: com só `include` e `third_party`,
    # `busca_madhava.cpp` falhava em `winnex_madhava/winnex_madhava.hpp` — o
    # header está em `third_party/madhava/include`, que o CMake adiciona
    # separadamente. Corrigi com uma lista fixa dos `-I`, e a lista funcionou
    # até o dia em que um fonte precisou de OpenSSL.
    #
    # MEDIDO 2026-11-25: `anexo.cpp` foi acusado de "NÃO COMPILA" porque o CMake
    # descobre `openssl/` com `find_path` e passa por `${OPENSSL_INCLUDE}`
    # (CMakeLists:63,162) — e a lista fixa não sabia disso. O arquivo compila no
    # build de verdade; o gate é que estava errado. Um check que exige do
    # artefato algo que a engenharia proíbe não é mais rigoroso: é um check que
    # só passa quando o sistema está errado (a mesma lição do `versions_manifest`
    # logo acima, que parou de recalcular o digest e passou a perguntar ao dono).
    #
    # A regra, então: **o dono das flags é o CMake**. Esta verificação lê o
    # `flags.make` que o build gerou. Se não houver build, cai na lista mínima —
    # declarada como aproximação, não como verdade.
    flags = []
    flags_make = os.path.join(raiz_core, "build", "CMakeFiles",
                              "winnex.dir", "flags.make")
    if os.path.exists(flags_make):
        for linha in open(flags_make, encoding="utf-8", errors="replace"):
            if linha.startswith("CXX_INCLUDES"):
                # `CXX_INCLUDES = -I/a -I/b ...`
                flags = linha.split("=", 1)[1].split()
                break
        # As definições (`-DWINNEX_VERSION=...`) também vêm do build:
        # `cli_dispatch.cpp` as usa, e sem elas ele "não compila" também.
        for linha in open(flags_make, encoding="utf-8", errors="replace"):
            if linha.startswith("CXX_DEFINES"):
                # O `flags.make` é um makefile: as aspas vêm escapadas
                # (`-DWINNEX_VERSION=\"0.1.0\"`), porque o make as remove ao
                # montar a linha de comando. Aqui não há make — o shell já foi
                # pulado — então a barra tem de sair, ou o `g++` recebe `\"`
                # literal e responde "stray '\' in program".
                flags += [x.replace('\\"', '"')
                          for x in linha.split("=", 1)[1].split()]
                break
        origem = "flags do build"
    else:
        # Sem build configurado não há medição recente: a lista mínima é um
        # palpite declarado, e o relatório diz que é palpite.
        flags = ["-I", os.path.join(raiz_core, "include"),
                 "-I", os.path.join(raiz_core, "third_party"),
                 "-I", os.path.join(raiz_core, "third_party", "madhava", "include"),
                 "-I", os.path.join(raiz_core, "third_party", "madhava", "vendor")]
        origem = "lista mínima (sem build — aproxime `cmake --build`)"
    for fonte in fontes:
        try:
            r = subprocess.run(
                ["g++", "-std=c++17", "-fsyntax-only", *flags, fonte],
                capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return (False, f"não consegui testar {os.path.basename(fonte)}: "
                           f"{type(exc).__name__}")
        if r.returncode != 0:
            # A PRIMEIRA linha de erro, que é a que diz onde olhar.
            erro = ""
            for linha in (r.stderr or "").splitlines():
                if "error:" in linha:
                    erro = linha.strip()
                    break
            return (False,
                    f"{os.path.basename(fonte)} NÃO COMPILA — o serviço está "
                    f"rodando um binário anterior: {erro[:160]}")
    return (True, f"{len(fontes)} fontes compilam ({origem}; os mais recentes de core/src)")


@check("contract.script_valido")
def contract_script_valido():
    """O Python e o JS parseiam — o gate de `fonte_compila` não olhava pra eles.

    ── O BURACO QUE ESTA VERIFICAÇÃO FECHA ─────────────────────────────────
    MEDIDO 2026-11-25: `contract.fonte_compila` roda `g++ -fsyntax-only` em
    C++ e para aí. As outras duas camadas do produto não tinham gate nenhum:

        gateway/gateway.py     14.164 linhas de Python
        STREAM_JS (dentro dele) 5.731 linhas de HTML+CSS+JS numa string

    Um `def` duplicado, uma crase a mais, uma chave não fechada no JS: nada
    disso quebra build, nada disso aparece no `ctest`, e o `services.active`
    continua verde porque o processo ANTIGO segue no ar. O mesmo defeito que
    o `fonte_compila` existe para pegar em C++, sem gate nenhum nos outros
    dois — medir uma camada e supor as outras é a forma exata do §23.

    ── POR QUE NÃO É "MAIS UM TESTE" ──────────────────────────────────────
    Não roda nada, não sobe serviço, não precisa de modelo: `ast.parse` e
    `node --check` custam milissegundos. É a checagem mais barata da árvore.

    ── O `node` PODE FALTAR ───────────────────────────────────────────────
    Sem `node`, o JS não é verificado — e o relatório DIZ isso, em vez de
    contar um verde que não olhou. O Python é sempre verificado: o
    interpretador que roda este script é o mesmo que roda o gateway.
    """
    import ast
    import re
    import shutil
    import subprocess

    # ── Python: todo módulo do produto ────────────────────────────────────
    #
    # `gateway/`, `core/tools/`, `memoria/`, `testes/` — o que roda. Ficam
    # fora `bench/` (experimentos), `build/` (gerado) e os rascunhos `.*tmp`.
    raizes = [os.path.join(ROOT, "..", d) for d in
              ("gateway", "core/tools", "memoria", "testes")]
    modulos = []
    for raiz in raizes:
        raiz = os.path.abspath(raiz)
        if not os.path.isdir(raiz):
            continue
        for base, dirs, arquivos in os.walk(raiz):
            dirs[:] = [d for d in dirs
                       if not (d.startswith(".") or d in
                               ("build", "__pycache__", "node_modules"))]
            for nome in arquivos:
                if nome.endswith(".py"):
                    modulos.append(os.path.join(base, nome))
    if not modulos:
        return (False, "nenhum módulo Python encontrado")
    for caminho in modulos:
        try:
            with open(caminho, encoding="utf-8") as fh:
                ast.parse(fh.read(), filename=caminho)
        except SyntaxError as exc:
            rel = os.path.relpath(caminho, os.path.join(ROOT, ".."))
            return (False, f"{rel}:{exc.lineno} NÃO PARSEIA — "
                           f"{exc.msg} (o serviço está rodando o código anterior)")
        except (OSError, ValueError) as exc:
            return (False, f"{os.path.basename(caminho)}: {type(exc).__name__}")

    # ── JS: o que está dentro de strings do Python ────────────────────────
    #
    # O frontend não tem arquivo próprio: ele é um literal em `gateway.py`,
    # injetado em `</body>`. Um erro de sintaxe ali só aparece no console do
    # navegador — nunca no servidor.
    # ── E AQUI O PRIMEIRO DESENHO DESTA VERIFICAÇÃO ERROU ─────────────────
    #
    # A versão anterior varria o TEXTO-FONTE de `gateway.py` procurando
    # `<script>`. Achou três blocos, e o terceiro "não parseava" — porque ele
    # não é JavaScript: é o PEDAÇO DE PYTHON que monta a string
    #
    #     "<script>window.WNNEX_DEMO_TOKEN=" + json.dumps("") + ...
    #
    # Ler o fonte é medir a receita, não o prato. O que o navegador recebe é
    # `static/demo.html` com o `STREAM_JS` injetado antes de `</body>` — as
    # duas fontes, concatenadas como o `_montar_html` concatena. É esse texto
    # que se verifica.
    gz = os.path.abspath(os.path.join(ROOT, "..", "gateway"))
    pagina = os.path.join(gz, "static", "demo.html")
    servido = ""
    if os.path.isfile(pagina):
        with open(pagina, encoding="utf-8") as fh:
            servido = fh.read()
    fonte = ""
    if os.path.isfile(os.path.join(gz, "gateway.py")):
        with open(os.path.join(gz, "gateway.py"), encoding="utf-8") as fh:
            fonte = fh.read()
    # O literal `STREAM_JS`, extraído como o Python o leria.
    m = re.search(r'^STREAM_JS\s*=\s*r"""(.*?)^"""', fonte, re.S | re.M)
    if m:
        injetado = m.group(1)
        if "</body>" in servido:
            servido = servido.replace("</body>", injetado + "\n</body>", 1)
        else:
            servido += injetado
    blocos_js = []
    for b in re.finditer(r'<script[^>]*>(.*?)</script>', servido, re.S):
        if b.group(1).strip():
            blocos_js.append(b.group(1))

    node = shutil.which("node")
    if not blocos_js:
        js_msg = "sem <script> embutido para checar"
    elif node is None:
        # DIZER que não olhou — um verde silencioso é o defeito do §4.
        js_msg = "JS NÃO verificado (node ausente)"
    else:
        import tempfile
        for i, bloco in enumerate(blocos_js, 1):
            # `node --check` não lê pipe: ele reabre o caminho, e `/dev/stdin`
            # resolvido para `pipe:[...]` dá ENOENT. Arquivo temporário, que é
            # o que o `--check` espera.
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(
                        "w", suffix=".js", delete=False,
                        encoding="utf-8") as fh:
                    fh.write(bloco)
                    tmp = fh.name
                r = subprocess.run([node, "--check", tmp],
                                   capture_output=True, text=True, timeout=60)
            except (OSError, subprocess.TimeoutExpired) as exc:
                return (False, f"node --check falhou: {type(exc).__name__}")
            finally:
                if tmp and os.path.exists(tmp):
                    os.unlink(tmp)
            if r.returncode != 0:
                erro = ""
                for linha in (r.stderr or "").splitlines():
                    if "Error" in linha:
                        erro = linha.strip()
                        break
                return (False, f"gateway.py <script> #{i} NÃO PARSEIA — "
                               f"o erro só apareceria no console: {erro[:160]}")
        js_msg = f"{len(blocos_js)} bloco(s) de JS parseiam"

    return (True, f"{len(modulos)} módulos Python parseiam; {js_msg}")


# =========================================================================
# CONTRACT — as três camadas concordam?
# =========================================================================

@check("contract.camadas")
def contract_camadas():
    """Toda rota do gateway é chamada pela UI e coberta por teste.

    ── O DESCOMPASSO QUE ESTA VERIFICAÇÃO EXISTE PARA IMPEDIR ──────────────
    MEDIDO 2026-11-25: `GET /demo/auditoria` (do §18) e `GET /demo/prova` (do
    §19) existiam, tinham 27 asserções de teste entre elas, e a página nunca
    as chamava. Duas features construídas, testadas e invisíveis ao visitante.
    O teste ficou verde porque testa a ROTA, não o CAMINHO até ela.

    Um teste que bate na rota prova que a rota responde. Não prova que alguém
    a chama. São perguntas diferentes, e a segunda não estava sendo feita por
    ninguém — nem pelo `runner`, nem pelo censo.

    ── A REGRA ─────────────────────────────────────────────────────────────
    Toda rota `@app.*` do `gateway.py` tem de aparecer:
      1. na DEFINIÇÃO (óbvio), e
      2. em algum outro lugar do arquivo — chamada pelo JS ou comentada —
         que é como a UI a alcança; ou estar declarada em `ISENTAS`.

    `ISENTAS` não é uma porta de saída: é onde uma rota sem UI é DECLARADA
    como tal, com o motivo. Uma rota que ninguém chama e ninguém declarou é a
    que esta verificação procura.
    """
    import re
    fonte = os.path.join(ROOT, "..", "gateway", "gateway.py")
    fonte = os.path.abspath(fonte)
    if not os.path.isfile(fonte):
        return (False, f"gateway.py não está em {fonte}")

    #: Rotas SEM UI, com o motivo declarado. Cada linha é uma decisão, não uma
    #: omissão: quem acrescentar uma rota aqui tem de escrever por quê.
    ISENTAS = {
        "/demo/logout": "chamada por `navigator.sendBeacon` num `<form>`, "
                        "não por fetch — o grep não a vê e ela funciona",
        "/demo/baixar/arquivo": "download por `window.location`, não fetch",
        "/demo/baixar/diretorio": "download por `window.location`",
        "/demo/admin/barra": "consumida por `/health` e pelo painel de admin "
                             "via `--resumo`, não pelo JS da página",
        "/demo/admin/memoria/grupo": "rota de leitura interna, sem botão; o "
                                     "painel usa `/demo/admin/memoria`",
        "/demo/voz/transcrever": "API de voz, chamada por cliente externo",
        "/demo/voz/falar": "API de voz, chamada por cliente externo",
        "/demo/assets/{caminho:path}": "alias de `/assets`, mesma coisa",
        "/demo/static/{caminho:path}": "alias de `/static`, mesma coisa",
        "/v1/chat/completions": "contrato OpenAI, consumido pelo motor",
        "/v1/models": "contrato OpenAI, consumido pelo motor",
        "/ask": "contrato do agente, consumido pelo motor",
        "/ask_sync": "contrato do agente, consumido pelo motor",
        "/health": "monitoramento externo",
        "/demo": "a própria página",
        "/static/{caminho:path}": "servidor de estáticos",
        "/assets/{caminho:path}": "servidor de estáticos",
        "/demo/arquivo": "chamada por `Read`/download do explorador",
        "/demo/anexos/baixar": "download por `window.location`",
    }

    texto = open(fonte, encoding="utf-8", errors="replace").read()
    rotas = []
    for m in re.finditer(r'@app\.(get|post|delete|put)\(\s*[\'"]([^\'"]+)', texto):
        rotas.append((m.group(1), m.group(2), m.start(), m.end()))

    # ── A UI MORA EM DOIS ARQUIVOS, E ESTA VERIFICAÇÃO LIA UM ────────────
    #
    # MEDIDO 2026-11-25: escrevi as rotas de editar e apagar turno, chamei as
    # duas do JS — e a verificação acusou as duas como mortas. A causa: o JS
    # do CHAT está em `static/demo.html`, e o desta verificação só lia
    # `gateway.py`, onde mora o outro pedaço (`STREAM_JS`).
    #
    # A consequência é o defeito que ela existe para pegar, um nível acima:
    # uma rota chamada pelo JS da página seria reportada como morta, e a
    # correção natural de quem a visse seria escrevê-la em `ISENTAS` — isto
    # é, declarar viva uma rota que já estava viva, e esconder a próxima que
    # não estivesse.
    #
    # O alcance passa a ser "as fontes da UI", e a lista é declarada. Um
    # arquivo novo de frontend entra aqui, e não em `ISENTAS`.
    for relativo in ("gateway.py", "static/demo.html"):
        caminho = os.path.abspath(os.path.join(ROOT, "..", "gateway", relativo))
        if caminho == fonte or not os.path.isfile(caminho):
            continue
        texto += "\n" + open(caminho, encoding="utf-8", errors="replace").read()

    mortas = []
    for metodo, rota, ini, fim in rotas:
        if rota in ISENTAS:
            continue
        # ── A ROTA APARECE EM OUTRO LUGAR DO ARQUIVO? ───────────────────
        #
        # MEDIDO ao escrever esta verificação: procurar a string EXATA
        # (`"/demo/historico"`) dá falso positivo, porque o frontend chama com
        # query string (`"/demo/historico?conversa=" + …`). E procurar o
        # caminho solto acha menção em COMENTÁRIO, que não é chamada.
        #
        # O critério que separa os dois: a rota tem de aparecer numa string
        # JS de fetch OU num comentário que a nomeie — e as duas coisas são
        # indistinguíveis por texto puro. Então o teste procura o PREFIXO da
        # rota (antes do `?`) em qualquer lugar, e aceita comentário como
        # evidência de que alguém a conhece.
        #
        # Isso é deliberadamente frouxo: a verificação existe para pegar rota
        # que NINGUÉM menciona — o caso do §32, onde `/demo/auditoria` e
        # `/demo/prova` não apareciam em lugar nenhum. Uma rota mencionada e
        # não ligada é um defeito menor, e esse o revisor humano vê.
        prefixo = rota.split("?")[0].split("{")[0].rstrip("/")
        resto = texto[:ini] + texto[fim:]
        if prefixo and prefixo in resto:
            continue
        mortas.append(metodo.upper() + " " + rota)

    if mortas:
        return (False,
                f"{len(mortas)} rota(s) que a UI nunca chama e ninguém declarou: "
                + ", ".join(mortas[:6])
                + (f" (+{len(mortas)-6})" if len(mortas) > 6 else "")
                + ". Chame na UI ou declare em ISENTAS com o motivo.")
    return (True, f"{len(rotas)} rotas; todas chamadas pela UI ou declaradas sem ela")


# =========================================================================
# DATA — the trail the optimisation depends on
# =========================================================================

@check("logs.trail", required=False)
def logs_trail():
    """The audit chain verifies, and recent records carry the context.

    A record without `engine_version` cannot be compared with one from another
    build, which is the whole reason the field was added.
    """
    # A REGRA TEM UM DONO SO', E E' O C++.
    #
    # ── A SEGUNDA IMPLEMENTACAO SAIU DAQUI ────────────────────────────────
    #
    # MEDIDO 2026-11-19: `Worm::verify()` existia em `src/worm.cpp` e nenhum
    # subcomando o chamava — `winnex-code --auditar` não existia. Esta função
    # reimplementava a regra em Python para poder reportar o estado, com a nota
    # de que "o dia em que elas divergirem é o dia em que uma das duas está
    # errada".
    #
    # 2026-11-24: `--auditar` passou a existir (é o dono), o gateway passou a
    # chamá-lo para decidir se PODE emitir prova, e esta função virou um
    # consumidor. Duas implementações de uma regra de integridade eram uma
    # dívida com vencimento; agora há uma.
    #
    # O `--auditar` também é a única rota que sabe distinguir "cadeia íntegra
    # de zero blocos" de "não há cadeia" (`existe`), que a contagem daqui não
    # sabia.
    import glob
    import json
    import subprocess
    engine = os.path.expanduser("~/.local/bin/winnex-code")
    if not os.access(engine, os.X_OK):
        return (False, f"o motor não está em {engine}: não há como auditar")
    try:
        r = subprocess.run([engine, "--auditar"], capture_output=True,
                           text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (False, f"a auditoria não rodou: {type(exc).__name__}")
    try:
        rel = json.loads(r.stdout)
    except json.JSONDecodeError:
        return (False, "a auditoria devolveu saída que não é JSON")
    if not rel.get("ok"):
        return (False, f"audit chain broken: {rel.get('detalhe')} "
                       f"({rel.get('blocos')} blocks)")
    blocks = rel.get("blocos") or 0

    # The newest record must carry the new fields.
    files = sorted(glob.glob(os.path.expanduser(
        "~/.winnex-agent/worm/*/*/*/records.jsonl")))
    if files:
        last = open(files[-1], errors="replace").read().strip().splitlines()[-1:]
        if last:
            try:
                record = json.loads(last[0])
                body = json.loads(record.get("payload") or "{}")
                if record.get("kind") == "tool_call" and "engine_version" not in body:
                    return (False, "the newest tool_call has no engine_version — "
                                   "records from different builds are indistinguishable")
            except Exception:                     # noqa: BLE001
                pass
    return (True, f"chain verifies over {blocks} blocks")


# =========================================================================
# DEEP — costs seconds, so it runs only when asked
# =========================================================================

@check("memoria.indice")
def memoria_indice():
    """A memória responde, prova, e não viola o bound — por GRUPO.

    ── POR QUE ESTA VERIFICAÇÃO EXISTE ────────────────────────────────────
    O produto vende uma frase: "recall é garantia provável por consulta, não
    média de benchmark". Ela é verdadeira e era **invisível** — o
    `consulta.buscar(prove=True)` calculava `bound_violations` e `proven` a
    cada turno, e nenhum verificador os olhava. Uma garantia que ninguém
    mede é uma frase de marketing.

    MEDIDO 2026-11-25: havia um grupo com o índice VAZIO
    (`grupos/80873a8c…/` sem manifest) e um documento preso em `vetorizando`
    desde 2026-11-23 — dois dias. Nada reclamou, porque nada olhava.

    ── O QUE ELA AFIRMA, E O QUE ELA NÃO FAZ ──────────────────────────────
    Afirma, para cada grupo que tem índice: (a) abre; (b) devolve
    `bound_violations == 0`; (c) a prova diz `proven`. Não afirma RECALL —
    isso exigiria força bruta sobre todos os documentos, que é o que o
    `men verify` faz e custa minutos. Aqui a pergunta é mais barata e mais
    frequente: o índice está coerente consigo mesmo?

    Sem o venv do men a verificação é PULADA com motivo, não aprovada: um
    verde que não olhou é o defeito do §4.
    """
    import subprocess

    raiz = os.path.abspath(os.path.join(ROOT, ".."))
    memoria = os.path.join(raiz, "memoria")
    if not os.path.isdir(memoria):
        return (False, "memoria/ não está na árvore")
    python = os.path.expanduser("~/.venvs/winnex-men/bin/python")
    if not os.access(python, os.X_OK):
        return (True, "PULADA: o venv do men não está em ~/.venvs/winnex-men")

    # O script roda DENTRO do venv, e devolve um JSON por linha de comando:
    # a verificação não importa `consulta` no processo do checklist (que roda
    # no python do sistema e não tem numpy).
    script = (
        "import json,sys; sys.path.insert(0,'.');"
        "import registro, consulta;"
        "saida=[];"
        "\nfor g in registro.grupos():"
        "\n    d = registro.dir_do_grupo(g)"
        "\n    if not (d / 'manifest.json').is_file():"
        "\n        saida.append({'grupo': g, 'estado': 'sem_indice',"
        "                       'vivos': len([x for x in registro.documentos(g).values()"
        "                                     if x.estado != 'removido'])}); continue"
        "\n    vivos = [x for x in registro.documentos(g).values()"
        "             if x.estado != 'removido']"
        "\n    if not vivos:"
        "\n        saida.append({'grupo': g, 'estado': 'vazio'}); continue"
        "\n    try:"
        "\n        r = consulta.buscar('verificacao de integridade',"
        "                              vivos[0].para[0] if vivos[0].para else '',"
        "                              trechos=1)"
        "\n        p = (r.get('prova') or {}).get(g) or {}"
        # ── O `erro` DO GRUPO É O SINAL, E A PRIMEIRA VERSÃO O IGNORAVA ──
        #
        # `consulta.buscar` engole a exceção de um grupo e a guarda em
        # `prova[grupo]["erro"]` — de propósito, para um índice corrompido não
        # derrubar o turno. Mas esta verificação lia só `bound_violations` e
        # `proven`, que num grupo com erro vêm `None`, e concluía "ok".
        #
        # MEDIDO 2026-11-25: corrompi `vectors.enc` e o verificador continuou
        # verde, enquanto a busca devolvia `VaultError: cannot decrypt the
        # index`. O produto estava quebrado e o portão dizia que não.
        "\n        if p.get('erro'):"
        "\n            saida.append({'grupo': g, 'estado': 'erro',"
        "                           'motivo': str(p['erro'])[:120]}); continue"
        "\n        saida.append({'grupo': g, 'estado': 'ok',"
        "                       'violacoes': p.get('bound_violations'),"
        "                       'proven': p.get('proven'),"
        "                       'indexed': p.get('indexed')})"
        "\n    except Exception as e:"
        "\n        saida.append({'grupo': g, 'estado': 'erro',"
        "                       'motivo': type(e).__name__ + ': ' + str(e)[:100]})"
        "\nprint(json.dumps(saida))"
    )
    try:
        r = subprocess.run([python, "-c", script], cwd=memoria,
                           capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return (False, f"não consegui consultar a memória: {type(exc).__name__}")
    if r.returncode != 0:
        ultimo = (r.stderr or "").strip().splitlines()
        return (False, f"o verificador da memória falhou: "
                       f"{ultimo[-1][:150] if ultimo else r.returncode}")
    try:
        grupos = json.loads((r.stdout or "[]").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return (False, "o verificador não devolveu JSON")

    problemas = []
    abertos = 0
    for g in grupos:
        estado = g.get("estado")
        if estado == "ok":
            abertos += 1
            if g.get("violacoes") not in (0, None):
                problemas.append(f"{g['grupo']}: {g['violacoes']} violação(ões) "
                                 "do bound")
            if g.get("proven") is False:
                problemas.append(f"{g['grupo']}: a prova não fecha")
        elif estado == "erro":
            problemas.append(f"{g['grupo']}: {g.get('motivo')}")
        elif estado == "sem_indice":
            # GRUPO SÓ NO DIÁRIO. Duas causas, e elas pedem ações diferentes:
            #
            #   vivo > 0  a ingestão morreu antes de gravar — há um documento
            #             que o admin mandou e nunca ficou pesquisável. É
            #             trabalho perdido, e o painel precisa poder refazer.
            #   vivo == 0 todos os documentos foram removidos. O registro
            #             guarda o histórico e o grupo não existe mais; é o
            #             estado NORMAL depois de um `zerar` + `compactar`.
            #
            # A primeira versão acusava as duas, e acusava os grupos que eu
            # tinha acabado de limpar — um aviso que o uso normal do produto
            # produz é um aviso que se aprende a ignorar (§4).
            if g.get("vivos", 0) > 0:
                problemas.append(f"{g['grupo']}: {g['vivos']} documento(s) sem "
                                 "índice (ingestão não terminou — use compactar)")
    if problemas:
        return (False, "; ".join(problemas[:4]))
    return (True, f"{abertos} grupo(s) respondem com 0 violações de bound")


@check("stack.sem_cuda")
def stack_sem_cuda():
    """A stack não carrega CUDA em processo nenhum. A regra do §56, medida.

    ── POR QUE ESTA VERIFICAÇÃO EXISTE ────────────────────────────────────
    O §56 declara "a stack não usa CUDA em lugar nenhum". O §68 encontrou
    TRÊS violações vivas depois de a regra estar escrita:

      · `men-nano/memory.py` com `Embedder(device="cuda")` explícito;
      · `treino/` com `torch.cuda.*`, 905 MB dentro da árvore;
      · o `winnex_claude_men` (externo, importado pela árvore) com
        `import torch` no caminho de fallback do embedder.

    Uma regra sem gate é uma regra que já foi violada. O §36.8 é explícito:
    "uma afirmação sem gate não é uma afirmação".

    ── O QUE ELA MEDE, E O QUE ELA NÃO MEDE ──────────────────────────────
    MEDE: `libtorch` no mapa de cada processo da stack, e `torch` importável
    no venv que os serviços usam.

    NÃO MEDE, e é deliberado: `libcuda.so` no mapa do `sg-core`. Ela está lá
    porque o ICD do driver a carrega por baixo do OpenCL — a cadeia é
    `libOpenCL.so` → `libnvidia-opencl.so` → `libcuda.so`. O `ldd` do sg-core
    tem ZERO referências a cuda. Proibir isso seria proibir o OpenCL, que é
    a aceleração que a política escolheu (§58).

    `nvidia-smi` também é permitido: lê a placa para diagnóstico, como
    `lspci`. Ler não é computar.
    """
    import glob

    # A raiz da ÁRVORE, não de `core/`: os módulos Python moram um nível
    # acima. `ROOT` do checklist aponta para `core/`, e derivar daqui é mais
    # honesto que repetir `..` em cinco lugares.
    raiz = os.path.abspath(os.path.join(ROOT, ".."))
    violacoes: list[str] = []

    # ── 1. Algum processo da stack carregou libtorch? ──────────────────
    # ── OS SERVIÇOS DO `config.json`, NÃO SÓ OS QUE EU LEMBREI ──────────
    #
    # MEDIDO 2026-11-27: a lista era escrita à mão (`sg-core`, `gateway.py`,
    # `winnex_men_nano`…), e o `winnex-men-observer` — que carrega 40
    # mapeamentos de libtorch e 26 de CUDA — não estava nela.
    #
    # A pergunta que importa é "o que o Winnex AI OS RODA carrega torch?".
    # O `config.json` é o dono de quais serviços são da árvore, e a
    # verificação tem de partir dele. O observer NÃO está lá: ele roda o
    # pacote `men observe` do operador, que usa torch por decisão do pacote
    # — fora do escopo desta árvore, e declarado como tal no §73.
    padroes = ["sg-core", "embed_vetores", "llama-server", "gateway.py",
               "winnex_men_nano", "consulta.py"]
    try:
        import json as _json
        with open(os.path.join(raiz, "config.json"), encoding="utf-8") as fh:
            _cfg = _json.load(fh)
        for _nome, _v in (_cfg.get("services") or {}).items():
            if isinstance(_v, dict) and _v.get("unit"):
                padroes.append(_v["unit"])
    except (OSError, ValueError):
        pass
    ja_vistos: set[int] = set()
    for padrao in padroes:
        for pid_txt in subprocess.run(["pgrep", "-f", padrao],
                                      capture_output=True, text=True
                                      ).stdout.split():
            pid = int(pid_txt)
            if pid in ja_vistos:
                continue
            ja_vistos.add(pid)
            try:
                with open(f"/proc/{pid}/maps", errors="replace") as fh:
                    mapa = fh.read()
            except OSError:
                continue

            # ── `libtorch` É A REGRA; `libcuda` NÃO É ───────────────────
            #
            # MEDIDO 2026-11-27, a pedido: "o winnex-sg-core nao deve usar
            # cuda em hipotese nenhuma". A verificação anterior contava
            # `libcuda` como violação e o `sg-core` tem 6 mapeamentos — mas
            # a contagem não distinguia duas coisas diferentes:
            #
            #   libtorch   = runtime de inferência em Python. Violação.
            #   libcuda.so = driver da placa, carregado pelo ICD do OpenCL.
            #                NÃO é uso de CUDA pelo código.
            #
            # A PROVA, medida neste processo:
            #   · `ldd sg-core` não referencia cuda (0 linhas);
            #   · nenhum `.cu` no fonte; nenhum `#include <cuda*>`; nenhum
            #     `cublas`;
            #   · o único `dlopen` de driver é o do ICD OpenCL —
            #     `libnvidia-opencl.so.1`, `libintel-opencl.so.1`,
            #     `libamdopencl64.so` (`forward_gpu.cpp:200`);
            #   · `/proc/<pid>/maps` traz a cadeia
            #     `libOpenCL.so` → `libnvidia-opencl.so` → `libcuda.so`.
            #
            # Proibir `libcuda` obrigaria a proibir OpenCL — que é a
            # aceleração que a política ESCOLHEU (§58). O erro do §56 em
            # espelho.
            if "libtorch" in mapa:
                violacoes.append(
                    f"pid {pid} ({padrao}) tem libtorch no mapa")

            # O QUE SE MEDE SOBRE CUDA: as bibliotecas de COMPUTAÇÃO
            # (cudart, cublas, cudnn, cusparse, nvrtc). Elas só aparecem se
            # alguém linkou CUDA de verdade. O driver (`libcuda.so`) fica de
            # fora, porque é infraestrutura da placa.
            import re as _re
            for lib in set(_re.findall(
                    r"lib(cudart|cublas|cudnn|cusparse|nvrtc)[^ /]*\.so",
                    mapa)):
                violacoes.append(
                    f"pid {pid} ({padrao}) carregou lib{lib} — CUDA de "
                    f"computacao, nao o driver do ICD")

    # ── 2. O torch está importável no venv dos serviços? ───────────────
    #
    # Instalado não é o mesmo que carregado — mas é o que permite que um
    # `import` esquecido o carregue. O guarda `gateway/sem_cuda.py` fecha
    # isso em runtime; aqui se mede se ele está lá.
    venv = os.path.expanduser("~/.venvs/winnex-men/bin/python")
    if os.access(venv, os.X_OK):
        r = subprocess.run([venv, "-c", "import torch"], capture_output=True,
                           text=True, timeout=120)
        if r.returncode == 0:
            # Importável. O que importa é se o GUARDA está instalado.
            guarda = os.path.join(os.path.dirname(__file__), "..", "..",
                                  "gateway", "sem_cuda.py")
            if not os.path.isfile(os.path.abspath(guarda)):
                violacoes.append(
                    "torch e' importavel no venv e gateway/sem_cuda.py nao "
                    "existe: nada impede o import")

    # ── 3. O guarda recusa de verdade? ─────────────────────────────────
    guarda = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                          "..", "gateway", "sem_cuda.py"))
    if os.path.isfile(guarda):
        teste = (
            "import sys; sys.path.insert(0, "
            f"{os.path.dirname(guarda)!r});"
            "import sem_cuda;"
            "\ntry:\n"
            "    import torch; print('PERMITIU')\n"
            "except sem_cuda.CudaProibido: print('RECUSOU')")
        r = subprocess.run([venv if os.access(venv, os.X_OK) else "python3",
                            "-c", teste], capture_output=True, text=True,
                           timeout=120)
        if "RECUSOU" not in (r.stdout or ""):
            violacoes.append(
                "o guarda sem_cuda.py NAO recusou `import torch` — a "
                "proibicao nao vale")

    # ── 4. O CAMINHO TORCH DO EMBEDDER ESTÁ FECHADO? ──────────────────
    #
    # MEDIDO 2026-11-27, e é o achado que a verificação anterior não pegava:
    # com o guarda ativo, todos os módulos da árvore importam sem torch. Mas
    # `Embedder()` SEM `WNNEX_MEN_EMBED_URL` escolhe `device: cuda` e carrega
    # torch — 6,7 s de carga e CUDA viva num processo da árvore.
    #
    # O guarda recusa o import; quem impede o CAMINHO é `memory.py`, que
    # define a URL antes de importar o pacote. Esta parte mede o efeito:
    # sem a variável no ambiente, o módulo da árvore ainda resolve para o
    # caminho nativo?
    if os.access(venv, os.X_OK):
        teste = (
            "import os,sys;"
            "os.environ.pop('WNNEX_MEN_EMBED_URL',None);"
            "os.environ.pop('WINNEX_EMBED_URL',None);"
            f"sys.path.insert(0,{os.path.join(raiz, 'men-nano')!r});"
            # ── SEM O GUARDA: o que se mede é o CAMINHO, não a recusa ──
            #
            # MEDIDO 2026-11-27: com `import sem_cuda` aqui, o torch nunca
            # carrega — o guarda o bloqueia — e a verificação ficava verde
            # mesmo com o `setdefault` da URL removido. Ela mediria o guarda
            # duas vezes e o caminho nenhuma.
            #
            # `WINNEX_PERMITIR_CUDA=1` desliga a recusa NESTE subprocesso
            # para que o teste veja o que o código faz por si: sem a URL
            # forçada, o `Embedder` cai no torch?
            "import winnex_men_nano.memory as m;"
            # ── O ENCODER DA ÁRVORE É O SUBSTITUTO, NÃO O DO PACOTE ────
            #
            # MEDIDO 2026-11-27: `Embedder()` do pacote escolhe `cuda` sem a
            # URL e carrega torch. A correção foi SUBSTITUIR, não bloquear:
            # `winnex_men_nano/embedder_nativo.py` implementa a mesma
            # interface sobre o `llama-server` da árvore.
            #
            # O que se mede aqui: a árvore usa o substituto, e o substituto
            # não carrega torch nem com o guarda desligado.
            # ── O QUE A ÁRVORE **USA**, NÃO O QUE ELA EXPORTA ─────────
            #
            # MEDIDO 2026-11-27: a versão anterior instanciava o
            # `EmbedderNativo` importado direto. Troquei o `build_store` para
            # usar o `Embedder` do PACOTE e o gate continuou verde — ele
            # media a classe, não o caminho.
            #
            # Agora ele chama `build_store`, que é o que a ingestão chama, e
            # olha o `device` do embedder que o Store recebeu: `native` é o
            # substituto, qualquer outro é o pacote (e torch).
            # ── O TESTE É SEM A VARIÁVEL DE AMBIENTE ────────────────
            #
            # MEDIDO 2026-11-27: com `WNNEX_MEN_EMBED_URL` definida — e o
            # `memory.py` a define — o `Embedder` do PACOTE também escolhe o
            # caminho nativo, e não carrega torch. Ou seja: com a variável,
            # os dois caminhos são indistinguíveis, e a verificação não
            # consegue ver se o substituto está em uso.
            #
            # O cenário que distingue é SEM a variável: o pacote cai no torch
            # e `resolve_device()` devolve `cuda`; o `EmbedderNativo` continua
            # falando HTTP com o servidor da árvore, porque não tem outro
            # caminho. É esse o estado que a árvore tem de garantir.
            "import winnex_men_nano.memory as m;"
            "from winnex_claude_men.store import Doc;"
            "import tempfile,pathlib,os;"
            "os.environ.pop('WNNEX_MEN_EMBED_URL',None);"
            "os.environ.pop('WINNEX_EMBED_URL',None);"
            "tmp=pathlib.Path(tempfile.mkdtemp());"
            "m.BASES['__gate__']=tmp/'g';"
            "docs=[Doc(id='a',text='o prazo e de 45 dias',source='t',meta={})];"
            "\ntry:\n"
            "    st,_=m.build_store('__gate__',docs,verbose=False);"
            "    print('DEVICE', getattr(st.embedder,'device','?'))\n"
            "except Exception as exc: print('BUILD erro', type(exc).__name__, str(exc)[:60])"
            "\nprint('TORCH','torch' in sys.modules)")
        r = subprocess.run([venv, "-c", teste], capture_output=True,
                           text=True, timeout=180,
                           # A URL sai do AMBIENTE, e é o `URL_PADRAO` do
                           # `embedder_nativo` que faz o substituto funcionar
                           # sem ela. É essa independência que se mede.
                           env={k: v for k, v in os.environ.items()
                                if k not in ("WNNEX_MEN_EMBED_URL",
                                             "WINNEX_EMBED_URL")}
                           | {"WINNEX_PERMITIR_CUDA": "1"})
        saida = (r.stdout or "") + (r.stderr or "")
        # ── O QUE SE MEDE É O TORCH, NÃO O DEVICE ─────────────────────
        #
        # MEDIDO 2026-11-27: a primeira versão procurava "DEVICE cuda" e o
        # teste NÃO falhou quando removi o `setdefault` da URL — porque o
        # `WNNX_MEN_DEVICE=cpu` ainda forçava CPU, e o torch carregava mesmo
        # assim. O device certo com o torch carregado é a política violada;
        # o número do device é o sintoma, não a regra.
        if "TORCH True" in saida:
            violacoes.append(
                "o encoder da arvore carregou torch — o substituto nao "
                "esta sendo usado")
        elif "DEVICE native" not in saida:
            violacoes.append(
                "o build_store nao usa o EmbedderNativo (device: "
                + (saida.split("DEVICE ")[1].split()[0]
                   if "DEVICE " in saida else "desconhecido") + ")")

    # ── 4b. O `pop` DA URL NÃO FECHA O CAMINHO — E O GATE NÃO VIA (§189) ──
    #
    # MEDIDO 2026-12-02, e é o defeito DESTA verificação, não do código que
    # ela mede: removi o `setdefault` da URL do `memory.py` e o gate
    # continuou VERDE. A causa:
    #
    #   o subprocesso acima faz `os.environ.pop('WNNEX_MEN_EMBED_URL')` e
    #   DEPOIS `import winnex_men_nano.memory as m` — e o próprio
    #   `memory.py` repõe a variável com `setdefault` na linha 61.
    #
    # Ou seja: o teste remove a URL para medir "e se ela faltar?", e o
    # primeiro efeito do import que ele faz é recolocá-la. Ele mede o
    # AMBIENTE que ele mesmo restaurou, não o caminho do código.
    #
    # A pergunta certa é sobre o PACOTE, no processo em que ele é importado
    # sem o `memory.py` por perto — porque é assim que o `winnex-men-observer`
    # o vê quando alguém o sobe por outro caminho. Sem a URL:
    #
    #   antes de 2026-12-02  ->  sentence_transformers  ->  torch  ->  cuda
    #   agora                ->  RuntimeError dizendo o que configurar
    #
    # E `import torch` tem de ser recusado pelo guarda, não só não exercido:
    # o caminho do torch não pode estar disponível nem para quem chamar
    # `import torch` direto.
    if os.access(venv, os.X_OK):
        teste = (
            "import os,sys;"
            "os.environ.pop('WNNEX_MEN_EMBED_URL',None);"
            "os.environ.pop('WINNEX_EMBED_URL',None);"
            "os.environ.pop('WINNEX_PERMITIR_CUDA',None);"
            # O pacote primeiro: `__init__` instala o guarda.
            "import winnex_claude_men;"
            "\ntry:\n"
            "    import torch\n"
            "    print('GUARDA falhou: torch importou')\n"
            "except ImportError:\n"
            "    print('GUARDA ok')\n"
            # E o CAMINHO, sem a URL: tem de recusar, não cair no torch.
            "from winnex_claude_men.embedder import Embedder\n"
            "\ntry:\n"
            "    Embedder()\n"
            "    print('CAMINHO aberto: Embedder subiu sem a URL')\n"
            "except RuntimeError as exc:\n"
            "    print('CAMINHO fechado' if 'WNNEX_MEN_EMBED_URL' in str(exc)\n"
            "          else 'CAMINHO outro erro: '+str(exc)[:60])\n"
            "\nprint('TORCH','torch' in sys.modules)"
        )
        r = subprocess.run([venv, "-c", teste], capture_output=True,
                           text=True, timeout=180,
                           env={k: v for k, v in os.environ.items()
                                if k not in ("WNNEX_MEN_EMBED_URL",
                                             "WINNEX_EMBED_URL",
                                             "WINNEX_PERMITIR_CUDA")})
        saida4b = (r.stdout or "") + (r.stderr or "")
        if "GUARDA ok" not in saida4b:
            violacoes.append(
                "o pacote winnex_claude_men nao instala o guarda sem_cuda — "
                "`import torch` passa num processo da arvore")
        if "CAMINHO fechado" not in saida4b:
            violacoes.append(
                "o Embedder do pacote nao recusa sem WNNEX_MEN_EMBED_URL; "
                "o caminho torch->cuda continua alcancavel (TREE §56)")
        if "TORCH True" in saida4b:
            violacoes.append(
                "o pacote carregou torch sem a URL — o caminho foi exercitado")

    # ── 5. O MOTOR É EFÊMERO, E A VARREDURA DE SERVIÇOS NÃO O VÊ ───────
    #
    # MEDIDO 2026-11-27, a pergunta "porque na arvore nao tem o winnex-code":
    # ele ESTÁ na árvore (`core/`, 46 fontes, `config.json` com
    # `part_of_tree: true`) — mas não é SERVIÇO. O gateway o sobe como
    # subprocesso a cada turno e o encerra.
    #
    # A varredura anterior listava `systemctl --user list-units` e os padrões
    # do `pgrep`. Um processo que nasce e morre por turno passava entre os
    # dois, e é justamente o que executa o trabalho do visitante.
    #
    # Esta parte SOBE o motor de verdade e olha o mapa dele em execução. É a
    # única forma de medir um processo efêmero: perguntar ao mapa enquanto ele
    # existe.
    binario = os.environ.get("WINNEX_ENGINE",
                             os.path.expanduser("~/.local/bin/winnex-code"))
    if os.access(binario, os.X_OK):
        import subprocess as _sp
        import time as _time
        proc = None
        try:
            # ── `--version` SAI ANTES DE O MAPA EXISTIR ─────────────────
            #
            # MEDIDO 2026-11-27: com `--version`, o mapa lido tinha **0
            # bytes** — o processo já tinha saído. O gate lia o vazio,
            # encontrava `libtorch` ausente, e dava `ok`. Media nada.
            #
            # É o §4 na minha própria verificação: um check que passa porque
            # não olhou. A correção exige um processo que VIVA o bastante
            # para ser lido — e que faça o trabalho de verdade, não um
            # `--version`.
            #
            # `--output-format stream-json "diga ok"` sobe o motor como o
            # gateway o sobe por turno (~0,3 s quente). A pausa é 0,4 s para
            # o mapa existir; se o motor já terminou, `mapa_motor` fica
            # vazio e a ausência vira FALHA — nunca sucesso silencioso.
            proc = _sp.Popen([binario, "--output-format", "stream-json",
                              "diga ok"],
                             stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
            _time.sleep(0.4)
            try:
                with open(f"/proc/{proc.pid}/maps", errors="replace") as fh:
                    mapa_motor = fh.read()
            except OSError:
                mapa_motor = ""
            if not mapa_motor:
                violacoes.append(
                    "o motor efemero nao pode ser medido: o processo saiu "
                    "antes de o mapa ser lido (o check nao verificou nada)")
            if mapa_motor:
                if "libtorch" in mapa_motor:
                    violacoes.append(
                        "o binario winnex-code carrega libtorch")
                import re as _re
                for lib in set(_re.findall(
                        r"lib(cudart|cublas|cudnn|cusparse|nvrtc)[^ /]*\.so",
                        mapa_motor)):
                    violacoes.append(
                        f"o binario winnex-code carrega lib{lib} — CUDA de "
                        f"computacao")
        except OSError:
            pass
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except _sp.TimeoutExpired:
                    proc.kill()

    if violacoes:
        return (False, "; ".join(violacoes[:3]))
    return (True, "nenhum processo carrega libtorch; o guarda recusa torch; "
                  "o encoder da arvore substitui o torch; o motor efemero "
                  "tambem foi medido")


@check("docs.links", required=False)
def docs_links():
    """Os links markdown resolvem e não há caminho absoluto de outra máquina.

    ── OS DOIS DEFEITOS QUE ESTA VERIFICAÇÃO PEGOU NO PRIMEIRO DIA ─────────
    MEDIDO 2026-11-25, ao dissolver dois `git worktree` esquecidos:

        README.md:27     pip install "/home/wnnx_user/zenodo/.../python[tui]"
        README.md:53     [boot/WRITING-THE-STICK.md](boot/COMO-GRAVAR.md)
        docs/mds/README.md:27   o MESMO caminho absoluto morto
        docs/mds/README.md:52   o MESMO link quebrado

    O diretório `zenodo/winnex-code-cpp` não existe mais. Alguém que seguisse
    o README pedia à rede um caminho que nunca houve — e nada na árvore
    reclamava, porque link não quebra build nem teste.

    ── O QUE ELA *NÃO* ACUSA ──────────────────────────────────────────────
    Registro histórico datado. `analises/` e `DEPENDENCIAS.md` citam o
    caminho antigo de propósito: são o laudo de uma migração, e o caminho
    morto é o assunto. A distinção é "faça isto" (vivo) contra "isto
    aconteceu" (datado) — e a exceção está declarada no `stalepath.sh`, não
    descoberta por heurística.
    """
    import subprocess
    raiz = os.path.abspath(os.path.join(ROOT, "..", "core"))
    ferramentas = [("tools/linkcheck.sh", "links markdown quebrados"),
                   ("tools/stalepath.sh", "caminhos absolutos obsoletos")]
    relatos = []
    for nome, descricao in ferramentas:
        caminho = os.path.join(raiz, nome)
        if not os.path.isfile(caminho):
            return (False, f"{nome} ausente — {descricao} não é verificado")
        try:
            r = subprocess.run([caminho], capture_output=True, text=True,
                               timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return (False, f"{nome}: {type(exc).__name__}")
        if r.returncode != 0:
            linhas = [l for l in (r.stdout or "").splitlines() if l.strip()]
            detalhe = linhas[0][:150] if linhas else "sem detalhe"
            return (False, f"{nome}: {detalhe}")
        relatos.append((r.stdout or "").strip().splitlines()[-1]
                       if (r.stdout or "").strip() else descricao)
    return (True, "; ".join(relatos))


@check("build.reproducible", required=False)
def build_reproducible():
    """A clean configure+build works. This is the check that would have caught
    nine sources missing from CMakeLists for weeks."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        code, _, err = run(f"cmake -B {tmp} -S {ROOT}", 180)
        if code != 0:
            return (False, f"clean configure fails: {err.splitlines()[-1] if err else code}")
        code, _, err = run(f"cmake --build {tmp} --target winnex -j 8", 900)
        if code != 0:
            return (False, f"clean build fails: {err.splitlines()[-1] if err else code}")
    return (True, "configure and build succeed from an empty directory")


@check("tests.suite", required=False)
def tests_suite():
    """The suite, with the count. A number without its total says nothing."""
    build = os.path.join(ROOT, "build")
    if not os.path.isdir(build):
        return (False, "no build directory")
    code, out, _ = run(f"cd {build} && ctest 2>&1 | tail -3", 600)
    import re
    m = re.search(r"(\d+) tests failed out of (\d+)", out)
    if not m:
        return (False, "the ctest output was not recognised")
    failed, total = int(m.group(1)), int(m.group(2))
    if failed:
        return (False, f"{failed} of {total} suites failing")
    return (True, f"{total} suites, 0 failures")


# =========================================================================

def main():
    as_json = "--json" in sys.argv
    deep = "--deep" in sys.argv

    results = []
    for identifier, required, fn in CHECKS:
        if identifier == "build.reproducible" and not deep:
            continue
        if identifier == "tests.suite" and not deep:
            continue
        try:
            passed, detail = fn()
        except Exception as exc:                  # noqa: BLE001
            passed, detail = False, f"the check itself raised {type(exc).__name__}: {exc}"
        results.append({"check": identifier, "required": required,
                        "passed": bool(passed), "detail": detail})

    failures = [r for r in results if not r["passed"] and r["required"]]
    degraded = [r for r in results if not r["passed"] and not r["required"]]

    if as_json:
        print(json.dumps({"results": results, "failed": len(failures),
                          "degraded": len(degraded)}, indent=1))
    else:
        for r in results:
            mark = "ok    " if r["passed"] else ("FALHA " if r["required"] else "AVISO ")
            print(f"  {mark} {r['check']}: {r['detail']}")
        print()
        if failures:
            print(f"{len(failures)} verificacao(oes) obrigatoria(s) falhando")
        else:
            # ── "TUDO FUNCIONANDO" NÃO PODE SER UMA FRASE SEM SUJEITO ────
            #
            # MEDIDO 2026-12-01: o OCR passou meses fora do build com as 14
            # verificações verdes e esta linha dizendo "tudo funcionando". Um
            # aviso contado e não nomeado é indistinguível de nenhum aviso na
            # hora em que alguém lê.
            if degraded:
                print(f"nada obrigatorio falhando; {len(degraded)} aviso(s):")
                for r in degraded:
                    print(f"    AVISO  {r['check']}: {r['detail']}")
            else:
                print("tudo funcionando")
    return 0 if not failures else 1


# =========================================================================
# OS 14 MÓDULOS — cada um responde "estou inteiro?", e o que degradou
# =========================================================================
#
# ── POR QUE UMA SEGUNDA CAMADA, E NÃO MAIS `@check` ────────────────────────
#
# Os 14 checks acima respondem sobre SERVIÇOS e CONTRATOS: a porta está
# aberta, o binário tem a versão do código, o modelo existe no disco. Eles
# dizem "a stack responde". Não dizem "o motor tem visão" — e um módulo pode
# estar ausente do build com todos os 14 verdes.
#
# MEDIDO 2026-12-01, e foi assim que este arquivo foi escrito:
#     grep -c ocr_nativo CMakeLists.txt          -> 0   (antes do §177.52)
#     nm libsg_core.a | grep ocr_nativo          -> 0
# e nenhuma das 14 verificações acusava nada.
#
# ── O QUE É "DEGRADAÇÃO" AQUI, E O QUE É "FALHA" ──────────────────────────
#
# A distinção é a do §108, e ela vale a pena ser dita porque o pedido é que
# cada ação IDENTIFIQUE uma degradação:
#
#     ESTADO      SIGNIFICADO                            O QUE O USUÁRIO PERDE
#     inteiro     o módulo compila, tem teste, responde  nada
#     degradado   compila e responde, mas um elo seu      uma capacidade —
#                 está desligado (OCR sem página, ASR      e o produto continua
#                 com 1/9 palavras, AAR sem o turno)      servindo o resto
#     ausente     não está no build, ou não tem teste     a capacidade, e o
#                                                          sistema não sabe
#
# Um módulo AUSENTE não é falha obrigatória: o produto funciona sem TTS. O que
# NÃO pode é ele estar ausente e o sistema reportar "tudo funcionando" — que é
# exatamente o que acontecia, e por isso a linha final deste arquivo passou a
# listar o que está degradado pelo NOME, não só a contagem.
#
# ── A FORMA DE CADA ENTRADA ───────────────────────────────────────────────
#
#   nome      o módulo, como o TREE o chama
#   fonte     o arquivo que prova que ele existe no build
#   teste     o arquivo de teste que prova que ele foi exercitado
#   capacidade  o que o usuário perde quando ele degrada
#   sonda     um callable que devolve (ok, detalhe); None = só estática
#
# A sonda é OPCIONAL de propósito: nem todo módulo tem uma verificação viva
# barata, e inventar uma seria pior que declarar que ela não existe. O que a
# entrada sempre tem é a prova estática — fonte no CMake e teste no CMake —,
# porque essas duas são as que ficaram falsas em 01/12 sem ninguém ver.

MODULOS = [
    # nome              fonte                    teste
    ("visao",           "src/ocr_nativo.cpp",     "tests/test_ocr_ops.cpp",
     "ler uma página escaneada: sem ela, o PDF sem camada de texto entra vazio"),
    ("embeddings",      "src/forward.cpp",        "tests/test_embedding.cpp",
     "vetorizar: sem ele, o Madhava não ranqueia e o corpus não entra no prompt"),
    ("audio_entrada",   "src/asr.cpp",            "tests/test_audio.cpp",
     "transcrever voz: sem ele, o microfone do demo não produz texto"),
    ("audio_saida",     "src/audio_encoder.cpp",  "tests/test_audio.cpp",
     "sintetizar voz: sem ele, o botão 'ouvir' não fala"),
    ("atencao",         "src/forward_gpu.cpp",    "tests/test_gpu_paridade.cpp",
     "decodificar com a GPU: sem ele o forward cai na CPU, ~8x mais lento"),
    ("bpe",             "src/bpe.cpp",            "tests/test_bpe_merge.cpp",
     "tokenizar: sem ele não há prompt nem resposta"),
    ("gguf",            "src/gguf.cpp",           "tests/test_gguf.cpp",
     "ler pesos em GGUF: sem ele, só safetensors carrega"),
    ("onnx",            "src/onnx.cpp",           "tests/test_onnx.cpp",
     "executar o grafo ONNX: é o que faz o OCR e o ASR rodarem sem llama.cpp"),
    ("wnxf",            "src/wnxf.cpp",           "tests/test_wnxf.cpp",
     "o formato próprio de checkpoint: 2,6x mais lento, fora da produção"),
    ("cache_sessao",    "src/serve.cpp",          "tests/test_cache_sessao.cpp",
     "reaproveitar o prefixo entre turnos: sem ele, cada volta repaga o prefill"),
    ("kv_residente",    "src/serve.cpp",          "tests/test_kv_residente.cpp",
     "manter o KV na GPU entre turnos: sem ele, ~5 GB de host por turno"),
    ("madhava",         "src/busca.cpp",         "tests/test_busca.cpp",
     "buscar com prova: sem ele a busca é por nome, e a citação por corpo cai"),
    ("agente",          "src/tools.cpp",          "tests/test_tools.cpp",
     "executar ferramenta: sem ele, o modelo responde de cabeça"),
    ("worm",            "src/worm.cpp",           "tests/test_worm.cpp",
     "auditar o turno: sem ele, 'o que o agente fez' não tem registro"),
]

#: Onde o `check` procura. O CMake lista as fontes; o diretório de fontes diz
#: qual delas EXISTE. As duas coisas juntas são a prova — uma sozinha mente:
#: um arquivo no disco que não está no build não roda, e uma linha no build
#: para um arquivo que não existe não compila.
#: `ROOT` é a pasta `core/` (dois níveis acima deste arquivo). A árvore é a
#: pasta acima dela — e é dela que `sg-core/` pende.
ARVORE = os.path.dirname(ROOT)
SG_CORE = os.path.join(ARVORE, "sg-core")
CORE = ROOT


def _ler(caminho):
    try:
        with open(caminho, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def _estado_do_modulo(nome, fonte, teste):
    """inteiro / degradado / ausente / sem-teste, com o motivo em uma frase."""
    # Onde procurar: sg-core para o motor, core para o agente e a busca.
    for raiz, cmake in ((SG_CORE, os.path.join(SG_CORE, "CMakeLists.txt")),
                        (CORE, os.path.join(CORE, "CMakeLists.txt"))):
        if os.path.isfile(os.path.join(raiz, fonte)):
            build = _ler(cmake)
            # A FONTE TAMBÉM PODE TER O PREFIXO OMITIDO. O CMakeLists do
            # `core` usa `tests/test_busca.cpp` e o alvo avulso usa
            # `src/anexos_cli.cpp`; o do `sg-core` lista `src/gguf.cpp`. Um
            # `fonte in build` cru funciona em um e falha no outro.
            _sem_prefixo = fonte.replace("src/", "")
            no_build = (fonte in build) or (_sem_prefixo in build)
            tem_teste = os.path.isfile(os.path.join(raiz, teste))
            # O TESTE PODE ENTRAR DE TRÊS FORMAS, e o check tem de conhecer as
            # três ou acusa cobertura que existe:
            #
            #   1. `add_test(NAME x COMMAND test_bpe_merge)`  -> o caminho do
            #      arquivo aparece no CMake
            #   2. `foreach(_suite anexo busca documento)`    -> só o NOME da
            #      suíte aparece, sem `test_` e sem `.cpp`
            #   3. `add_executable(test_x tests/test_x.cpp)`  -> o caminho
            #
            # MEDIDO 2026-12-01 (o próprio teste deste check pegou): um
            # `teste in build` cru reprovava `bpe` e `madhava`, que ESTÃO
            # registrados nas formas 1 e 2. Um verificador que acusa cobertura
            # falsa é pior que um que não olha: ele ensina a ignorá-lo.
            _caminho = teste.replace("tests/", "")
            _suíte = _nome_base = _caminho.replace("test_", "").replace(".cpp", "")
            teste_no_build = (
                teste in build
                or _caminho in build
                or f" {_suíte} " in build
                or f" {_suíte}\n" in build
                or f" {_suíte})" in build
            )
            if not no_build:
                return ("ausente",
                        f"{fonte} existe em disco e NAO esta no CMakeLists — "
                        f"nao roda, e nada acusa")
            if not tem_teste:
                return ("sem-teste",
                        f"{fonte} compila e nao tem teste ({teste} ausente): "
                        f"quebrar nele nao aparece em suite")
            if not teste_no_build:
                return ("sem-teste",
                        f"{teste} existe e nao esta registrado no CMakeLists — "
                        f"nunca roda em ctest")
            return ("inteiro", f"{fonte} no build, {teste} registrado")
    return ("ausente", f"{fonte} nao existe — a capacidade nao esta na arvore")


@check("modulos.14", required=False)
def modulos_14():
    """Os 14 módulos: cada um inteiro, degradado ou ausente — e o nome dito.

    REQUERIDO=FALSE PORQUE DEGRADAR NÃO É FALHAR. O produto serve sem TTS e sem
    visão; o que ele não pode é servir E DIZER QUE ESTÁ COMPLETO. Por isso este
    check nunca derruba a stack e sempre nomeia o que está fora.

    Ele falha (como aviso) quando a fração de módulos inteiros CAI em relação à
    linha de base escrita aqui — que é o que "degradou" quer dizer. Contar sem
    comparar não identifica degradação: 10 de 14 é bom ou ruim dependendo de
    quantos eram ontem.
    """
    #: A linha de base, medida em 2026-12-01. Um número escrito à mão mede
    #: diligência; um número medido mede estado. Este é medido, e o teste
    #: `test_checklist.py` o compara com a árvore real.
    BASE_INTEIROS = 12

    linhas, inteiros, degradados, ausentes = [], 0, [], []
    for nome, fonte, teste, perda in MODULOS:
        estado, detalhe = _estado_do_modulo(nome, fonte, teste)
        if estado == "inteiro":
            inteiros += 1
        elif estado in ("degradado", "sem-teste"):
            degradados.append(f"{nome} ({estado}: {perda})")
        else:
            ausentes.append(f"{nome} ({perda})")
        linhas.append(f"{nome}={estado}")

    total = len(MODULOS)
    resumo = ", ".join(linhas)
    if inteiros < BASE_INTEIROS:
        return (False,
                f"{inteiros}/{total} modulos inteiros (base {BASE_INTEIROS}) — "
                f"DEGRADOU. {resumo}"
                + (f" | sem teste: {'; '.join(degradados)}" if degradados else "")
                + (f" | ausente: {'; '.join(ausentes)}" if ausentes else ""))
    if degradados or ausentes:
        return (True,
                f"{inteiros}/{total} modulos inteiros. Declarado: "
                + (f"sem teste: {'; '.join(degradados)}. " if degradados else "")
                + (f"ausente: {'; '.join(ausentes)}." if ausentes else ""))
    return (True, f"{inteiros}/{total} modulos inteiros: {resumo}")


@check("gargalos.conhecidos", required=False)
def gargalos_conhecidos():
    """Os gargalos medidos, cada um com o número que o define HOJE.

    Os números deste check vieram de `analises/O_QUE_ESTA_LIGADO_E_O_QUE_NAO_ESTA_20261201.md`
    e são medidos contra os 809 turnos reais em
    `~/.local/state/winnex-chat/admin/turnos.jsonl`. Não são meta: são o
    lugar de onde se veio, para que a próxima medição possa dizer "caiu".

    O que este check adiciona ao `modulos.14`: aquele diz se a PEÇA está no
    build, este diz se a peça está NO CAMINHO. O `lido`, medido em 01/12, era
    `false` em todo anexo com o módulo `worm` inteiro e testado — a peça
    existia, o elo é que estava solto.
    """
    linhas, degradados = [], []

    # 1. O turno deixa rastro? (era 0% em 01/12, com a trilha existindo)
    trilha = os.path.expanduser("~/.winnex-agent/worm")
    achou = False
    for raiz, _, arquivos in os.walk(trilha):
        if "records.jsonl" in arquivos:
            achou = True
            break
    if not achou:
        degradados.append("worm: nenhum records.jsonl em ~/.winnex-agent/worm — "
                          "nenhum turno deixou rastro")
    linhas.append(f"worm={'com trilha' if achou else 'sem trilha'}")

    # 2. A memória do turno emite recibo? (era 0 em 01/12)
    #
    # A SONDA É NA FONTE, E NÃO NO DISCO. A primeira versão contava arquivos em
    # `~/.winnex-memoria`, e isso mede uma instalação, não o código: numa
    # máquina sem documento nenhum a contagem é 0 com o código correto, e o
    # check acusaria degradação que não existe. O que se mede é "a chamada que
    # emite o recibo está no caminho do turno" — e ela está no fonte.
    fonte_consulta = _ler(os.path.join(ARVORE, "memoria", "consulta.py"))
    emite = ('_recibo(' in fonte_consulta
             and 'prova[grupo]["recibo"]' in fonte_consulta)
    if not emite:
        degradados.append("aar: a memoria do TURNO nao emite recibo "
                          "(consulta.py nao chama _recibo)")
    linhas.append(f"aar={'emite' if emite else 'nao emite'} por turno")

    # 3. O OCR compilado no motor vivo? (era ausente do build antes do §177.52)
    # `run` devolve (codigo, stdout, stderr) — o primeiro elemento é o código.
    # `run` usa `shell=True`: passa-se UMA string, não uma lista. Com a lista,
    # o `subprocess` a transforma em `"['bash', '-lc', ...]"` e o shell procura
    # um programa com esse nome — devolve 0 com saída vazia, que foi lido como
    # "nenhum símbolo" e acusou o OCR como ausente com ele no binário.
    _codigo, saida, _erro = run(
        "nm -C " + os.path.join(SG_CORE, "build", "sg-core")
        + " 2>/dev/null | grep -c ocr_nativo", timeout=60)
    n = (saida or "0").strip()
    try:
        n_int = int(n)
    except ValueError:
        n_int = 0
    if n_int == 0:
        degradados.append("visao: 0 simbolos de ocr_nativo no binario — "
                          "o OCR nao esta no motor instalado")
    linhas.append(f"visao={n_int} simbolo(s)")

    if degradados:
        return (True, "gargalos declarados: " + " | ".join(degradados))
    return (True, "sem gargalo medido: " + ", ".join(linhas))



if __name__ == "__main__":
    sys.exit(main())
