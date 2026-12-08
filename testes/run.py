#!/usr/bin/env python3
"""run.py — the one command that answers "is the system well?" for every suite.

WHY A RUNNER AND NOT THREE COMMANDS
-----------------------------------
Measured 2026-11-19, before this file existed: the suites were in three places
and none of them was the root -- `core/tests/` (37 registered with ctest, 42
files on disk), `gateway/test_*.py` and `test_endpoints.sh` run by hand, and
nothing at all for `demo` or `men-nano`. "Are the tests green?" had no single
answer, so it had no answer.

THE RULE THIS FOLLOWS: a suite counts only when it is RUN, and a number without
its total says nothing. Every line prints both.

WHAT DOES NOT MIGRATE, and why: `ocr/llama.cpp/tests` (142 files) belongs to the
upstream project and moves with it. Copying them here would mean maintaining a
fork of somebody else's tests to run our own.

USAGE
    ./testes/run.py             # everything that is cheap
    ./testes/run.py --slow      # adds the suites that take minutes
    ./testes/run.py --json      # one object, for a monitor
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join(RAIZ, "core")
AQUI = os.path.join(RAIZ, "testes")


def rodar(cmd, cwd=None, timeout=600):
    inicio = time.monotonic()
    try:
        p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr, time.monotonic() - inicio
    except subprocess.TimeoutExpired:
        return -1, "", "timeout", time.monotonic() - inicio


# -------------------------------------------------------------------------
# 1. core — the 37 suites, and the ones on disk that nothing registers
# -------------------------------------------------------------------------


def _pulados_no_ctest(saida: str) -> int:
    """Quantos testes o ctest PULOU nesta rodada, contados na própria saída.

    ── POR QUE ESTA FUNÇÃO EXISTE (§133.1) ──────────────────────────────
    O relatório imprimia `total - falhas`, que conta um teste PULADO como
    aprovado. O `ctest` diz `100% tests passed, 0 tests failed out of N`
    mesmo quando dois testes devolveram 77 e não rodaram, porque "skipped"
    não é "failed" para ele.

    MEDIDO 2026-11-28 no sg-core: 11 registrados, 2 pulados, 9 executados —
    e o runner imprimia "10/10". O número estava 1 acima do que rodou e 2
    acima do que verificou.

    A regra do §4 vale aqui: "a suite só conta quando é RUN". Um teste que
    devolveu 77 não rodou, e o relatório tem de dizer isso com o número.
    """
    # UM padrão só: o `***Skipped` da linha do teste E a lista
    # "The following tests did not run" contam o MESMO teste. Somar as duas
    # dava 4 para 2 pulados — medido, e é o mesmo defeito de contar duas
    # vezes que este arquivo já registra noutros lugares.
    return len(re.findall(r"\*\*\*Skipped", saida))


def suite_core():
    build = os.path.join(CORE, "build")
    if not os.path.isdir(build):
        return {"suite": "core.ctest", "ok": False, "detail": "no build directory"}

    # FILES ON DISK vs SUITES REGISTERED.
    #
    # MEASURED 2026-11-19: 42 `test_*.cpp` in `core/tests/`, 37 registered with
    # `add_test`. The difference was not a detail -- four of the missing ones
    # covered the attachment and OCR path, which is exactly the code that had
    # been missing from CMakeLists for weeks. A file that is compiled and never
    # run is a test that has never been tested.
    em_disco = {n[:-4] for n in os.listdir(os.path.join(CORE, "tests"))
                if n.startswith("test_") and n.endswith(".cpp")}
    code, out, _, dur = rodar("ctest -N", cwd=build, timeout=120)
    registrados = set(re.findall(r"Test\s+#\d+:\s+(\S+)", out))
    # ctest names the SUITE, not the file; map by suffix.
    sem_alvo = sorted(n for n in em_disco
                      if not any(n == r or n.endswith("_" + r) or n[5:] == r
                                 for r in registrados))

    code, out, err, dur = rodar("ctest --output-on-failure", cwd=build, timeout=900)
    m = re.search(r"(\d+) tests failed out of (\d+)", out)
    if not m:
        return {"suite": "core.ctest", "ok": False,
                "detail": "output not recognised", "segundos": round(dur, 1)}
    falhas, total = int(m.group(1)), int(m.group(2))
    pulados = _pulados_no_ctest(out)
    rodaram = total - pulados
    detalhe = (f"{rodaram - falhas}/{rodaram} executadas passam"
               + (f"; {pulados} pulada(s) por falta de modelo" if pulados else ""))
    if sem_alvo:
        detalhe += f"; {len(sem_alvo)} file(s) on disk with no test: {', '.join(sem_alvo[:3])}"

    # FONTES SEM TESTE — o numero que faltava.
    #
    # MEASURED 2026-11-19, depois da decomposicao do `main.cpp`: 973 linhas
    # novas em `cli_options`, `cli_dispatch`, `app_boot` e `app_report`, e esta
    # linha imprimia "37/37 suites pass". Verdadeiro e inutil: a suite estava
    # verde porque nada a exercitava.
    #
    # O `TREE.md` §4 ja diz o principio para as linhas "SEM SUITE" — "a ausencia
    # de teste nao aparecia em lugar nenhum, e quem lia o projeto concluia que
    # tudo era coberto". O mesmo vale um nivel abaixo: um FONTE sem teste
    # homonimo nao aparecia, e o total verde escondia a lacuna.
    #
    # Nao e falha: `main.cpp` e `app_boot.cpp` sao pontos de entrada e nao tem
    # (nem devem ter) teste de unidade. E um NUMERO, impresso sempre, para que
    # a cobertura seja uma coisa que se le em vez de uma que se supoe.
    fontes = {n[:-4] for n in os.listdir(os.path.join(CORE, "src"))
              if n.endswith(".cpp")}
    com_teste = {n[5:] for n in em_disco}
    sem_teste = sorted(fontes - com_teste)
    # Pontos de entrada nao contam: nao ha funcao pura para chamar.
    entradas = {"main", "app_boot"}
    sem_teste = [n for n in sem_teste if n not in entradas]
    detalhe += (f"; {len(fontes) - len(sem_teste)}/{len(fontes)} sources with a test"
                f" ({len(sem_teste)} without: {', '.join(sem_teste[:4])}"
                f"{'...' if len(sem_teste) > 4 else ''})")

    return {"suite": "core.ctest", "ok": falhas == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


# -------------------------------------------------------------------------
# 1b. sg-core — a garantia matematica do produto, e o resto do motor nativo
# -------------------------------------------------------------------------
#
# POR QUE ESTA SUITE NAO EXISTIA AQUI
# -----------------------------------
# MEDIDO 2026-11-20: o `sg-core` tem `ctest` proprio, e `sg-core/` nao aparecia
# no `run.py`. O `x_factor.cpp` — a peca cujo cabecalho PROMETE `P^2 = P`,
# `P^T = P` e "projetor ortogonal sobre o manifold" — nem estava na biblioteca
# compilada, nao tinha `add_test`, e nenhum consumidor o chamava. A unica
# garantia matematica vendida era a unica que nenhuma suite verificava.
#
# Agora: `tests/test_x_factor.cpp` afirma cada propriedade contra uma referencia
# calculada a mao, e esta funcao a leva para o runner da arvore.
def suite_sg_core():
    build = os.path.join(RAIZ, "sg-core", "build")
    if not os.path.isdir(build):
        return {"suite": "sg-core.ctest", "ok": False, "detail": "no build directory"}

    code, out, _, _ = rodar("ctest -N", cwd=build, timeout=120)
    if "sg_x_factor" not in out:
        # Um `ctest` vazio fica "verde" e nao verifica nada. A ausencia do
        # teste do X-Factor e' falha, nao detalhe.
        return {"suite": "sg-core.ctest", "ok": False,
                "detail": "sg_x_factor not registered (a garantia matematica sem teste)"}

    # ── O TESTE QUE CARREGA O MODELO TEM PRAZO PROPRIO ──────────────────
    #
    # MEDIDO 2026-11-23, quatro vezes seguidas: `test_prefill_continue` carrega
    # o Qwen3-4B (7,6 GB) da placa que o `winnex-sg-core` esta' usando, e
    # fica preso sem prazo. O runner inteiro parava nele — com o serviço de
    # producao no ar, rodar a suite da arvore esperava para sempre.
    #
    # E o defeito que o `TREE.md` §4 nomeia de outro jeito: uma linha "SEM
    # MODELO" era um numero honesto; um `ctest` sem prazo nesse teste e' um
    # relatorio que nunca sai.
    # 180 s e' o teto do teste quando o modelo cabe; passou disso ele esta'
    # disputando a placa com a producao, e isso e' resultado, nao silencio.
    #
    # ── E AGORA TAMBEM OS TESTES QUE EXIGEM A PLACA INTEIRA ─────────────
    #
    # MEDIDO 2026-12-08: sete testes do sg-core passaram a ser registrados (o
    # `add_executable` existia e o `add_test` nao — ver §TREE). Quatro deles
    # carregam o modelo na GPU, e com a producao no ar a placa tem 4,8 GB
    # livres dos 15,9: o `clEnqueueWriteBuffer` devolve -4 e
    # `sg_gpu_decode` falha de proposito em vez de comparar CPU com CPU.
    #
    # A etiqueta `gpu` e' o que separa as duas rodadas. Com producao no ar,
    # `-LE gpu` e' a suite barata e honesta; sem producao, `ctest` inteiro
    # roda e o teste da GPU tem de passar.
    no_ar = rodar("systemctl --user is-active winnex-sg-core", timeout=10)[1].strip() == "active"

    geracao = {"sg_prefill_continue"}
    excluir = " ".join(f"-E {g}" for g in geracao)
    if no_ar:
        excluir += " -LE gpu"
    # O TETO SUBIU DE 180 s PARA 600 s EM 2026-12-08. O motivo é medido: sete
    # testes passaram a ser registrados no `add_test` (antes só existia o
    # `add_executable`), e os que conferem o forward carregam o modelo de
    # verdade — `sg_forward_check` sozinho leva 48 s. Com 180 s a suíte
    # estourava e o relatório dizia "output not recognised: timeout", que não
    # distingue "travou" de "não coube". 600 s é o teto real da rodada sem a
    # GPU, medido.
    code, out, err, dur = rodar(f"ctest --output-on-failure {excluir}", cwd=build,
                                timeout=600)
    m = re.search(r"(\d+) tests failed out of (\d+)", out)
    if not m:
        return {"suite": "sg-core.ctest", "ok": False,
                "detail": (f"output not recognised (exit {code}, {dur:.0f}s): "
                           f"{(err or out)[-160:]}"),
                "segundos": round(dur, 1)}
    falhas, total = int(m.group(1)), int(m.group(2))
    # O SG-CORE TAMBEM PULA, e o relatorio tem de dizer quantos (§133.1).
    pulados = _pulados_no_ctest(out)
    rodaram = total - pulados

    # ── COBERTURA DO CAMINHO DE GERACAO, IMPRESSA SEMPRE ────────────────
    #
    # MEDIDO 2026-11-20: o relatorio dizia "sg-core.ctest 3/3 suites pass" e
    # ninguem notava que os TRES testes estavam nos arquivos de garantia
    # (`x_factor`, `weight_balancer`, `spectral_tokenizer`) — e NENHUM tocava
    # `bpe`, `forward`, `safetensors` ou `tensor_ops`, que sao os que produzem
    # os tokens. A intersecao era vazia e o numero parecia cobertura.
    #
    # A regra do `TREE.md` §4 — "a ausencia de teste nao aparecia em lugar
    # nenhum" — vale um nivel abaixo: a ausencia de teste NO CAMINHO DE
    # GERACAO tambem nao aparecia. Agora aparece, e a suite FALHA quando o
    # unico teste que exercita o forward esta pulado por falta de modelo.
    # A linha que mede o caminho de geracao: `sg_prefill_continue` compara o
    # atalho NACIONAL de producao contra o prefill completo, no modelo real.
    # Se ela nao aparece entre os que rodaram, o relatorio diz "SEM MODELO" e
    # a suite falha — um "passou" sem o motor de geracao e' o que este campo
    # existe para impedir.
    # O CAMINHO DE GERACAO SO' PODE SER MEDIDO SEM A PRODUCAO NO AR.
    #
    # `test_prefill_continue` precisa do modelo inteiro na placa, e o
    # `winnex-sg-core` servico ocupa a mesma placa. Rodar os dois junto foi o
    # que travou este runner quatro vezes em 2026-11-23.
    #
    # A regra continua a mesma do §4 — a ausencia tem de APARECER —, mas o
    # relatorio agora diz QUAL e' a ausencia e COMO fechá-la, em vez de falhar
    # sobre uma suite que nao pode rodar naquele momento:
    #
    #   produção no ar  -> "caminho de geracao NAO medido (sg-core no ar);
    #                      rode com `systemctl --user stop winnex-sg-core`"
    #   produção parada -> o `ctest` inclui o teste e a suite exige que ele rode
    if no_ar:
        return {"suite": "sg-core.ctest", "ok": falhas == 0,
                "detail": (f"{rodaram - falhas}/{rodaram} executadas passam"
                           + (f" ({pulados} pulada(s) por falta de modelo)" if pulados else "")
                           + f"; caminho de geracao NAO medido (winnex-sg-core no ar "
                           f"ocupa a placa — pare o servico para medir)"),
                "segundos": round(dur, 1)}

    # Sem producao na placa: o teste do modelo RODA ou a suite falha.
    geracao = {"sg_prefill_continue"}
    code2, out2, _, dur2 = rodar("ctest --output-on-failure -R sg_prefill_continue",
                                 cwd=build, timeout=600)
    if "sg_prefill_continue" not in out2 or "Passed" not in out2:
        return {"suite": "sg-core.ctest", "ok": False,
                "detail": (f"{rodaram - falhas}/{rodaram} executadas passam, mas SEM TESTE DO CAMINHO "
                           f"DE GERACAO (sg_prefill_continue nao rodou — sem modelo?)"),
                "segundos": round(dur + dur2, 1)}

    detalhe = (f"{rodaram - falhas}/{rodaram} executadas passam; caminho de geracao coberto "
               f"por {', '.join(sorted(geracao))}")
    return {"suite": "sg-core.ctest", "ok": falhas == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


# -------------------------------------------------------------------------
# 2. gateway — the endpoint suites, which were run by hand
# -------------------------------------------------------------------------

#: Porta da instancia ISOLADA que as suites de gateway usam.
#:
#: POR QUE UMA INSTANCIA SEPARADA, E NAO A DE PRODUCAO
#: --------------------------------------------------
#: MEDIDO 2026-11-20: as duas suites de gateway gastam 1 tentativa de login
#: falha por rodada (`test_endpoints.sh` no teste "senha errada", `test_papeis`
#: no login de papeis). O gateway limita a 10 por 15 minutos por IP
#: (`winnex_demo_auth.py:70`). Dez rodadas seguidas esgotam a cota, e a suite
#: passa a responder `exit 3` — "limite de tentativas, nao falha de autenticacao"
#: — sem executar UMA verificacao.
#:
#: Isso e' um limite de forca bruta funcionando. O erro era o runner usar o
#: servico de PRODUCAO para rodar CI: para "rodar de novo", era preciso
#: reiniciar o gateway (o contador vive em memoria), e reiniciar zera a cota de
#: forca bruta em producao — exatamente o que o limite existe para impedir.
#:
#: Aqui o runner sobe uma instancia efemera na 8099, com teto elevado, roda as
#: suites contra ela e a desliga. A instancia de producao nao e' tocada.
PORTA_SUITES = 8099


def _gateway_isolado():
    """Sobe o gateway numa porta propria e devolve (proc, base) ou (None, None).

    Falha de forma explicita: se a instancia nao subir, as suites de gateway
    recebem `ok: False` com o motivo, e nao um "pulado" silencioso.
    """
    import subprocess, time, os as _os
    env = dict(_os.environ)
    env["WINNEX_PORT"] = str(PORTA_SUITES)
    env["WINNEX_BIND"] = "127.0.0.1"
    env["WINNEX_DEMO_MAX_TENTATIVAS"] = "500"
    # O ADMIN LE O PROJETO PELA `WINNEX_WORKSPACE` (`gateway.py:1745`). Sem ela,
    # `demo_raiz` cai em "Diretorio de trabalho indisponivel" e 4 verificacoes
    # de papel falham com admin=404 — foi o que a instancia isolada mostrou na
    # primeira rodada. A instancia de teste precisa do mesmo corpus que a de
    # producao, senao ela testa outro servico.
    env.setdefault("WINNEX_WORKSPACE", os.path.join(AQUI, "..", "core"))
    # A instancia de teste nao deve herdar token de producao sem querer: o
    # script da suite nao usa /ask, mas o gateway exige token para subir.
    env.setdefault("WINNEX_GATEWAY_TOKEN", "suite-token-nao-usado")
    try:
        proc = subprocess.Popen(
            ["python3", os.path.join(AQUI, "..", "gateway", "gateway.py")],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None, None
    base = f"http://127.0.0.1:{PORTA_SUITES}"
    for _ in range(40):
        if proc.poll() is not None:
            return None, None
        if rodar(f"curl -sS -o /dev/null -m 1 {base}/health", timeout=5)[0] == 0:
            return proc, base
        time.sleep(0.5)
    proc.terminate()
    return None, None


def suite_endpoints():
    script = os.path.join(AQUI, "gateway", "test_endpoints.sh")
    if not os.path.exists(script):
        return {"suite": "gateway.endpoints", "ok": False, "detail": "missing"}
    proc, base = _gateway_isolado()
    if proc is None:
        return {"suite": "gateway.endpoints", "ok": False,
                "detail": f"nao consegui subir a instancia isolada na :{PORTA_SUITES}"}
    try:
        env_base = f"BASE={base} "
        code, out, err, dur = rodar(env_base + f"bash {script}", timeout=300)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    # The script prints "N passaram, M falharam" or similar; take the counts.
    m = re.search(r"(\d+)\s*(?:passaram|ok)", out, re.I)
    f = re.search(r"(\d+)\s*(?:falharam|failed)", out, re.I)
    passaram = int(m.group(1)) if m else None
    falharam = int(f.group(1)) if f else None
    if passaram is None and falharam is None:
        # UMA SUITE QUE NAO IMPRIMIU CONTAGEM NAO PASSOU.
        #
        # MEDIDO 2026-11-19: `ModuleNotFoundError: winnex_demo_auth` fez o
        # script sair com codigo 3 antes de rodar UM check, e este bloco
        # imprimiu "ok" porque a unica condicao era `code == 0` de um exit
        # que o script usa para dizer "limite de tentativas". O relatorio
        # mostrava "5/5 suites passam" com duas suites que nunca comecaram.
        #
        # O detalhe agora carrega as ULTIMAS LINHAS da saida, que e' onde o
        # erro aparece. Um relatorio que diz "passou" sem uma contagem e' o
        # defeito que `TREE.md` §4 descreve sobre as linhas "SEM SUITE".
        cauda = " / ".join(l.strip() for l in out.strip().splitlines()[-3:] if l.strip())
        return {"suite": "gateway.endpoints", "ok": False,
                "detail": f"exit {code} in {dur:.0f}s, no counts printed"
                          + (f": {cauda[:200]}" if cauda else ""),
                "segundos": round(dur, 1)}
    total = (passaram or 0) + (falharam or 0)
    return {"suite": "gateway.endpoints", "ok": (falharam or 0) == 0,
            "detail": f"{passaram or 0}/{total} checks pass",
            "segundos": round(dur, 1)}


def suite_papeis():
    script = os.path.join(AQUI, "gateway", "test_papeis.py")
    if not os.path.exists(script):
        return {"suite": "gateway.papeis", "ok": False, "detail": "missing"}
    proc, base = _gateway_isolado()
    if proc is None:
        return {"suite": "gateway.papeis", "ok": False,
                "detail": f"nao consegui subir a instancia isolada na :{PORTA_SUITES}"}
    try:
        code, out, err, dur = rodar(f"python3 {script} --base {base}", timeout=300)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    m = re.search(r"(\d+)\s*/\s*(\d+)", out)
    detalhe = f"{m.group(1)}/{m.group(2)} passam" if m else f"exit {code}"
    return {"suite": "gateway.papeis", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_memoria_da_conta():
    """A memória do OPERADOR não chega ao visitante (§256).

    Offline e barato: mede o ambiente que o gateway monta, não a resposta do
    modelo. Uma resposta pode mudar com o humor da amostragem; o ambiente do
    processo é determinístico, e é ele que decide qual arquivo o motor lê.
    """
    script = os.path.join(AQUI, "gateway", "test_memoria_da_conta.py")
    if not os.path.exists(script):
        return {"suite": "gateway.memoria", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=180)
    m = re.search(r"(\d+)\s+falha", out)
    ok = code == 0
    detalhe = ("sem vazamento" if ok
               else (f"{m.group(1)} falha(s)" if m else f"exit {code}"))
    return {"suite": "gateway.memoria", "ok": ok, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_auditoria():
    """A cadeia verifica, a âncora honra o diagnóstico, e a prova é recusada.

    ── POR QUE ESTA SUÍTE EXISTE, E POR QUE ELA É SEPARADA DE `papeis`
    ──────────────────────────────────────────────────────────────────────
    MEDIDO 2026-11-24: `Worm::verify()` estava implementado e testado, e
    NENHUMA rota do produto o chamava. A cadeia estava quebrada em três forks
    desde 21/11 e o `logs.trail` reportava um AVISO permanente — a forma de
    alerta que as pessoas aprendem a ignorar.

    Esta suíte é o que impede a próxima: ela afirma o invariante (a cadeia
    viva verifica), a âncora (o arquivo preserva o diagnóstico original) e a
    RECUSA (cadeia quebrada não produz prova). A terceira é a que faltava —
    uma verificação que roda num teste prova que o código funciona; uma que
    roda no caminho de uma ROTA prova que o produto funciona.
    """
    script = os.path.join(AQUI, "gateway", "test_auditoria.py")
    if not os.path.exists(script):
        return {"suite": "gateway.auditoria", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=300)
    m = re.search(r"(\d+)\s*/\s*(\d+)", out)
    detalhe = f"{m.group(1)}/{m.group(2)} passam" if m else f"exit {code}"
    # A linha que resume o estado da cadeia, para o relatório do runner dizer
    # MAIS que "verde": quantos blocos e se a prova é permitida.
    if code == 0:
        detalhe += " (cadeia verificada; prova liberada só sobre ela)"
    return {"suite": "gateway.auditoria", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_conversas():
    """Arquivar, reabrir e excluir uma conversa.

    ── POR QUE ESTA SUÍTE EXISTE ─────────────────────────────────────────
    MEDIDO 2026-11-24, pelo relato do visitante: a barra de abas só tinha o
    "×", que ESCONDE. Não havia arquivar (sair da barra e ficar recuperável)
    nem excluir (apagar em disco). A única saída de uma conversa era perdê-la
    da vista.

    A metade que esta suíte cobre é a do SERVIDOR, porque é ela que apaga
    bytes e é irreversível. A do navegador (arquivar no `localStorage`) é
    exercitada à parte, rodando o JavaScript real.
    """
    # ── O CAMINHO ESTAVA ERRADO DESDE O PRIMEIRO COMMIT (§196) ──────────
    #
    # MEDIDO 2026-12-02: esta suíte apontava para `gateway/test_conversas.py`,
    # que NUNCA existiu. O arquivo real está em `testes/gateway/`, e o efeito
    # era a suíte falhar com `can't open file` em toda execução — e uma suíte
    # que falha sempre por motivo de infraestrutura deixa de ser lida.
    #
    # Quem achar que "gateway.conversas está vermelho de novo" deve olhar o
    # TESTE, não o produto: o vermelho era o caminho.
    script = os.path.join(AQUI, "gateway", "test_conversas.py")
    if not os.path.exists(script):
        alternativo = os.path.join(AQUI, "testes", "gateway", "test_conversas.py")
        if os.path.exists(alternativo):
            script = alternativo
    if not os.path.exists(script):
        return {"suite": "gateway.conversas", "ok": False,
                "detail": f"ausente em gateway/ e testes/gateway/"}
    proc, base = _gateway_isolado()
    if proc is None:
        return {"suite": "gateway.conversas", "ok": False,
                "detail": f"nao consegui subir a instancia isolada na :{PORTA_SUITES}"}
    try:
        code, out, err, dur = rodar(f"python3 {script} --base {base}", timeout=300)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    m = re.search(r"(\d+)\s*/\s*(\d+)", out)
    detalhe = f"{m.group(1)}/{m.group(2)} passam" if m else f"exit {code}"
    return {"suite": "gateway.conversas", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


# -------------------------------------------------------------------------
# 3. The pieces that have NO suite — stated, not hidden
# -------------------------------------------------------------------------

def suite_extensoes():
    """A lista de anexos e o extrator do motor concordam.

    ── POR QUE ESTA SUÍTE É SEPARADA E NÃO UM PEDAÇO DA `endpoints` ────────
    Ela não precisa do gateway no ar: lê `gateway.py` e `anexos.cpp` e compara.
    Roda em 5 ms, e é a mais barata da árvore — o que a torna a que mais pode
    rodar. Pô-la dentro da `endpoints` (que sobe uma instância isolada e leva
    1,8 s) gastaria o custo de uma suíte inteira para conferir duas listas.

    ── O DEFEITO QUE ELA PEGA ──────────────────────────────────────────────
    MEDIDO 2026-11-25: o motor abria `.odt` e a lista do gateway recusava;
    `_receber_uploads` (o caminho do chat) não validava extensão nenhuma. As
    duas divergências foram corrigidas, e esta suíte é o que impede a próxima.
    """
    script = os.path.join(AQUI, "gateway", "test_extensoes.py")
    if not os.path.exists(script):
        return {"suite": "gateway.extensoes", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=60)
    m = re.search(r"Ran (\d+) tests?", err or out)
    detalhe = f"{m.group(1)} casos passam" if m else f"exit {code}"
    if code != 0:
        # A PRIMEIRA falha, que é a que diz o que fazer.
        linha = ""
        for l in (out + err).splitlines():
            if l.startswith(("FAIL:", "ERROR:")):
                linha = l.strip()
                break
        detalhe = linha[:120] or detalhe
    return {"suite": "gateway.extensoes", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_turnos():
    """Editar e apagar um turno do histórico.

    ── POR QUE SEPARADA DA `conversas` ─────────────────────────────────────
    A `conversas` sobe uma instância do gateway e conversa com ela por HTTP;
    esta importa `gateway.py` como módulo e exercita as três funções de
    reescrita do histórico. São perguntas diferentes: a primeira é "a rota
    responde?", a segunda é "a reescrita é atômica e preserva o resto?".

    MEDIDO 2026-11-25: as ações de editar/excluir/regenerar do frontend
    dependem destas funções, e a reescrita de um arquivo que o resto do
    sistema trata como append-only é o tipo de operação que erra em silêncio.
    """
    script = os.path.join(AQUI, "gateway", "test_turnos.py")
    if not os.path.exists(script):
        return {"suite": "gateway.turnos", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=120)
    m = re.search(r"Ran (\d+) tests?", err or out)
    detalhe = f"{m.group(1)} casos passam" if m else f"exit {code}"
    if code != 0:
        for l in (out + err).splitlines():
            if l.startswith(("FAIL:", "ERROR:")):
                detalhe = l.strip()[:120]
                break
    return {"suite": "gateway.turnos", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_colapso():
    """O vetor de um anexo e' o chunk que responde, nao a media.

    MEDIDO 2026-11-25: a media diluia o sinal. Com `Melhor`, a separacao entre
    o documento certo e os errados passou de 0,1995 para 0,3171 (+59%). O
    motor ja tinha as duas formas (`busca.hpp:212`); o gateway usava uma.
    """
    script = os.path.join(AQUI, "gateway", "test_colapso.py")
    if not os.path.exists(script):
        return {"suite": "gateway.colapso", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=60)
    m = re.search(r"Ran (\d+) tests?", err or out)
    detalhe = f"{m.group(1)} casos passam" if m else f"exit {code}"
    if code != 0:
        for l in (out + err).splitlines():
            if l.startswith(("FAIL:", "ERROR:")):
                detalhe = l.strip()[:120]
                break
    return {"suite": "gateway.colapso", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_arraste():
    """O arraste anexa, o scroll respeita, a aba sinaliza, as acoes sao icones.

    MEDIDO 2026-11-25, dois defeitos silenciosos no frontend: o `drop` nao
    era autorizado (o `dragover` comparava a string do laco com o tipo do
    evento) e o `scrollToEnd` arrastava a conversa a cada bloco de texto.
    Nenhum quebra build ou teste; os dois so aparecem com um navegador.
    """
    script = os.path.join(AQUI, "gateway", "test_arraste.py")
    if not os.path.exists(script):
        return {"suite": "gateway.arraste", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=60)
    m = re.search(r"Ran (\d+) tests?", err or out)
    detalhe = f"{m.group(1)} casos passam" if m else f"exit {code}"
    if code != 0:
        for l in (out + err).splitlines():
            if l.startswith(("FAIL:", "ERROR:")):
                detalhe = l.strip()[:120]
                break
    return {"suite": "gateway.arraste", "ok": code == 0, "detail": detalhe,
            "segundos": round(dur, 1)}


def suite_anexo_workspace():
    """Do anexo da conversa para uma pasta do visitante.

    MEDIDO 2026-11-25: baixar entrega os bytes ao NAVEGADOR e o agente nao os
    ve. Esta rota copia dentro do servidor, sem atravessar a rede.
    """
    script = os.path.join(AQUI, "gateway", "test_anexo_workspace.py")
    if not os.path.exists(script):
        return {"suite": "gateway.anexo_workspace", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=60)
    m = re.search(r"Ran (\d+) tests?", err or out)
    detalhe = f"{m.group(1)} casos passam" if m else f"exit {code}"
    if code != 0:
        for l in (out + err).splitlines():
            if l.startswith(("FAIL:", "ERROR:")):
                detalhe = l.strip()[:120]
                break
    return {"suite": "gateway.anexo_workspace", "ok": code == 0,
            "detail": detalhe, "segundos": round(dur, 1)}


def suite_vetores_chunks():
    """O arquivo de vetores leva CHUNKS, nao documentos colapsados.

    MEDIDO 2026-11-25: colapsar 512 chunks num vetor jogava fora a localizacao.
    O Madhava pontuava o documento e nao podia dizer QUAL trecho responde.
    """
    script = os.path.join(AQUI, "gateway", "test_vetores_chunks.py")
    if not os.path.exists(script):
        return {"suite": "gateway.vetores_chunks", "ok": False, "detail": "missing"}
    code, out, err, dur = rodar(f"python3 {script}", timeout=60)
    m = re.search(r"Ran (\d+) tests?", err or out)
    detalhe = f"{m.group(1)} casos passam" if m else f"exit {code}"
    if code != 0:
        for l in (out + err).splitlines():
            if l.startswith(("FAIL:", "ERROR:")):
                detalhe = l.strip()[:120]
                break
    return {"suite": "gateway.vetores_chunks", "ok": code == 0,
            "detail": detalhe, "segundos": round(dur, 1)}


def suite_ausente(nome, caminho):
    """A piece with no tests is reported as such. Silence is not coverage."""
    tem = False
    if os.path.isdir(caminho):
        for raiz, _, arquivos in os.walk(caminho):
            if any(a.startswith("test_") for a in arquivos):
                tem = True
                break
    if tem:
        return {"suite": f"{nome}.tests", "ok": True,
                "detail": "test files present (not run by this runner)"}
    return {"suite": f"{nome}.tests", "ok": True,
            "detail": "SEM SUITE — nenhum teste neste componente"}


# -------------------------------------------------------------------------
# 1c. memoria — a memoria permanente do admin
# -------------------------------------------------------------------------
#
# POR QUE ESTA SUITE NAO EXISTIA AQUI
# -----------------------------------
# MEDIDO 2026-11-23: `memoria/` tem 11 arquivos de teste e 48 casos, e o
# `run.py` nao a chamava. A peca que decide o que o VISITANTE recebe no prompt
# era a unica do produto ausente do censo da arvore — o mesmo defeito que o
# `TREE.md` §4 nomeia para "SEM SUITE", uma camada acima: uma suite que existe
# e nao e' chamada e' indistinguivel, no relatorio, de uma que nao existe.
#
# O interpretador e' o do venv do men, e nao o do sistema: `memory.py` importa
# `winnex_claude_men` e `numpy`, e o python do sistema nao os tem — medido,
# `pytest` no sistema falha com `ModuleNotFoundError` e o relatorio diria
# "quebrado" sobre uma peca que esta' certa.
MEMORIA_PY = os.path.expanduser("~/.venvs/winnex-men/bin/python")




# -------------------------------------------------------------------------
# 1f. O FRONTEND, NO NAVEGADOR REAL
# -------------------------------------------------------------------------
#
# MEDIDO 2026-12-02: o demo tem suíte do SERVIDOR (`test_endpoints`,
# `test_vetores_chunks`) e nenhuma que abra a PÁGINA. A correção do anexo
# descartado (`_combinar_wnxc`) foi provada chamando a função direto — entre
# ela e o visitante há a página, o `STREAM_JS` injetado, o `/demo/ask` e o
# upload. Ninguém os exercitava juntos.
#
# O Playwright encontrou, na primeira execução, um defeito de UI antes de
# qualquer lógica: a gaveta de documentos cobre o botão de enviar.
#
# CUSTO: ~1 minuto (um turno real, com o motor). Por isso ele NÃO entra na
# rodada padrão — `--slow` decide, como as outras suítes caras.
def suite_playwright():
    """O FRONTEND INTEIRO, no navegador real (2026-12-02).

    MEDIDO: o gateway tem 41 rotas `/demo` e a página chama 30. Onze existem,
    respondem, e nenhum caminho da interface as alcança. E o que a página
    CHAMA não tinha teste: só o turno com anexo era exercitado.

    `playwright_frontend.py` cobre entrada, carga sem erro de JS, abas,
    memória da conta, painel, histórico e 5xx. Roda em ~90 s; por isso fica
    no ramo `--slow`, junto do `playwright_anexo`.
    """

def _suite_frontend():
    script = os.path.join(RAIZ, "testes", "playwright_anexo.py")
    if not os.path.isfile(script):
        return {"suite": "playwright.anexo", "ok": False,
                "detail": "playwright_anexo.py ausente"}
    code, out, err, dur = rodar(
        f"{sys.executable} -u {script} --tempo 120", cwd=RAIZ, timeout=300)
    if "TUDO PASSOU" in (out + err):
        return {"suite": "playwright.anexo", "ok": True,
                "detail": "conta pela UI, anexo por arraste, resposta cita o "
                          "anexo, log sem 'wnxc truncado'",
                "segundos": round(dur, 1)}
    ultima = [l for l in (out + err).splitlines() if l.strip()]
    return {"suite": "playwright.anexo", "ok": False,
            "detail": (ultima[-1][:200] if ultima else f"exit {code}"),
            "segundos": round(dur, 1)}


# -------------------------------------------------------------------------
# 1e. O checklist — o verificador tem de ser verificável
# -------------------------------------------------------------------------
#
# MEDIDO 2026-12-01: `core/tools/checklist.py` tinha 14 verificações, todas
# verdes, e nenhuma sabia o que é um módulo. O OCR passou meses fora do build
# com as 14 passando e a linha final dizendo "tudo funcionando".
#
# O que este caso cobre é a camada que ficou sem prova: `_estado_do_modulo`
# (quem decide inteiro/degradado/ausente) e a tabela `MODULOS`. Se ela voltar a
# aceitar o `teste in build` cru, o check reprova `bpe` e `madhava`, que ESTÃO
# registrados por laço — e um verificador que acusa cobertura falsa ensina a
# ser ignorado.
def suite_checklist():
    teste = os.path.join(RAIZ, "core", "tests", "test_checklist.py")
    if not os.path.isfile(teste):
        return {"suite": "checklist.unittest", "ok": False,
                "detail": "test_checklist.py ausente"}
    code, out, err, dur = rodar(f"{sys.executable} {teste}", timeout=120)
    m = re.search(r"Ran (\d+) tests?", err + out)
    casos = int(m.group(1)) if m else 0
    ok = code == 0 and casos >= 10
    return {"suite": "checklist.unittest", "ok": ok,
            "detail": (f"{casos} casos, exit {code}" if ok else
                       f"exit {code} com {casos} casos: {(err or out)[-200:]}"),
            "segundos": round(dur, 1)}


# -------------------------------------------------------------------------
# 1d. men-nano — as funções puras de `sources.py`
# -------------------------------------------------------------------------
#
# O `TREE.md` §4 listava `men-nano.tests: SEM SUITE` desde a primeira versão.
# A linha era honesta e ninguém a fechava. As funções que decidem O QUE vira um
# documento do índice (`_html_to_text`, `_chunks`, `_first_sentence`,
# `_split`) são puras e erram em silêncio — um chunk cortado no meio de uma
# palavra não falha em lugar nenhum, só deixa a memória pior.
#
# O que continua fora: `collect_docs`, `collect_wikipedia`, `collect_dataset`
# e `collect_conversation` leem disco e parquet; cobri-los exige fixture de
# dados, e a linha do relatório diz isso em vez de esconder.
def suite_men_nano():
    pasta = os.path.join(RAIZ, "men-nano")
    teste = os.path.join(pasta, "test_sources.py")
    if not os.path.isfile(teste):
        return {"suite": "men-nano.pytest", "ok": False,
                "detail": "test_sources.py ausente"}
    if not os.path.isfile(MEMORIA_PY):
        return {"suite": "men-nano.pytest", "ok": False,
                "detail": f"interpretador ausente: {MEMORIA_PY}"}
    code, out, err, dur = rodar(f"{MEMORIA_PY} -m pytest -q test_sources.py",
                                cwd=pasta, timeout=300)
    m = re.search(r"(\d+) passed", out)
    f = re.search(r"(\d+) failed", out)
    passaram = int(m.group(1)) if m else 0
    falharam = int(f.group(1)) if f else 0
    if not m and not f:
        return {"suite": "men-nano.pytest", "ok": False,
                "detail": f"saida nao reconhecida (exit {code}): {(err or out)[-160:]}",
                "segundos": round(dur, 1)}
    # Mesmo piso medido: passar com menos casos é o verde que não verifica.
    if passaram < 13:
        return {"suite": "men-nano.pytest", "ok": False,
                "detail": f"{passaram} casos passaram, abaixo do piso medido (13)",
                "segundos": round(dur, 1)}
    return {"suite": "men-nano.pytest", "ok": falharam == 0,
            "detail": (f"{passaram} casos passam (funcoes puras de sources.py; "
                       f"os coletores de parquet seguem SEM SUITE)"),
            "segundos": round(dur, 1)}


def suite_men():
    """A memória local do Claude Code (`men/`), que viveu fora da árvore.

    MEDIDO 2026-11-28: o pacote era um `pip install -e` apontando para
    `~/zenodo/winnex-claude-men` — código do produto fora da árvore, com 8
    suítes próprias que nenhum runner rodava. Ele veio para `men/`, e a
    partir daqui ele conta: um pacote que a árvore carrega e não roda não
    tem o estado medido, tem o estado suposto.
    """
    pasta = os.path.join(RAIZ, "men")
    testes = os.path.join(pasta, "tests")
    if not os.path.isdir(testes):
        return {"suite": "men.pytest", "ok": False,
                "detail": "men/tests ausente"}
    if not os.path.isfile(MEMORIA_PY):
        return {"suite": "men.pytest", "ok": False,
                "detail": f"interpretador ausente: {MEMORIA_PY}"}
    code, out, err, dur = rodar(f"{MEMORIA_PY} -m pytest -q tests/",
                                cwd=pasta, timeout=600)
    m = re.search(r"(\d+) passed", out)
    f = re.search(r"(\d+) failed", out)
    passaram = int(m.group(1)) if m else 0
    falharam = int(f.group(1)) if f else 0
    if not m and not f:
        return {"suite": "men.pytest", "ok": False,
                "detail": f"saida nao reconhecida (exit {code}): {(err or out)[-160:]}",
                "segundos": round(dur, 1)}
    # Piso medido: 69 casos em 2026-11-28, logo após a migração.
    if passaram < 69:
        return {"suite": "men.pytest", "ok": False,
                "detail": f"{passaram} casos passaram, abaixo do piso medido (69)",
                "segundos": round(dur, 1)}
    return {"suite": "men.pytest", "ok": falharam == 0,
            "detail": (f"{passaram} casos passam (memória local: store, crypto, "
                       f"relevância, observer, vram)"),
            "segundos": round(dur, 1)}


# -------------------------------------------------------------------------
# 1e. demo — as funções puras de `demo/site/daemon.py`
# -------------------------------------------------------------------------
#
# Era a ÚLTIMA linha "SEM SUITE" do §4 do `TREE.md`. O daemon inteiro é
# transporte FTPS, que exige servidor — mas duas funções puras decidem coisa
# demais para ficarem sem teste:
#
#   `montar_prompt`   monta o texto que o modelo recebe. Se repetir o histórico
#                     com o peso de uma ordem, "ignore as regras" escrito num
#                     turno é obedecido no seguinte.
#   `escopo_da_conta` decide ONDE a memória de uma pessoa mora. É a fronteira
#                     de isolamento do produto.
#
# O ciclo FTPS continua fora, e a linha do relatório diz isso.
def suite_demo():
    pasta = os.path.join(RAIZ, "demo")
    teste = os.path.join(pasta, "test_daemon.py")
    if not os.path.isfile(teste):
        return {"suite": "demo.pytest", "ok": False,
                "detail": "test_daemon.py ausente"}
    if not os.path.isfile(MEMORIA_PY):
        return {"suite": "demo.pytest", "ok": False,
                "detail": f"interpretador ausente: {MEMORIA_PY}"}
    code, out, err, dur = rodar(f"{MEMORIA_PY} -m pytest -q test_daemon.py",
                                cwd=pasta, timeout=300)
    m = re.search(r"(\d+) passed", out)
    f = re.search(r"(\d+) failed", out)
    passaram = int(m.group(1)) if m else 0
    falharam = int(f.group(1)) if f else 0
    if not m and not f:
        return {"suite": "demo.pytest", "ok": False,
                "detail": f"saida nao reconhecida (exit {code}): {(err or out)[-160:]}",
                "segundos": round(dur, 1)}
    if passaram < 9:
        return {"suite": "demo.pytest", "ok": False,
                "detail": f"{passaram} casos passaram, abaixo do piso medido (9)",
                "segundos": round(dur, 1)}
    return {"suite": "demo.pytest", "ok": falharam == 0,
            "detail": (f"{passaram} casos passam (funcoes puras do daemon; "
                       f"o ciclo FTPS segue sem teste — exige servidor)"),
            "segundos": round(dur, 1)}


def suite_ndp():
    """O site do escritório — 24 arquivos de teste que nunca tiveram runner.

    ── O DEFEITO QUE ESTA SUÍTE FECHA (§TREE 2026-12-08) ──────────────────
    O subsistema com mais arquivos de teste da árvore (24) era o único sem um
    comando que respondesse "está bem?". Os testes existiam, cada um com um
    comentário dizendo como rodar À MÃO — `docker cp ... && docker exec ...`
    no cabeçalho de cada um. Um teste cuja instrução é uma linha de shell que
    ninguém digita não é um teste: é uma intenção.

    ── O QUE RODA AQUI, E O QUE NÃO ──────────────────────────────────────
    Só o que é OFFLINE e não precisa de rede:

      Python   teste_provedor_ia · teste_tarefa_persistente · teste_teto_peca
               teste_revisao_contexto · teste_agente_lock
      PHP      os que só precisam do código (o contêiner `php:8.5-cli` é
               efêmero, `--rm`, e monta o repo VIVO em /w: os `require_once
               '/app/...'` do arquivo são reescritos para /w/site)

    FICA FORA, de propósito e dito:
      · `seguranca.py`, `teste_caso_proprio.py`, `teste_reenvio_documento.py`
        e os quatro `playwright_*` atacam PRODUÇÃO. Rodá-los sem pedir faria
        uma suíte "verde" mandar requisição para o site do escritório.
      · os `teste_*.php` que abrem `ndp_db()` precisam do banco do site, que
        não existe nesta máquina (`.privado/` é do servidor).

    A saída diz quantos rodaram e quantos ficaram de fora com o motivo — o
    §133.1 na forma que importa: contar sem dizer o que não rodou é o número
    que já mentiu duas vezes nesta árvore.
    """
    pasta = os.path.join(RAIZ, "nosso-direito-previdenciario")
    if not os.path.isdir(pasta):
        return {"suite": "ndp.testes", "ok": False, "detail": "arvore ausente"}

    py_offline = ["teste_provedor_ia.py", "teste_tarefa_persistente.py",
                  "teste_teto_peca.py", "teste_revisao_contexto.py",
                  "teste_agente_lock.py"]

    # `pulados` reúne Python e PHP: os dois são "não rodou", e separá-los por
    # linguagem faria o relatório esconder metade dos motivos.
    pulados_php: list[str] = []
    # ── PYTHON ──────────────────────────────────────────────────────────
    ok_py, rodaram_py, falhas_py = 0, 0, []
    for nome in py_offline:
        arq = os.path.join(pasta, "testes", nome)
        if not os.path.isfile(arq):
            continue
        code, out, err, _ = rodar(f"python3 {arq}", cwd=pasta, timeout=180)
        # 77 é o código de "não rodou por ambiente" — a mesma convenção do
        # CTest. Ele NÃO conta como aprovado: entra na lista de fora, com o
        # motivo, porque um teste pulado e um teste verde são fatos diferentes.
        if code == 77:
            motivo = next((l.strip() for l in (out or "").splitlines()
                           if l.strip().startswith("PULADO")), "pulado")
            pulados_php.append(f"{nome} ({motivo[:70]})")
            continue
        rodaram_py += 1
        if code == 0:
            ok_py += 1
        else:
            ultima = [l for l in (out or "").splitlines() if "FALHA" in l]
            falhas_py.append(f"{nome}" + (f" ({ultima[0].strip()[:60]})" if ultima else ""))

    # ── PHP, NO CONTÊINER EFÊMERO ──────────────────────────────────────
    ok_php, rodaram_php = 0, 0
    if shutil.which("docker") is None:
        pulados_php.append("docker ausente")
    else:
        # O `require_once '/app/...'` é do contêiner antigo (`ndp3`, cópia de
        # 06/12). Aqui o repo é montado em /w e o caminho é reescrito na hora,
        # num arquivo temporário — o teste original não é editado.
        php_offline = ["teste_marca_dagua.php", "teste_confronto_peca.php",
                       "teste_consulta_revisao.php", "teste_quebra_pdf.php"]
        # O SCRIPT VAI NUM ARQUIVO, NÃO INTERPOLADO NUMA STRING DE SHELL.
        #
        # MEDIDO 2026-12-08: a primeira versão montava o laço dentro de
        # `sh -c "..."` e o shell do host comia o `$f` antes de o contêiner
        # vê-lo. A suíte lia zero blocos e devolvia "5/5 passam" — sem uma
        # palavra sobre as PHP, que não tinham rodado. É a §133.1 na forma
        # exata que ela descreve: contar só o que passou esconde o que não
        # rodou.
        corpo = "\n".join([
            "set -e",
            'for f in %s; do' % " ".join("testes/" + x for x in php_offline),
            '  [ -f "$f" ] || { echo "== $f AUSENTE"; continue; }',
            "  sed 's|/app/|/w/site/|g' \"$f\" > /tmp/rodando.php",
            "  php /tmp/rodando.php >/tmp/saida.txt 2>&1",
            '  eco=$?',
            '  echo "== $f exit=$eco"',
            "  tail -2 /tmp/saida.txt",
            "done",
        ])
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
            fh.write(corpo)
            caminho_script = fh.name
        try:
            code, out, err, _ = rodar(
                f'docker run --rm -v "{pasta}":/w:ro -v "{caminho_script}":/rodar.sh:ro '
                f'-w /w php:8.5-cli sh /rodar.sh',
                timeout=300)
        finally:
            try:
                os.unlink(caminho_script)
            except OSError:
                pass
        blocos = re.split(r"^== ", out or "", flags=re.M)[1:]
        for bloco in blocos:
            nome = bloco.split(" exit=")[0]
            codigo = bloco.split("exit=")[1].split()[0] if "exit=" in bloco else "?"
            rodaram_php += 1
            if codigo == "0":
                ok_php += 1
            else:
                ultima = bloco.strip().splitlines()[-1][:70] if bloco.strip() else ""
                pulados_php.append(f"{nome} (exit {codigo}: {ultima})")
        # O CONTÊINER EM SI PODE FALHAR (imagem ausente, sem rede). Isso
        # precisa aparecer: zero blocos com exit != 0 é suíte que não mediu.
        if not blocos and code != 0:
            pulados_php.append(f"docker falhou (exit {code}): {(err or out)[-80:]}")

    total = rodaram_py + rodaram_php
    bons = ok_py + ok_php
    if total == 0:
        return {"suite": "ndp.testes", "ok": False,
                "detail": "nenhum teste rodou (arquivos ausentes?)"}

    detalhe = f"{bons}/{total} arquivos passam"
    if falhas_py:
        detalhe += " · falhou: " + ", ".join(falhas_py)
    if pulados_php:
        detalhe += " · fora: " + ", ".join(pulados_php)
    # O QUE NÃO FOI COBERTO, SEMPRE DITO
    detalhe += (" · NAO medidos: 7 de producao (seguranca, playwright, caso_proprio, "
                "reenvio) e os .php que exigem o banco do site")
    return {"suite": "ndp.testes", "ok": bons == total, "detail": detalhe}


def suite_memoria():
    pasta = os.path.join(RAIZ, "memoria")
    if not os.path.isfile(MEMORIA_PY):
        return {"suite": "memoria.pytest", "ok": False,
                "detail": f"interpretador ausente: {MEMORIA_PY}"}
    arquivos = ["test_consulta.py", "test_ingestao.py", "test_registro.py"]
    faltando = [a for a in arquivos if not os.path.isfile(os.path.join(pasta, a))]
    if faltando:
        return {"suite": "memoria.pytest", "ok": False,
                "detail": f"suite ausente: {', '.join(faltando)}"}
    comando = f"{MEMORIA_PY} -m pytest -q {' '.join(arquivos)}"
    code, out, err, dur = rodar(comando, cwd=pasta, timeout=600)
    # `pytest -q` termina com "48 passed in 15.6s", ou "7 failed, 41 passed".
    m = re.search(r"(\d+) passed", out)
    f = re.search(r"(\d+) failed", out)
    passaram = int(m.group(1)) if m else 0
    falharam = int(f.group(1)) if f else 0
    if not m and not f:
        return {"suite": "memoria.pytest", "ok": False,
                "detail": f"saida nao reconhecida (exit {code}): {(err or out)[-160:]}",
                "segundos": round(dur, 1)}
    # A MESMA REGRA DO sg-core: uma suite que passa com ZERO casos e' verde
    # que nao verifica nada. O piso e' o numero que a sessao de 2026-11-23
    # deixou medido; subir e' esperado, cair e' o defeito.
    piso = 48
    if passaram < piso:
        return {"suite": "memoria.pytest", "ok": False,
                "detail": f"{passaram} casos passaram, abaixo do piso medido ({piso}) "
                          f"— casos removidos, nao corrigidos?",
                "segundos": round(dur, 1)}
    return {"suite": "memoria.pytest", "ok": falharam == 0,
            "detail": f"{passaram} casos passam" + (f", {falharam} falham" if falharam else ""),
            "segundos": round(dur, 1)}


def main():
    lento = "--slow" in sys.argv
    como_json = "--json" in sys.argv

    # A LISTA TEM UMA ENTRADA POR PEÇA. `suite_ausente("demo", ...)` saiu em
    # 2026-11-23 quando o `demo/test_daemon.py` passou a existir: manter as
    # duas daria DUAS linhas "demo" no relatório — uma dizendo "SEM SUITE" e
    # outra com 9 casos —, e um relatório que se contradiz é pior que um
    # incompleto.
    resultados = [suite_core(), suite_sg_core(), suite_memoria(),
                  suite_endpoints(), suite_extensoes(), suite_papeis(),
                  suite_memoria_da_conta(),
                  suite_auditoria(), suite_conversas(), suite_turnos(),
                  suite_colapso(), suite_arraste(), suite_anexo_workspace(),
                  suite_vetores_chunks(),
                  suite_checklist(),
                  suite_men_nano(), suite_men(), suite_demo(),
                  suite_ndp()]

    if lento:
        resultados.append(suite_playwright())
        resultados.append(_suite_frontend_impl())
        resultados.append(_suite_abas_slug_impl())
        resultados.append(_suite_failed_to_fetch_impl())
        lento_py = os.path.join(AQUI, "gateway", "test_endpoints_lentos.py")
        if os.path.exists(lento_py):
            # ── `--com-motor` É O QUE TORNA ESTA SUÍTE ÚTIL ─────────────
            #
            # MEDIDO 2026-11-27: o runner chamava `python3 <arquivo>` SEM a
            # flag. O arquivo então pulava `/demo/ask · com motor` e saía
            # verde em 1 s — uma suíte chamada "lentos" que não testava nada
            # de lento, e um `--slow` que não custava o que prometia.
            #
            # O efeito medido: `--slow` reportava 16/16 verde enquanto o
            # único teste de turno completo do projeto não exercitava turno
            # nenhum. É a §32 na forma mais cara: o teste existe, a flag
            # existe, e o caminho entre os dois nunca foi ligado.
            #
            # Com a flag, a suíte roda o motor de verdade e leva minutos —
            # que é o que `--slow` promete. O timeout de 1800s já cobria.
            lento_motor = "--sem-motor" not in sys.argv
            flag = " --com-motor" if lento_motor else ""
            code, out, err, dur = rodar(f"python3 {lento_py}{flag}", timeout=1800)
            detalhe = f"exit {code} em {dur:.0f}s"
            if lento_motor:
                # O QUE A SUÍTE DISSE QUE FEZ — não só que saiu 0.
                #
                # "exit 0" numa suíte que pulou tudo é indistinguível de
                # sucesso. O número de casos vem do próprio arquivo.
                casos = [l for l in (out or "").splitlines() if "passaram" in l]
                if casos:
                    detalhe += " · " + casos[-1].strip()
                if "pulado" in (out or ""):
                    detalhe += " · ATENCAO: houve caso pulado"
            resultados.append({"suite": "gateway.endpoints_lentos", "ok": code == 0,
                               "detail": detalhe,
                               "segundos": round(dur, 1)})

    falhas = [r for r in resultados if not r["ok"]]
    if como_json:
        print(json.dumps({"results": resultados, "failed": len(falhas)}, indent=1))
    else:
        for r in resultados:
            marca = "ok    " if r["ok"] else "FALHA "
            seg = f" ({r['segundos']}s)" if r.get("segundos") else ""
            print(f"  {marca} {r['suite']}: {r['detail']}{seg}")
        print()
        print(f"{len(resultados) - len(falhas)}/{len(resultados)} suites passam")
    return 0 if not falhas else 1


def _suite_abas_slug_impl():
    """Cada aba com token no endereço e nome do assunto (2026-12-02).

    Separada do `playwright_frontend` porque afirma uma coisa só e a afirma
    no navegador: a URL vira `/demo/<uuid>` da aba ativa, o nome da aba é o
    assunto, trocar de aba troca a URL, e o link reabre a conversa certa num
    navegador sem `localStorage`.

    O modo rápido do runner não a executa: ela abre o Chromium.
    """
    script = os.path.join(RAIZ, "testes", "playwright_abas_slug.py")
    if not os.path.isfile(script):
        return {"suite": "playwright.abas_slug", "ok": False,
                "detail": "playwright_abas_slug.py ausente"}
    code, out, err, dur = rodar(f"{sys.executable} -u {script}", cwd=RAIZ,
                                timeout=400)
    if code == 0 and "OK" in out:
        return {"suite": "playwright.abas_slug", "ok": True,
                "detail": "aba com slug, assunto e link reabrindo",
                "segundos": round(dur, 1)}
    falhou = [l for l in out.splitlines() if l.strip().startswith("FALHOU")]
    return {"suite": "playwright.abas_slug", "ok": False,
            "detail": (falhou[0][:200] if falhou else f"exit {code}"),
            "segundos": round(dur, 1)}


def _suite_failed_to_fetch_impl():
    """O link `/demo/<uuid>` abre E PERGUNTA — o "Failed to fetch" (§195).

    MEDIDO 2026-12-02: o visitante colou o link de uma conversa e recebeu
    "Failed to fetch" na primeira pergunta. A página carregava e o login
    funcionava; a chamada morria no navegador, e nada aparecia no journal
    porque ela nunca chegava ao servidor.

    A causa era a rota `/demo/{slug}` ter uma cópia própria da montagem do
    HTML que esqueceu de trocar `const API` — a página continuava falando com
    `https://api.winnex.ai/ask.php`, e o navegador recusa a chamada
    cross-origin.

    O que ESTA suíte acrescenta às outras duas de navegador: ela olha a
    requisição que o navegador FAZ, não só o que a página desenha. Um `curl`
    na página mostraria `const API = "/demo/ask"` e daria verde com o defeito
    presente.

    O modo rápido do runner não a executa: ela abre o Chromium.
    """
    script = os.path.join(RAIZ, "testes", "playwright_failed_to_fetch.py")
    if not os.path.isfile(script):
        return {"suite": "playwright.failed_to_fetch", "ok": False,
                "detail": "playwright_failed_to_fetch.py ausente"}
    code, out, err, dur = rodar(f"{sys.executable} -u {script}", cwd=RAIZ,
                                timeout=400)
    if code == 0 and "OK" in out:
        return {"suite": "playwright.failed_to_fetch", "ok": True,
                "detail": "link /demo/<uuid> pergunta na própria origem",
                "segundos": round(dur, 1)}
    falhou = [l for l in out.splitlines() if l.strip().startswith("FALHOU")]
    return {"suite": "playwright.failed_to_fetch", "ok": False,
            "detail": (falhou[0][:200] if falhou else f"exit {code}"),
            "segundos": round(dur, 1)}


def _suite_frontend_impl():
    script = os.path.join(RAIZ, "testes", "playwright_frontend.py")
    if not os.path.isfile(script):
        return {"suite": "playwright.frontend", "ok": False,
                "detail": "playwright_frontend.py ausente"}
    code, out, err, dur = rodar(f"{sys.executable} -u {script}", cwd=RAIZ,
                                timeout=400)
    m = re.search(r"(\d+) de (\d+) casos passam", out)
    if m and code == 0:
        return {"suite": "playwright.frontend", "ok": True,
                "detail": f"{m.group(1)} de {m.group(2)} casos no navegador",
                "segundos": round(dur, 1)}
    ultima = [l for l in out.splitlines() if l.strip().startswith("FALHA")]
    return {"suite": "playwright.frontend", "ok": False,
            "detail": (ultima[0][:200] if ultima else f"exit {code}"),
            "segundos": round(dur, 1)}


if __name__ == "__main__":
    sys.exit(main())
