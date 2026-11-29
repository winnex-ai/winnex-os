"""
winnex_demo_auth — contas, sessões e portão do demo
===================================================

POR QUE ESTE MÓDULO EXISTE
--------------------------
O gateway servia a página do demo e injetava no HTML um token efêmero. Qualquer
pessoa que carregasse a página recebia um — sem se identificar, sem limite por
pessoa, e sem rastro de quem consumiu o motor. Para uma demonstração pública
isso é um endereço aberto com um contador na porta.

Este módulo aplica a política que o `auth.php` do demo já usava (bcrypt,
token guardado como sha256, limite de tentativas), adaptada a um serviço
Python que é também quem paga a conta do provedor:

| dado | como é guardado | por quê |
|---|---|---|
| senha | `bcrypt` com sal por conta | o texto nunca toca o disco, e um vazamento do arquivo não devolve senha |
| token de sessão | **sha256** apenas | o valor em claro só existe no cookie do navegador; quem ler o arquivo não vira o dono |
| assinatura do cookie | HMAC-SHA256 com segredo do serviço | impede forjar uma sessão editando o cookie |
| e-mail | normalizado (minúsculo, aparado) | `Fulano@x.com` e `fulano@x.com` são a mesma conta |

O QUE ESTE MÓDULO NÃO FAZ, E É HONESTO DIZER
--------------------------------------------
- **Não confirma e-mail.** Não há SMTP configurado aqui; um cadastro é aceito
  no ato. O `auth.php` de produção faz a confirmação — este módulo é o que o
  gateway consegue fazer com o que tem.
- **Não é OAuth.** Não há FedCM nem provedor externo.
- **O arquivo de contas é um JSONL local.** Para um demo é suficiente; para
  produção, um banco com transação.

O que ele garante, e é o que foi pedido: **para conversar com o agente, é
preciso ter uma conta; a sessão é assinada; o token não é adivinhável; e cada
conta tem o seu teto.**
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

import bcrypt

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
ARQUIVO_CONTAS = Path(os.getenv(
    "WINNEX_DEMO_CONTAS",
    str(Path.home() / ".local" / "state" / "winnex-chat" / "contas.jsonl"),
))
ARQUIVO_SESSOES = Path(os.getenv(
    "WINNEX_DEMO_SESSOES",
    str(Path.home() / ".local" / "state" / "winnex-chat" / "sessoes.jsonl"),
))
# O segredo que assina o cookie. Sem ele, cada mensagem de erro é clara: um
# segredo vazio faria toda sessão ser forjável, que é pior que não ter sessão.
ARQUIVO_SEGREDO = Path(os.getenv(
    "WINNEX_DEMO_SEGREDO",
    str(Path.home() / ".config" / "winnex-demo" / "cookie.secret"),
))

COOKIE = "winnex_sessao"
VALIDADE_S = int(os.getenv("WINNEX_DEMO_SESSAO_S", str(7 * 86400)))  # 7 dias
MAX_TENTATIVAS = int(os.getenv("WINNEX_DEMO_MAX_TENTATIVAS", "10"))
JANELA_TENTATIVAS_S = 15 * 60
MIN_SENHA = 8
MAX_SENHA = 200
# Teto por conta. A cota global é o que protege a fatura; esta é o que impede
# uma conta só (criada em 10 segundos) de consumir o dia de todos.
TETO_POR_CONTA_DIA = int(os.getenv("WINNEX_DEMO_TETO_CONTA", "60"))

# POR QUE SEM REGEX
# ----------------
# O backend do Winnex não carrega expressão regular. Esta validação rodava com
# um padrão compilado; escrita como três testes explícitos ela é mais legível,
# mais estrita onde o regex era frouxo, e não depende de um motor de regex
# para decidir se um e-mail entra.
_ESPACO_OU_VAZIO = frozenset(" \t\n\r\f\v")


def _email_valido(email: str) -> bool:
    """Uma parte local, um @, um domínio com ponto e TLD de 2+ caracteres.

    O padrão anterior (``^[^@\s]+@[^@\s]+\.[^@\s]{2,}$``) aceitava
    exatamente esta forma. A diferença está nos casos de borda: ``$`` casava
    antes de um newline final, então ``"a@b.co\n"`` passava. Aqui não passa —
    e um e-mail com newline no meio é tentativa de injeção, não dado.
    """
    if not email or len(email) > 254:
        return False
    if "@" not in email:
        return False
    local, _, dominio = email.rpartition("@")
    if not local or not dominio:
        return False
    # Um só @ em cada lado: o rpartition já garantiu um separador; um segundo
    # @ na parte local tornaria o endereço ambíguo.
    if "@" in local or "@" in dominio:
        return False
    for c in email:
        if c in _ESPACO_OU_VAZIO:
            return False
    # O domínio precisa de um ponto com algo antes e TLD de 2+.
    rotulo, _, tld = dominio.rpartition(".")
    return bool(rotulo) and len(tld) >= 2

# ---------------------------------------------------------------------------
# PAPÉIS — o que cada conta pode fazer
# ---------------------------------------------------------------------------
# O motor trabalha em quatro modos (docs/MODES.md), e o foundation do
# diretório escolhe um. O controlador pode impor outro por `WNNEX_FORCE_MODE`,
# que o binário valida e recusa se desconhecido (`main.cpp:1242`).
#
# Aqui a escolha é por PAPEL da conta:
#
#   admin  → `device`: o agente roda nesta máquina, sob bubblewrap e a raiz
#            permitida. É o modo mais poderoso — alcança o hardware, os
#            arquivos do projeto como estão, o que já está instalado.
#   user   → `container`: container descartável montado só no projeto. O
#            diretório é o mesmo; o que muda é que tudo o que ele instalar,
#            escrever em /usr ou deixar em ~/.cache morre com a caixa.
#
# Esta é a fronteira que separa o operador do visitante. Um `user` não deve
# conseguir `WNNEX_FORCE_MODE=device` nem por engano nem por edição do cookie:
# o papel vem do arquivo de contas, que é do serviço, e não do cliente.
PAPEIS = {"admin": "device", "user": "container"}
PAPEL_PADRAO = "user"

_tentativas: dict[str, list[float]] = {}


# ---------------------------------------------------------------------------
# Segredo do cookie
# ---------------------------------------------------------------------------
def segredo() -> bytes:
    """Lê (ou cria) o segredo que assina o cookie, em arquivo 0600."""
    try:
        valor = ARQUIVO_SEGREDO.read_text().strip()
        if valor:
            return valor.encode()
    except OSError:
        pass
    novo = secrets.token_hex(32)
    ARQUIVO_SEGREDO.parent.mkdir(parents=True, exist_ok=True)
    ARQUIVO_SEGREDO.write_text(novo)
    os.chmod(ARQUIVO_SEGREDO, 0o600)
    return novo.encode()


def assinar(conteudo: str) -> str:
    return hmac.new(segredo(), conteudo.encode(), hashlib.sha256).hexdigest()


def selar(dados: dict) -> str:
    """Serializa e assina. O cookie carrega só e-mail e validade."""
    bruto = base64.urlsafe_b64encode(
        json.dumps(dados, separators=(",", ":")).encode()
    ).decode()
    return bruto + "." + assinar(bruto)


def abrir(cookie: str) -> dict | None:
    """Verifica a assinatura e devolve o conteúdo, ou None se foi forjado."""
    if not cookie or "." not in cookie:
        return None
    bruto, _, assinatura = cookie.rpartition(".")
    # compare_digest: uma comparação com `==` vaza, pelo tempo, quantos bytes
    # iniciais estavam certos.
    if not hmac.compare_digest(assinar(bruto), assinatura):
        return None
    try:
        dados = json.loads(base64.urlsafe_b64decode(bruto.encode()))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(dados, dict):
        return None
    if float(dados.get("exp", 0)) < time.time():
        return None
    return dados


# ---------------------------------------------------------------------------
# Validação de entrada
# ---------------------------------------------------------------------------
def normalizar_email(email: str) -> str:
    return (email or "").strip().lower()


def email_valido(email: str) -> bool:
    return _email_valido(email)


def senha_valida(senha: str) -> tuple[bool, str]:
    if len(senha) < MIN_SENHA:
        return False, f"A senha precisa de pelo menos {MIN_SENHA} caracteres."
    if len(senha) > MAX_SENHA:
        return False, f"A senha pode ter no máximo {MAX_SENHA} caracteres."
    return True, ""


def _hash_senha(senha: str) -> str:
    return bcrypt.hashpw(senha.encode(), bcrypt.gensalt()).decode()


def _conferir_senha(senha: str, guardado: str) -> bool:
    try:
        return bcrypt.checkpw(senha.encode(), guardado.encode())
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Contas (JSONL)
# ---------------------------------------------------------------------------
def _ler_jsonl(caminho: Path) -> list[dict]:
    registros = []
    try:
        with caminho.open(encoding="utf-8") as fh:
            for linha in fh:
                linha = linha.strip()
                if not linha:
                    continue
                try:
                    registros.append(json.loads(linha))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return registros


def _anexar(caminho: Path, registro: dict) -> None:
    # 0700 no diretório e 0600 no arquivo: o hash da senha e o sha256 do token
    # são derivados de credencial, e num arquivo 0664 qualquer usuário do
    # sistema os lê. Medido em 2026-11-15: nasceram 0664 com o umask padrão.
    caminho.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    criado = not caminho.exists()
    with caminho.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(registro, ensure_ascii=False) + "\n")
    if criado:
        os.chmod(caminho, 0o600)


def _gravar_tudo(caminho: Path, registros: list[dict]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(".tmp")
    with temporario.open("w", encoding="utf-8") as fh:
        for registro in registros:
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")
    os.chmod(temporario, 0o600)
    temporario.replace(caminho)


def achar_conta(email: str) -> dict | None:
    for conta in _ler_jsonl(ARQUIVO_CONTAS):
        if conta.get("email") == email:
            return conta
    return None


#: O motivo de "já existe", como CONSTANTE e não como string solta.
#:
#: Quem chama precisa distinguir esta falha das outras: e-mail já cadastrado
#: não é tentativa de adivinhar credencial, e não deve consumir o limite de
#: força bruta (ver o comentário em `tentativa_permitida`). Comparar o texto
#: da mensagem funcionaria hoje e quebraria na primeira vez que alguém
#: corrigisse a redação.
MOTIVO_JA_EXISTE = "Já existe uma conta com este e-mail."


def criar_conta(email: str, senha: str) -> tuple[bool, str]:
    email = normalizar_email(email)
    if not email_valido(email):
        return False, "E-mail inválido."
    ok, motivo = senha_valida(senha)
    if not ok:
        return False, motivo
    if achar_conta(email):
        # A mensagem é a mesma de sucesso para não revelar quem tem conta.
        # Quem chama decide o que mostrar; aqui devolvemos o motivo real para
        # o log e um genérico para a tela.
        return False, MOTIVO_JA_EXISTE
    _anexar(ARQUIVO_CONTAS, {
        "email": email,
        "senha": _hash_senha(senha),
        # Cadastro público nasce `user`. Virar `admin` é ato do operador,
        # feito no arquivo — nunca por uma requisição.
        "papel": PAPEL_PADRAO,
        "criado": int(time.time()),
        "led": secrets.token_hex(4),
    })
    return True, ""


def papel_de(email: str) -> str:
    """O papel da conta. Conta sem papel (arquivo antigo) é `user`."""
    conta = achar_conta(normalizar_email(email))
    if not conta:
        return PAPEL_PADRAO
    papel = str(conta.get("papel", PAPEL_PADRAO))
    return papel if papel in PAPEIS else PAPEL_PADRAO


def modo_do_papel(papel: str) -> str:
    """O modo de inferência que este papel usa."""
    return PAPEIS.get(papel, PAPEIS[PAPEL_PADRAO])


def definir_papel(email: str, papel: str) -> tuple[bool, str]:
    """Muda o papel de uma conta. Só o operador chama isto (CLI)."""
    if papel not in PAPEIS:
        return False, f"papel inválido: {papel}. Aceitos: {', '.join(PAPEIS)}"
    registros = _ler_jsonl(ARQUIVO_CONTAS)
    achou = False
    for registro in registros:
        if registro.get("email") == normalizar_email(email):
            registro["papel"] = papel
            achou = True
    if not achou:
        return False, "conta não encontrada"
    _gravar_tudo(ARQUIVO_CONTAS, registros)
    return True, ""


def conferir_login(email: str, senha: str) -> bool:
    conta = achar_conta(normalizar_email(email))
    if not conta:
        # Mesmo custo de bcrypt de uma conta real: sem isto, "conta inexistente"
        # responde rápido e "senha errada" responde devagar — e a diferença
        # enumera os e-mails cadastrados.
        _conferir_senha(senha, "$2b$12$" + "x" * 53)
        return False
    return _conferir_senha(senha, conta.get("senha", ""))


# ---------------------------------------------------------------------------
# Limite de tentativas (por IP)
# ---------------------------------------------------------------------------
# O LIMITE EXISTE CONTRA ADIVINHAÇÃO DE CREDENCIAL. Nem toda falha é isso.
#
# MEDIDO 2026-11-17: as suítes de teste gastavam o limite em 2 execuções, e a
# causa não era brute-force — era `criar_conta` devolvendo `False` para um
# e-mail que JÁ EXISTE. Isso não é tentativa de adivinhar nada: é uma operação
# legítima (o cliente tentou cadastrar, o e-mail já era dele) que o gateway
# tratava igual a "senha errada".
#
# A distinção importa porque as duas situações pedem respostas opostas:
#
#   SENHA ERRADA      → pode ser força bruta. Conta, e o limite segura.
#   E-MAIL JÁ EXISTE  → não pode ser força bruta (não revela senha nenhuma,
#                       e o atacante que quer descobrir quem tem conta
#                       precisa de muitas tentativas COM e-mails diferentes —
#                       que o limite não pegaria de qualquer forma, porque
#                       cada e-mail novo é um cadastro bem-sucedido).
#
# Contar o segundo caso quebrava o uso normal (a suíte, e qualquer cliente que
# reenvie um cadastro) sem proteger contra nada.
def tentativa_permitida(ip: str) -> bool:
    agora = time.time()
    fila = [t for t in _tentativas.get(ip, []) if agora - t < JANELA_TENTATIVAS_S]
    _tentativas[ip] = fila
    return len(fila) < MAX_TENTATIVAS


def registrar_tentativa(ip: str) -> None:
    _tentativas.setdefault(ip, []).append(time.time())


# ---------------------------------------------------------------------------
# Sessões
# ---------------------------------------------------------------------------
def nova_sessao(email: str) -> str:
    """Cria o token de sessão. O disco guarda só o sha256 dele."""
    token = secrets.token_urlsafe(32)
    _anexar(ARQUIVO_SESSOES, {
        "token": hashlib.sha256(token.encode()).hexdigest(),
        "email": email,
        "ts": int(time.time()),
    })
    return token


def sessao_valida(token: str) -> str | None:
    """Devolve o e-mail da sessão, ou None."""
    if not token or len(token) < 32:
        return None
    alvo = hashlib.sha256(token.encode()).hexdigest()
    agora = time.time()
    for sessao in _ler_jsonl(ARQUIVO_SESSOES):
        if not hmac.compare_digest(str(sessao.get("token", "")), alvo):
            continue
        if agora - float(sessao.get("ts", 0)) > VALIDADE_S:
            return None
        return str(sessao.get("email", "")) or None
    return None


def encerrar_sessao(token: str) -> None:
    alvo = hashlib.sha256(token.encode()).hexdigest()
    restantes = [
        s for s in _ler_jsonl(ARQUIVO_SESSOES)
        if not hmac.compare_digest(str(s.get("token", "")), alvo)
    ]
    _gravar_tudo(ARQUIVO_SESSOES, restantes)


# ---------------------------------------------------------------------------
# Cota por conta
# ---------------------------------------------------------------------------
def consumo_hoje(email: str) -> int:
    hoje = time.strftime("%Y-%m-%d", time.gmtime())
    total = 0
    for registro in _ler_jsonl(ARQUIVO_SESSOES.parent / "consumo.jsonl"):
        if registro.get("email") == email and registro.get("dia") == hoje:
            total += 1
    return total


def registrar_consumo(email: str) -> None:
    _anexar(ARQUIVO_SESSOES.parent / "consumo.jsonl", {
        "email": email,
        "dia": time.strftime("%Y-%m-%d", time.gmtime()),
        "ts": int(time.time()),
    })
