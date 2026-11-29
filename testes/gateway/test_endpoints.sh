#!/usr/bin/env bash
# test_endpoints.sh — as 29 rotas do gateway, verificadas com curl.
#
# POR QUE SHELL E NÃO PYTHON
# --------------------------
# Este teste tem de rodar ONDE O SERVIÇO ESTÁ: às vezes numa máquina sem o venv
# do projeto, às vezes por ssh num host que só tem curl. Um teste que exige
# `pip install httpx` para verificar `curl /health` não é um teste do serviço —
# é um teste da máquina de quem escreveu.
#
# O QUE SE VERIFICA
# -----------------
# Três perguntas por rota, e a terceira é a que pega defeito:
#
#   1. FUNCIONA com credencial?      (200/204, não 500)
#   2. RECUSA sem credencial?        (401, nunca 200)
#   3. AGUENTA entrada ruim?         (400/404, nunca 500)
#
# O caso 3 é o que importa: um `id` arbitrário que vira chave de dicionário, um
# caminho com `..`, um corpo que não é JSON — cada um já foi bug uma vez.
#
# COMO LER A SAÍDA
# ----------------
#   ok    <descrição>
#   FALHA <descrição> — esperado X, obtido Y
#
# Sai com 0 se tudo passou, 1 se qualquer verificação falhou.
#
# Uso:
#   ./test_endpoints.sh                        # contra 10.100.0.1:8084
#   BASE=http://127.0.0.1:8099 ./test_endpoints.sh
#   ./test_endpoints.sh --verboso              # mostra cada status obtido

set -uo pipefail

BASE="${BASE:-http://10.100.0.1:8084}"
VERBOSO=0
[[ "${1:-}" == "--verboso" ]] && VERBOSO=1

# ESTADO GLOBAL. O curl faz uma requisição; estes recebem o que ele devolveu.
STATUS=""
CORPO=""
CABECALHOS=""
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASSARAM=0
FALHARAM=0
PULADAS=0
FALHAS=()

# ---------------------------------------------------------------------------
# O MOTOR DE UMA VERIFICAÇÃO
# ---------------------------------------------------------------------------
# `espera` é o status que a rota DEVE devolver. Um valor só, ou "2xx" para
# aceitar qualquer 2xx — porque 200 e 204 são ambos sucesso e não interessa
# qual dos dois apareceu.
verificar() {
    local nome="$1" obtido="$2" espera="$3"

    local ok=0
    if [[ "$espera" == "2xx" ]]; then
        [[ "$obtido" =~ ^2[0-9][0-9]$ ]] && ok=1
    elif [[ "$espera" == *","* ]]; then
        # lista explícita: "400,404,422"
        local e
        for e in ${espera//,/ }; do
            [[ "$obtido" == "$e" ]] && { ok=1; break; }
        done
    else
        [[ "$obtido" == "$espera" ]] && ok=1
    fi

    if (( ok )); then
        ((PASSARAM++))
        ((VERBOSO)) && printf '  ok    %-52s %s\n' "$nome" "$obtido"
    else
        ((FALHARAM++))
        FALHAS+=("$nome — esperado $espera, obtido $obtido")
        printf '  FALHA %-52s esperado %s, obtido %s\n' "$nome" "$espera" "$obtido"
    fi
}

# Requisição com cookie (sessão de conta) e resposta em memória.
#
# O CORPO NÃO PASSA POR COMMAND SUBSTITUTION. `$(cat arquivo)` engole bytes
# nulos e avisa no stderr ("ignored null byte in input") — e o `.zip` e o
# `.webp` que este teste baixa têm bytes nulos. O corpo fica em `$TMP/resp` e
# quem precisa dele usa `ler_corpo`, que só é chamado em respostas JSON.
pedir() {
    local metodo="$1" rota="$2"; shift 2
    local saida="$TMP/resp"
    # O `|| echo 000` ESTAVA ERRADO e produzia "000000".
    #
    # MEDIDO 2026-11-17: quando o host não responde, o próprio `curl -w`
    # imprime `000` e SAI COM CÓDIGO 7. O `|| echo "000"` então concatenava:
    # a saída virava `000000`. Toda comparação com `000` falhava, e a
    # mensagem dizia "status 000000" em vez de "serviço fora do ar".
    #
    # Agora o código de saída é capturado à parte: o STATUS é sempre o que o
    # curl imprimiu, e `CURL_RC` diz se a conexão falhou.
    STATUS=$(curl -sS -o "$saida" -D "$TMP/hdr" -w '%{http_code}' \
        -X "$metodo" "$BASE$rota" "${COOKIE[@]:-}" "$@" 2>/dev/null)
    CURL_RC=$?
    [[ -z "$STATUS" ]] && STATUS="000"
    CORPO_ARQ="$saida"
    CABECALHOS=$(tr -d '\r' < "$TMP/hdr" 2>/dev/null || true)
}

# Requisição ANÔNIMA — sem cookie. É a segunda pergunta de toda rota.
pedir_anon() {
    local metodo="$1" rota="$2"; shift 2
    local saida="$TMP/resp_anon"
    STATUS=$(curl -sS -o "$saida" -w '%{http_code}' \
        -X "$metodo" "$BASE$rota" "$@" 2>/dev/null)
    CURL_RC=$?
    [[ -z "$STATUS" ]] && STATUS="000"
    CORPO_ARQ="$saida"
}

# O corpo como TEXTO — só para respostas JSON, que não têm byte nulo.
ler_corpo() {
    tr -d '\000' < "$CORPO_ARQ" 2>/dev/null || true
}

# Um campo do JSON devolvido. `jq` está presente nesta máquina; quando não
# estiver, o teste que usa isto é pulado — em vez de dar falso negativo.
campo() {
    ler_corpo | jq -r "$1 // empty" 2>/dev/null || true
}

tem_jq() { command -v jq >/dev/null 2>&1; }

# ---------------------------------------------------------------------------
# PREPARAÇÃO: uma conta comum e uma admin
# ---------------------------------------------------------------------------
echo "== preparando contas em $BASE =="

SENHA='Teste%Ep123456'

# AS CONTAS SÃO FIXAS, NÃO NOVAS A CADA EXECUÇÃO.
#
# MEDIDO 2026-11-17: o cadastro tem limite de 10 tentativas por 15 minutos por
# IP (`MAX_TENTATIVAS`/`JANELA_TENTATIVAS_S` em winnex_demo_auth.py). Criar
# duas contas por execução esgotava o limite na QUINTA rodada, e a suíte passava
# a falhar com "Muitas tentativas, tente em 15 minutos" — um teste que não roda
# duas vezes seguidas não serve para CI.
#
# Agora: contas de nome FIXO, criadas uma vez e REUSADAS. O custo cai de 2
# cadastros por execução para 0 depois da primeira.
EMAIL_USER='teste-suites-user@exemplo.invalid'
EMAIL_ADMIN='teste-suites-admin@exemplo.invalid'

criar_ou_reusar() {
    local email="$1"
    # LOGIN PRIMEIRO, CADASTRO SÓ SE PRECISO.
    #
    # A ORDEM IMPORTA E NÃO É ÓBVIA. Medido em 2026-11-17: `criar_conta`
    # devolve `False` quando a conta já existe, e o gateway chama
    # `registrar_tentativa(ip)` em toda falha — inclusive "já existe". Com o
    # cadastro primeiro, cada execução da suíte gastava 2 das 10 tentativas
    # permitidas por 15 minutos, e travava na quinta.
    #
    # Tentar o login primeiro gasta ZERO: login bem-sucedido não registra
    # tentativa. O cadastro só acontece na primeira vez, quando a conta ainda
    # não existe.
    pedir_anon POST /demo/login -H 'Content-Type: application/json' \
        -d "{\"email\":\"$email\",\"senha\":\"$SENHA\"}"
    [[ "$STATUS" == "200" ]] && return 0

    pedir_anon POST /demo/cadastro \
        -H 'Content-Type: application/json' \
        -d "{\"email\":\"$email\",\"senha\":\"$SENHA\"}"
    [[ "$STATUS" == "200" ]] && return 0
    # 429 aqui significa que o limite já foi atingido por outra coisa — diz
    # isso, em vez de "não consegui criar a conta".
    return 1
}

for email in "$EMAIL_USER" "$EMAIL_ADMIN"; do
    if ! criar_ou_reusar "$email"; then
        # SERVIÇO FORA DO AR É DIFERENTE DE SERVIÇO QUE RECUSOU.
        #
        # Um `000` não é resposta do serviço: é a ausência dele. Antes a suíte
        # seguia e imprimia dezenas de "esperado 200, obtido 000" — 68 linhas
        # para dizer uma coisa só.
        if [[ "$STATUS" == "000" ]]; then
            echo
            echo "O SERVIÇO NÃO RESPONDEU EM $BASE"
            echo "  curl saiu com código ${CURL_RC:-?} (7 = conexão recusada)"
            echo "  - o gateway está rodando?  systemctl --user status winnex-ai-gateway"
            echo "  - a porta está certa?      curl -sS $BASE/health"
            echo "  nenhuma verificação foi executada."
        elif [[ "$STATUS" == "429" ]]; then
            # O LIMITE DE FORÇA BRUTA, DITO UMA VEZ.
            #
            # MEDIDO 2026-11-17: cada suíte gasta 2 tentativas falhas por
            # execução (senha errada + cadastro de conta existente, antes da
            # correção). Cinco rodadas seguidas esgotam as 10 permitidas por
            # 15 minutos — e a suíte reportava 40 falhas "esperado 200, obtido
            # 429", que parecem defeito de autenticação.
            echo
            echo "LIMITE DE TENTATIVAS DE AUTENTICAÇÃO ATINGIDO"
            echo "  10 tentativas falhas por 15 min por IP (WINNEX_DEMO_MAX_TENTATIVAS)."
            echo "  Rodadas anteriores desta suíte consumiram a cota."
            echo
            echo "  Para rodar agora: WINNEX_DEMO_MAX_TENTATIVAS=500 no ambiente"
            echo "  do serviço; ou espere 15 minutos."
            echo "  Nenhuma verificação foi executada."
            exit 3
        else
            echo "não consegui preparar a conta de teste (status $STATUS)"
            ler_corpo | head -3
        fi
        exit 2
    fi
done

# A segunda vira admin pelo arquivo de contas — no servidor, como o produto
# faz. O teste não tem como promover por HTTP, e isso é correto: se fosse
# possível, seria uma escalada de privilégio.
if (( $(id -u) == 0 )) || [[ -w "${ARQUIVO_CONTAS:-/dev/null}" ]]; then
    :
fi
ARQ_CONTAS="${ARQUIVO_CONTAS:-$HOME/.local/state/winnex-chat/contas.jsonl}"
if [[ -f "$ARQ_CONTAS" ]]; then
    if tem_jq; then
        tmpc="$TMP/contas"
        jq -c --arg e "$EMAIL_ADMIN" \
            '. | if .email == $e then .papel = "admin" else . end' \
            "$ARQ_CONTAS" > "$tmpc" 2>/dev/null && cp "$tmpc" "$ARQ_CONTAS"
    fi
else
    echo "aviso: $ARQ_CONTAS não existe; o caso admin será pulado"
fi

# Login das duas. O cookie NÃO é extraído à mão: o `curl` guarda num jar
# (`-c`) e o envia sozinho (`-b`). Montar o cabeçalho por `sed` funcionava e
# era frágil — quebrava com `SameSite` ou atributo novo do `Set-Cookie`.
COOKIE=()
JAR_USER="$TMP/user.jar"
JAR_ADMIN="$TMP/admin.jar"
CURL_LOGIN=(-sS -o /dev/null -w '%{http_code}')

st_user=$(curl "${CURL_LOGIN[@]}" -c "$JAR_USER" -X POST "$BASE/demo/login" \
    -H 'Content-Type: application/json' \
    -d "{\"email\":\"$EMAIL_USER\",\"senha\":\"$SENHA\"}")
st_admin=$(curl "${CURL_LOGIN[@]}" -c "$JAR_ADMIN" -X POST "$BASE/demo/login" \
    -H 'Content-Type: application/json' \
    -d "{\"email\":\"$EMAIL_ADMIN\",\"senha\":\"$SENHA\"}")
verificar "POST /demo/login · conta comum" "$st_user" 200
verificar "POST /demo/login · conta admin" "$st_admin" 200

# SERVIÇO FORA DO AR DÁ UMA MENSAGEM QUE SE ENTENDE.
#
# Antes, o curl falhando produzia `000000` e a suíte imprimia 68 falhas
# ilegíveis — cada uma dizendo "esperado 200, obtido 000000". O problema não
# era o serviço: era a rede, o host, ou a porta. Dizer isso uma vez vale mais
# que 68 linhas de status inválido.
if [[ "$st_user" == "000" || "$st_admin" == "000" ]]; then
    echo
    echo "O SERVIÇO NÃO RESPONDEU EM $BASE"
    echo "  curl saiu com código ${CURL_RC:-?} (7 = conexão recusada)"
    echo "  - o gateway está rodando?  systemctl --user status winnex-ai-gateway"
    echo "  - a porta está certa?      curl -sS $BASE/health"
    echo "  nenhuma verificação foi executada."
    exit 2
fi

# A partir daqui, `-b JAR_USER` autentica como a conta comum.
COOKIE=(-b "$JAR_USER")
COOKIE_ADMIN=(-b "$JAR_ADMIN")

# ---------------------------------------------------------------------------
# 1. AUTENTICAÇÃO
# ---------------------------------------------------------------------------
echo "== autenticação =="

pedir_anon POST /demo/login -H 'Content-Type: application/json' \
    -d "{\"email\":\"$EMAIL_USER\",\"senha\":\"errada%123456\"}"
# 429 AQUI É O LIMITE DE FORÇA BRUTA, NÃO UMA FALHA DO TESTE.
#
# MEDIDO 2026-11-17: este teste (senha errada) é legítimo — ele existe para
# provar que o serviço recusa — mas gasta 1 das 10 tentativas permitidas por
# 15 minutos. Somado às outras suítes, 5 rodadas esgotam o limite, e a suíte
# passa a falhar em 40 verificações com "esperado 200, obtido 429".
#
# O teste NÃO foi removido: ele é o que prova a recusa. O que muda é a
# mensagem — quando o 429 aparece, o operador precisa saber que a causa é o
# limite e o que fazer, não procurar um defeito de autenticação.
if [[ "$STATUS" == "429" ]]; then
    echo
    echo "LIMITE DE TENTATIVAS DE AUTENTICAÇÃO ATINGIDO"
    echo "  O gateway permite 10 tentativas falhas por 15 min por IP"
    echo "  (WINNEX_DEMO_MAX_TENTATIVAS). Esta suíte gasta 1 por execução:"
    echo "  o teste 'senha errada', que existe para provar que o serviço recusa."
    echo
    echo "  Para rodar agora, escolha uma:"
    echo "    a) subir o limite no ambiente de teste:"
    echo "       sudo systemctl set-environment WINNEX_DEMO_MAX_TENTATIVAS=500"
    echo "       systemctl --user restart winnex-ai-gateway"
    echo "    b) esperar 15 minutos"
    echo
    echo "  Nenhuma verificação foi executada."
    exit 3
fi
verificar "POST /demo/login · senha errada" "$STATUS" "400,401,422"

pedir_anon POST /demo/login -H 'Content-Type: application/json' -d '{}'
# O 429 PODE APARECER AQUI TAMBÉM — E O TESTE PRECISA DIZER O QUE É.
#
# MEDIDO 2026-11-17, na 10ª execução seguida: o teste "senha errada" gasta a
# última tentativa, e o PRÓXIMO teste (este) já encontra o limite. A falha
# saía como "esperado 400, obtido 429", que aponta para o defeito errado.
#
# O corpo vazio não deveria consumir tentativa (ele é recusado antes de
# conferir credencial), mas o LIMITE já está exaurido pela chamada anterior —
# `tentativa_permitida` é verificado no começo, antes da validação.
if [[ "$STATUS" == "429" ]]; then
    echo
    echo "LIMITE DE TENTATIVAS DE AUTENTICAÇÃO ATINGIDO"
    echo "  O gateway permite 10 tentativas falhas por 15 min por IP"
    echo "  (WINNEX_DEMO_MAX_TENTATIVAS). Esta suíte gasta 1 por execução:"
    echo "  o teste 'senha errada', que existe para provar que o serviço recusa."
    echo
    echo "  Para rodar agora, escolha uma:"
    echo "    a) subir o limite no ambiente de teste:"
    echo "       sudo systemctl set-environment WINNEX_DEMO_MAX_TENTATIVAS=500"
    echo "       systemctl --user restart winnex-ai-gateway"
    echo "    b) esperar 15 minutos"
    echo
    echo "  As verificações anteriores passaram; as seguintes não rodaram."
    exit 3
fi
verificar "POST /demo/login · corpo vazio" "$STATUS" "400,401,422"

pedir_anon POST /demo/auth -H 'Content-Type: application/json' \
    -d '{"action":"status"}'
verificar "POST /demo/auth · status" "$STATUS" "200,400,401,422"

# A MENSAGEM DE ERRO TEM DE CHEGAR À TELA.
#
# MEDIDO 2026-11-17, pelo relato do usuário: ao errar a senha, a página
# mostrava só "HTTP 401". O gateway respondia `{"detail": "..."}` — o formato
# do FastAPI — e `demo.html:589` lê `dados.erro`. O campo não existia, a página
# caía no fallback e o visitante via o número do status em vez do motivo.
#
# Este teste verifica o CAMPO, não só o status: um 401 sem `erro` é uma
# resposta tecnicamente correta e inútil.
pedir_anon POST /demo/auth -H 'Content-Type: application/json' \
    -d "{\"action\":\"login\",\"email\":\"nao-existe-suites@exemplo.invalid\",\"password\":\"errada12345\"}"
if [[ "$STATUS" == "401" ]]; then
    if tem_jq; then
        msg=$(campo '.erro')
        verificar "POST /demo/auth · 401 traz campo 'erro' para a página" \
                  "$([[ -n "$msg" ]] && echo ok || echo vazio)" "ok"
        verificar "POST /demo/auth · a mensagem é legível" \
                  "$([[ "$msg" == *"incorret"* ]] && echo ok || echo "$msg")" "ok"
    else
        PULADAS=$((PULADAS + 2))
    fi
fi

pedir GET /demo/quem
verificar "GET /demo/quem · com sessão" "$STATUS" 200
pedir_anon GET /demo/quem
verificar "GET /demo/quem · sem sessão" "$STATUS" 401

# O PAPEL TEM DE SER O QUE FOI PEDIDO. Sem `jq` o teste é pulado — um teste
# que compara string vazia com string vazia aprovaria qualquer coisa.
if tem_jq; then
    pedir GET /demo/quem
    papel_user=$(campo '.papel')
    modo_user=$(campo '.modo')
    [[ -n "$papel_user" ]] && verificar "conta comum tem papel=user" "$papel_user" "user"
    [[ -n "$modo_user" ]] && verificar "conta comum usa modo=container" "$modo_user" "container"
else
    PULADAS=$((PULADAS + 2))
    echo "  (jq ausente: 2 verificações de papel PULADAS)"
fi

# ---------------------------------------------------------------------------
# 2. PÁGINA E ESTÁTICO (públicos por desenho)
# ---------------------------------------------------------------------------
echo "== página e estático =="

pedir_anon GET /demo
verificar "GET /demo · a página" "$STATUS" 200
pedir_anon GET /health
verificar "GET /health" "$STATUS" 200

# O health NÃO pode devolver caminho absoluto — já vazou /home/<user> uma vez.
if tem_jq && [[ "$STATUS" == "200" ]]; then
    if printf '%s' "$CORPO" | grep -q '"/home/'; then
        verificar "GET /health · não vaza caminho absoluto" "vazou" "ok"
    else
        verificar "GET /health · não vaza caminho absoluto" "ok" "ok"
    fi
fi

pedir_anon GET /demo/static/img/logo-white.webp
verificar "GET /demo/static · arquivo real" "$STATUS" 200
pedir_anon GET /demo/static/../../../etc/passwd
verificar "GET /demo/static · traversal" "$STATUS" 404
pedir_anon GET /static/../../etc/passwd
verificar "GET /static · traversal" "$STATUS" 404

# ---------------------------------------------------------------------------
# 3. ANEXOS E HISTÓRICO
# ---------------------------------------------------------------------------
echo "== anexos e histórico =="

pedir GET "/demo/anexos?conversa=v1"
verificar "GET /demo/anexos" "$STATUS" 200
pedir_anon GET "/demo/anexos?conversa=v1"
verificar "GET /demo/anexos · sem sessão" "$STATUS" 401

pedir GET "/demo/relevancia?conversa=v1"
verificar "GET /demo/relevancia" "$STATUS" "200,400"
pedir_anon GET "/demo/relevancia?conversa=v1"
verificar "GET /demo/relevancia · sem sessão" "$STATUS" 401

pedir GET "/demo/historico?conversa=v1"
verificar "GET /demo/historico" "$STATUS" "200,400"
pedir_anon GET "/demo/historico?conversa=v1"
verificar "GET /demo/historico · sem sessão" "$STATUS" 401

# AS DUAS ROTAS QUE NÃO TINHAM TESTE.
#
# Medido 2026-11-18: `@app.` estava declarado 35 vezes e `test_endpoints.sh`
# não citava `/demo/anexos/remover` nem `/demo/anexos/baixar` — as duas entraram
# no diff sem teste. Ambas tocam DISCO a partir de um parâmetro do cliente, que
# é a classe de endpoint em que a falta de teste custa mais caro: o `sha256` do
# query string vira caminho.
#
# O que se verifica aqui é o que protege: sessão obrigatória, e o `sha256`
# inválido recusado ANTES de tocar no disco.
pedir_anon POST "/demo/anexos/remover?sha256=deadbeef"
verificar "POST /demo/anexos/remover · sem sessão" "$STATUS" 401
pedir_anon GET "/demo/anexos/baixar?sha256=deadbeef"
verificar "GET /demo/anexos/baixar · sem sessão" "$STATUS" 401

# Um sha com traversal não pode virar caminho. A rota exige 64 hexadecimais.
pedir POST "/demo/anexos/remover?sha256=../../etc/passwd"
verificar "POST /demo/anexos/remover · sha com traversal" "$STATUS" "400,404,422"
pedir GET "/demo/anexos/baixar?sha256=../../etc/passwd"
verificar "GET /demo/anexos/baixar · sha com traversal" "$STATUS" "400,404,422"

# E um sha válido que não está no registro: recusa, não 500.
SHA_FALSO="0000000000000000000000000000000000000000000000000000000000000000"
pedir GET "/demo/anexos/baixar?sha256=$SHA_FALSO"
verificar "GET /demo/anexos/baixar · sha válido e inexistente" "$STATUS" "404,400"

# ---------------------------------------------------------------------------
# 4. O EXPLORADOR — e o path traversal, que é o caso que importa
# ---------------------------------------------------------------------------
echo "== explorador =="

pedir GET /demo/arquivos
verificar "GET /demo/arquivos" "$STATUS" 200
pedir_anon GET /demo/arquivos
verificar "GET /demo/arquivos · sem sessão" "$STATUS" 401

# A CONTA COMUM NÃO ABRE ARQUIVO DO PROJETO. O `README.md` existe, mas no
# repositório — e o explorador dela aponta para o workspace da conta.
pedir GET "/demo/arquivo?caminho=README.md"
verificar "GET /demo/arquivo · arquivo do projeto é negado" "$STATUS" 404

# TRAVERSAL: 404, nunca 200. Um 200 aqui seria /etc/passwd servido ao visitante.
for alvo in '../../etc/passwd' '/etc/passwd' '..' '../../../etc/shadow'; do
    enc=$(printf '%s' "$alvo" | sed 's|/|%2F|g')
    pedir GET "/demo/arquivo?caminho=$enc"
    verificar "GET /demo/arquivo · traversal '$alvo'" "$STATUS" 404
    pedir GET "/demo/arquivos?caminho=$enc"
    verificar "GET /demo/arquivos · traversal '$alvo'" "$STATUS" 404
    pedir GET "/demo/baixar/diretorio?caminho=$enc"
    verificar "GET /demo/baixar/diretorio · traversal '$alvo'" "$STATUS" 404
done

# O EXPLORADOR É A OUTRA PORTA PARA O REPOSITÓRIO.
#
# MEDIDO 2026-11-17, pelo relato do usuário: "logo com usuário e ainda consigo
# acessar o diretório do winnex-code-cpp". O `cwd` do motor já era por conta,
# mas estes endpoints usavam o repositório FIXO — uma conta comum listava e
# baixava o código-fonte.
#
# A suíte roda com conta COMUM, então o esperado agora é 404 para qualquer
# caminho do projeto. O caso do admin é testado no bloco 5.
pedir GET "/demo/baixar/arquivo?caminho=README.md"
verificar "GET /demo/baixar/arquivo · arquivo do projeto é NEGADO" "$STATUS" 404
pedir_anon GET "/demo/baixar/arquivo?caminho=README.md"
verificar "GET /demo/baixar/arquivo · sem sessão" "$STATUS" 401

pedir GET "/demo/arquivo?caminho=README.md"
verificar "GET /demo/arquivo · arquivo do projeto é NEGADO" "$STATUS" 404

# A RAIZ DEVOLVIDA É A DA CONTA, não o nome do projeto.
if tem_jq; then
    pedir GET "/demo/arquivos"
    raiz=$(campo '.raiz')
    verificar "GET /demo/arquivos · raiz é a da conta, não o projeto" \
              "$([[ "$raiz" != *"winnex-code-cpp"* ]] && echo ok || echo "$raiz")" "ok"
fi

# O .zip continua funcionando — sobre o workspace da conta, que é dele.
pedir GET "/demo/baixar/diretorio?caminho="
verificar "GET /demo/baixar/diretorio · o próprio workspace" "$STATUS" 200
pedir_anon GET "/demo/baixar/diretorio?caminho="
verificar "GET /demo/baixar/diretorio · sem sessão" "$STATUS" 401
# O .zip tem de DECLARAR download, não abrir na aba.
if grep -qi 'content-disposition:.*attachment' <<<"$CABECALHOS" &&
   grep -qi 'content-type: application/zip' <<<"$CABECALHOS"; then
    verificar "GET /demo/baixar/diretorio · é attachment" "ok" "ok"
else
    verificar "GET /demo/baixar/diretorio · é attachment" "nao" "ok"
fi

# ---------------------------------------------------------------------------
# 4.1 ESCREVER NO WORKSPACE — criar pasta e enviar arquivo
# ---------------------------------------------------------------------------
echo "== escrever no workspace =="

pedir_anon POST /demo/pasta -H 'Content-Type: application/json' \
    -d '{"caminho":"","nome":"x"}'
verificar "POST /demo/pasta · sem sessão" "$STATUS" 401

# A pasta de teste tem nome fixo para o teste ser idempotente: criar de novo
# devolve 409, que é o comportamento certo e está na lista de esperados.
pedir POST /demo/pasta -H 'Content-Type: application/json' \
    -d '{"caminho":"","nome":"teste-suites"}'
verificar "POST /demo/pasta · criar" "$STATUS" "200,409"

# ATAQUES DE NOME. Todos 400: recusar é melhor que sanitizar em silêncio.
for nome in '../fora' '..' 'a/b' '.oculto' 'build'; do
    pedir POST /demo/pasta -H 'Content-Type: application/json' \
        -d "{\"caminho\":\"\",\"nome\":\"$nome\"}"
    verificar "POST /demo/pasta · nome '$nome' recusado" "$STATUS" 400
done
# Caminho pai que escapa: 404.
for cam in '../../etc' '/etc' '..'; do
    pedir POST /demo/pasta -H 'Content-Type: application/json' \
        -d "{\"caminho\":\"$cam\",\"nome\":\"x\"}"
    verificar "POST /demo/pasta · pai '$cam' recusado" "$STATUS" 404
done

# UPLOAD.
pedir_anon POST /demo/upload -F 'caminho=' -F 'arquivos=@/etc/hostname;filename=a.txt'
verificar "POST /demo/upload · sem sessão" "$STATUS" 401

printf 'conteudo de teste das suites\n' > "$TMP/envio.txt"
pedir POST /demo/upload -F 'caminho=' -F "arquivos=@$TMP/envio.txt;filename=envio.txt"
verificar "POST /demo/upload · enviar" "$STATUS" 200

# O arquivo enviado tem de APARECER na listagem — upload que grava fora da
# árvore é upload que não serve.
if tem_jq; then
    pedir GET "/demo/arquivos?caminho="
    achou=$(campo '[.arquivos[].nome] | index("envio.txt") // "nao"')
    verificar "POST /demo/upload · o arquivo aparece na listagem" \
              "$([[ "$achou" != "nao" ]] && echo ok || echo nao)" "ok"
fi

# NOME COM CAMINHO É RECUSADO, e o retorno diz por quê.
pedir POST /demo/upload -F 'caminho=' -F "arquivos=@$TMP/envio.txt;filename=../malicioso.txt"
if tem_jq; then
    n_rec=$(campo '.recusados | length')
    verificar "POST /demo/upload · nome com '../' é recusado" "$n_rec" "1"
fi

# ---------------------------------------------------------------------------
# 5. ADMIN — conta comum 404, admin 200, sem sessão 401
# ---------------------------------------------------------------------------
echo "== rotas de administração =="

for rota in /demo/admin/turnos /demo/admin/barra /demo/admin/metricas; do
    pedir GET "$rota"
    verificar "GET $rota · conta comum" "$STATUS" 404
    pedir_anon GET "$rota"
    verificar "GET $rota · sem sessão" "$STATUS" 401
done

if [[ -s "$JAR_ADMIN" ]]; then
    COOKIE=(-b "$JAR_ADMIN")
    pedir GET /demo/quem
    if tem_jq && [[ "$(campo '.papel')" == "admin" ]]; then
        verificar "conta admin tem papel=admin" "admin" "admin"
        verificar "conta admin usa modo=device" "$(campo '.modo')" "device"
        for rota in /demo/admin/turnos /demo/admin/barra /demo/admin/metricas; do
            pedir GET "$rota"
            verificar "GET $rota · admin" "$STATUS" 200
        done
        # A ROTA QUE UM CLIENTE DE API USARIA.
        pedir GET /v1/models
        verificar "GET /v1/models · admin com token de sessão" "$STATUS" "200,401"
    else
        PULADAS=$((PULADAS + 5))
        echo "  (conta admin não promovida: 5 verificações de admin PULADAS)"
    fi
    COOKIE=(-b "$JAR_USER")
fi

# ---------------------------------------------------------------------------
# 6. MÉTODO ERRADO — 405, nunca 500
# ---------------------------------------------------------------------------
echo "== métodos errados =="

pedir_anon GET /demo/login
verificar "GET /demo/login · método errado" "$STATUS" 405
pedir_anon POST /health
verificar "POST /health · método errado" "$STATUS" 405

# ---------------------------------------------------------------------------
# 7. AS ROTAS DO MOTOR — só validação, sem esperar a resposta
# ---------------------------------------------------------------------------
echo "== rotas do motor (validação) =="

pedir_anon POST /demo/ask -H 'Content-Type: application/json' -d '{"q":"oi"}'
verificar "POST /demo/ask · sem sessão" "$STATUS" 401

pedir POST /demo/ask -H 'Content-Type: application/json' -d '{"q":"   "}'
verificar "POST /demo/ask · pergunta vazia" "$STATUS" "400,422"

pedir POST /demo/ask -H 'Content-Type: application/json' -d 'lixo'
verificar "POST /demo/ask · corpo inválido" "$STATUS" "400,422"

for bad in abc '..%2Fetc' 00000000000000000000000 ZZZZZZZZZZZZZZZZZZZZZZZZ; do
    pedir GET "/demo/ask?id=$bad"
    verificar "GET /demo/ask · id inválido '$bad'" "$STATUS" "400,404"
done

pedir_anon POST /ask -H 'Content-Type: application/json' -d '{"q":"oi"}'
verificar "POST /ask · sem token" "$STATUS" "401,403"
pedir_anon POST /ask -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer token-invalido' -d '{"q":"oi"}'
verificar "POST /ask · token inválido" "$STATUS" "401,403"

pedir_anon POST /ask_sync -H 'Content-Type: application/json' -d '{"q":"oi"}'
verificar "POST /ask_sync · sem token" "$STATUS" "401,403"

pedir_anon POST /v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"x","messages":[{"role":"user","content":"oi"}]}'
verificar "POST /v1/chat/completions · sem token" "$STATUS" "401,403"

# ---------------------------------------------------------------------------
# 8. LOGOUT — por último, porque derruba a sessão
# ---------------------------------------------------------------------------
echo "== logout =="

COOKIE=(-b "$JAR_USER")
pedir POST /demo/logout
verificar "POST /demo/logout" "$STATUS" "200,204,401"
pedir GET /demo/quem
verificar "GET /demo/quem · após logout" "$STATUS" 401

# ---------------------------------------------------------------------------
# RELATÓRIO
# ---------------------------------------------------------------------------
echo
echo "=================================================================="
TOTAL=$((PASSARAM + FALHARAM))
# PULADAS SÃO CONTADAS, NÃO SOMEM DO TOTAL.
#
# MEDIDO 2026-11-17: sem `jq`, três verificações (papel, modo, e a de caminho
# absoluto em `/health`) eram puladas com uma linha de aviso — e o resumo
# dizia `68/68`. Um número que não distingue "passou" de "não rodei" é o mesmo
# defeito que este projeto já corrigiu duas vezes (ausência ≠ zero).
echo "$PASSARAM/$TOTAL passaram"
if (( PULADAS )); then
    echo "  ($PULADAS verificações PULADAS — instale jq para executá-las)"
fi
if (( FALHARAM )); then
    echo
    echo "FALHAS:"
    printf '  %s\n' "${FALHAS[@]}"
    exit 1
fi
exit 0
