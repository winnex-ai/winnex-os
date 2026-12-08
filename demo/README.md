# Demo público do Winnex AI — operação

## No ar

| URL | O que é |
|---|---|
| `https://demo.winnex.ai/` | o chatbot — **só entra quem tem conta** |
| `https://api.winnex.ai/auth.php` | contas e sessões: `signup`, `login`, `logout`, `whoami` |
| `https://api.winnex.ai/ask.php` | a API: `POST {"q","history"}` → `{"id"}`; `GET ?id=` → resposta |

Latência: **~1,5 s** quando o cache acerta, **~3 s** quando o motor precisa ler.

## Acesso: cadastro obrigatório

O visitante cria conta com e-mail e senha; recebe de volta um **token de
sessão** e um **LED** (código público da conta, 8 hex, mostrado no cabeçalho).

**Onde a decisão acontece:** na API, não no chatbot. O `ask.php` recusa
qualquer pergunta sem `Authorization: Bearer <token>` válido. Isso importa
porque a interface é só uma camada: se a checagem morasse em
`demo.winnex.ai`, bastaria um `curl` na API para usar o serviço de graça.

| Dado | Como é guardado |
|---|---|
| senha | `password_hash()` (bcrypt, sal por conta) — nunca o texto |
| token | **sha256** em disco; o valor em claro só existe na resposta do login e no navegador |
| LED | em claro (é público, identifica a conta no suporte; não autentica nada) |

Validade do token: 30 dias. Máximo 5 sessões por conta (a mais antiga cai).
Logout apaga o token do disco.

**Confirmação de e-mail: obrigatória.** O visitante recebe um link e o chat
responde **403** até clicar. O token do link é de uso único, vale 24 h e é
gravado como sha256 — o valor em claro só existe no e-mail.

### Envio de e-mail (funcionando desde 2026-11-15)

| Item | Valor |
|---|---|
| Remetente | `nao-responda@winnex.ai` (criada via API do cPanel, cota 250 MB) |
| SMTP | `mail.<domínio>:465`, **TLS implícito**, AUTH PLAIN/LOGIN |
| Config | `~/.config/winnex-demo/mail.config.php` (0600) e `/mail.config.php` no servidor (403) |

**Duas armadilhas medidas, e a segunda custou tempo:**

1. **`mail()` do PHP devolve `true` sem entregar** nesta hospedagem. Por isso
   ele não é usado como alternativa: sem SMTP, o envio falha de propósito e a
   tela mostra o link.
2. **STARTTLS na 587 falha do PHP** com "handshake TLS falhou", mesmo com
   `verify_peer=false`. A causa: o PHP não consome a resposta **multiline** do
   `EHLO` antes de mandar `STARTTLS`, e o Exim responde em várias linhas. O
   **TLS implícito da 465** funciona e é o que está em uso.

> `pay@winnex.ai` é um **alias** que encaminha para uma caixa externa
> (confirmado por `Email/trace_delivery`). Um e-mail enviado para lá não fica
> no servidor de origem. O destino é configuração de DNS do domínio, não um
> fato deste repositório.

Qualquer e-mail sintaticamente válido cria conta (não há verificação de
propriedade além do clique no link). O que limita abuso é a cota:
**40 perguntas/dia por conta** e **300/dia** no total, mais 10 tentativas de
login/cadastro por IP a cada 15 min — validação de formato não consome
tentativa.

## Como funciona a resposta

O motor não é alcançável de fora (as portas 80/443/8443 do IP público estão
fechadas). A hospedagem também não entra em túnel. Quem tem saída é esta
máquina — então a API grava, e o daemon daqui busca:

```
navegador ──POST──► ask.php ──grava──► /data/pedidos.jsonl
  (+ token)                                     │
                                  daemon busca por FTPS
                                  roda winnex-code
                                                │
navegador ◄─GET──── ask.php?id= ◄──/data/respostas/<id>.json
  (+ token)                          (só para a conta dona)
```

A resposta carrega o e-mail da conta que perguntou; o `ask.php` só entrega se
a sessão for do mesmo e-mail. Ter o `id` não basta.

O `ask.php` também sabe falar pelo caminho direto (`WINNEX_TUNNEL`): hoje a
URL é o gateway publicado pelo nginx do VPS sobre WireGuard
(`https://<IP-DO-VPS>/`), sem serviço de terceiros. Falta o nginx do VPS
rotear `/ask_sync` (ele só roteia `/health` e `/v1/`); até lá o caminho por
FTPS é o que está em uso.

## Operar

```bash
# o daemon (sobe sozinho, reinicia sozinho)
systemctl --user status  winnex-demo.service
systemctl --user restart winnex-demo.service
journalctl --user -u winnex-demo.service -f

# o gateway do motor (outro repositório: winnex-ai-gateway)
./start-demo.sh --status
./start-demo.sh
./start-demo.sh --public     # explica o caminho público (VPS + nginx, sem terceiros)
```

Credenciais: `~/.config/winnex-demo/env` (0600, fora de qualquer repo).

## Duas contas FTP, e a diferença importa

| Conta | Escreve em | Serve em |
|---|---|---|
| `*-api` | docroot de `api.winnex.ai` | `https://api.winnex.ai/` |
| `*-demo` | docroot de `demo.winnex.ai` | `https://demo.winnex.ai/` |

O daemon usa as duas: **lê** na da API e **publica nas duas**, porque a API
procura o arquivo onde ela mesma escreve.

> Medido: uma conta cujo `chroot` é um subdiretório (ex.: `/api/`) faz um
> arquivo publicado em `/ask.php` aparecer em `/api/ask.php` e dar 404 na
> raiz. A conta precisa cair no docroot.

## Quatro armadilhas do servidor

1. **FTPS exige `PROT C`.** Com `PROT P` todo `list`/`STOR` morre em
   `SSL: LENGTH_MISMATCH`. A senha continua cifrada (canal de controle).
2. **`winnex.ai` substitui todo HTML novo** pelo shell da SPA React. Por isso
   o chatbot mora em `demo.winnex.ai`, que não tem essa camada.
3. **O webroot servia `/data/`.** Corrigido com `.htaccess` de negação por
   padrão. Liberar um arquivo novo é editar a lista — `ask.php`, `auth.php`,
   `index.html`, `favicon.ico`.
4. **`Authorization` precisa estar no `Access-Control-Allow-Headers`**, senão o
   preflight barra a chamada e o PHP nem roda.

## Limites e retenção

| Onde | Teto | Sobrevive a restart |
|---|---|---|
| `ask.php` | 40/dia por conta + 300/dia global | sim (arquivo) |
| `auth.php` | 10 tentativas/15 min por IP | sim (arquivo) |
| `daemon.py` | 300 respostas/dia | sim (arquivo) |
| gateway | 300/dia + 10/min por IP | sim (`~/.local/state/winnex-ai-gateway/quota.json`) |
| cache do gateway | 10 min por pergunta | não (memória) — e está certo |

Retenção: respostas com mais de 24 h são apagadas pelo próprio `ask.php`.

## Arquivos

| Arquivo | Papel |
|---|---|
| `site/api/auth.php` | contas, sessões, LED |
| `site/api/ask.php` | a API, com sessão obrigatória |
| `site/api/mailer.php` | envio de e-mail (SMTP, sem PHPMailer) |
| `site/root/.htaccess` | negação por padrão no webroot da API |
| `site/daemon.py` | busca pedidos por FTPS, roda o motor, publica nos dois hosts |
| `workspace/` | o corpus público (4 arquivos) |
| `workspace/winnex_foundation.json` | instruções e política do corpus |

**Dependências externas, que não estão neste repositório:**

- **o motor** — `winnex-code-cpp`, o binário que lê o corpus e responde;
- **o gateway** — `winnex-ai-gateway`, que serve o motor por HTTP na tailnet;
- **o chatbot** — a página em `demo.winnex.ai` (HTML/JS de arquivo único).

Este repositório é a ponte entre eles: os endpoints PHP, o daemon que fecha o
laço e o corpus.

## Análise de arquitetura

O porquê de cada decisão — com os números medidos — está nos documentos do
workspace de origem (`analises/arquitetura/`), que são locais e não vão ao
GitHub.

