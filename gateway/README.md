# winnex-ai-gateway

Serve o motor **winnex-code** por HTTP, para um site em PHP consumir.

O motor não é um servidor de modelo: ele recebe uma pergunta, decide quais
arquivos abrir, abre, e responde **citando arquivo e linha**. Este gateway
traduz HTTP ⇄ processo, aplica cota e cache, e mantém o formato de resposta
compatível com a API da OpenAI — para que um cliente que já fala
`/v1/chat/completions` não precise saber o que mudou.

## Por que um gateway, e não o motor direto

| Motivo | O que o gateway resolve |
|---|---|
| O motor sobe **um processo por pergunta** | fila com teto (`WINNEX_CONCORRENCIA`) |
| Cada pergunta custa token | cota diária em arquivo + cache de 10 min |
| O motor não fala HTTP | três endpoints sobre a mesma função interna |
| O binário não é alcançável de fora | bind no IP do túnel WireGuard (<ip-do-tunel>) |

## Endpoints

| Rota | Formato | Para quem |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI | clientes existentes; devolve `choices[0].message.content` |
| `POST /ask_sync` | JSON próprio | o `ask.php` do site: texto + metas numa resposta só |
| `POST /ask` | SSE | quem alcança o túnel e quer os eventos reais |

As três rotas de pergunta aceitam **`max_turns`** (opcional, 1–200, padrão
**40** — o mesmo do executável). Ausente, vale o padrão; fora da faixa, **400**.
Um turno é uma ida-e-volta com o modelo, e é a unidade de trabalho de um
agente — o cliente pede, o serviço não decide por ele.
| `GET /health` | JSON | diz **qual motor** e se ele existe no disco — **sem** o caminho absoluto |

Todos exigem `Authorization: Bearer <token>`; o `/health` não.

**Por que o `/health` informa o motor:** um health que devolve `ok` com o
upstream morto é um health que mente. Foi assim que este serviço ficou
apontando por semanas para um SGLang que não subia.

**Por que ele NÃO informa o caminho** (corrigido em 2026-11-15): o `/health`
é público e não pede token. Devolver `/home/<usuario>/...` entrega o nome do
usuário do sistema, a árvore de diretórios e o layout do projeto a qualquer
um que faça `GET /health`. O que o operador precisa é "está servindo? o que
está servindo?" — o caminho absoluto é assunto de log, não de HTTP. Por isso
a resposta traz `engine_name` (só o basename), `engine_present` e
`corpus_present`, e o caminho completo fica em `journalctl --user -u
winnex-ai-gateway`.

## Configuração

Tudo por ambiente. **Nenhum caminho tem valor padrão** — um default apontando
para a máquina de quem escreveu o código funcionaria só lá, e um clone
passaria a rodar apontando para o vazio.

| Variável | Para quê |
|---|---|
| `WINNEX_ENGINE` | o binário `winnex-code` (obrigatório) |
| `WINNEX_WORKSPACE` | o corpus que ele lê (obrigatório) |
| `WINNEX_PUBLIC_MODEL` | nome do modelo que o **cliente** vê (padrão `winnex-chat`) |
| `WINNEX_MODEL` | nome que vai ao **provedor** (padrão `qwen3-4b`, o `sg-core`) |
| `WNNEX_CONFIG` | credenciais do provedor de IA (obrigatório) |
| `WNNEX_PROVIDERS` | lista de provedores (obrigatório) |
| `WINNEX_GATEWAY_TOKEN` | token que o cliente apresenta |
| `WINNEX_BIND` / `WINNEX_PORT` | onde escuta (padrão `<ip-do-tunel>:8084`) |
| `WINNEX_CONCORRENCIA` | processos simultâneos (padrão 4) |
| `WINNEX_CACHE_S` | validade do cache (padrão 600 s) |
| `WINNEX_DAILY_CAP` | perguntas por dia (padrão 300) |

O token **não** vai em `Environment=`: essa linha aparece no `systemctl show`
e em qualquer dump de configuração. A unit lê de um arquivo `0600` em tempo
de execução.

## Operar

```bash
./start-demo.sh --status    # o que está no ar (gateway, motor, corpus, túnel)
./start-demo.sh             # sobe
./start-demo.sh --public    # explica o caminho público (VPS + nginx)
./start-demo.sh --stop
```

## O caminho público, sem terceiros

Decisão de 2026-11-15: **nenhum serviço de terceiros no caminho de dados.**
O Tailscale foi removido (serviço parado, binários e identidade de nó movidos
para `.removido-tailscale-20261115/`). O caminho é WireGuard direto até o VPS,
e o nginx dele publica:

```
site/consumidor → https://<IP-DO-VPS>/v1/chat/completions
                        │  nginx do VPS :443
                        ▼
                  <ip-do-tunel>:8084   (este gateway, por wg0)
```

O VPS (`<IP-DO-VPS>`, Ubuntu 26.04) é o **cliente** WireGuard
(`<ip-do-peer>`), não o servidor: ele disca para cá com `PersistentKeepalive`
porque esta máquina está atrás de NAT com IP dinâmico. Ver `setup-wg-peer.sh`.

Só `/health` e `/v1/` são roteados pelo nginx. `/ask` e `/ask_sync` chegam
apenas por dentro do túnel.

## Números medidos

| Medição | Resultado |
|---|---|
| gateway → motor, pergunta simples | 980 ms (motor sozinho: 988 ms) |
| overhead do gateway | ~0 — o tempo é todo do modelo |
| acerto de cache | **15 ms** contra 4 022 ms (268×) |
| 10 simultâneas | 4 completam em ~1 s; 6 recusadas pela cota |
| 10 todas aceitas | ~9,6 s — o tempo por pergunta dobra |

Por isso a fila: enfileirar é melhor que degradar. Sem ela, todos recebem
timeout; com ela, o visitante espera mais e **recebe**.

## O que não está neste repositório

| Item | Por quê |
|---|---|
| `models/` (7,6 GB) | pesos do modelo local, quando o upstream era o SGLang |
| `wg/*.key` | chaves privadas WireGuard |
| `gateway-secret.conf` | o token do gateway |
| `mail.config.php` | credenciais de SMTP |

Todos no `.gitignore`. O que o gateway precisa para rodar está em variáveis
de ambiente e no motor — nenhum deles é um arquivo deste repositório.

## Armadilhas encontradas

1. **O `funnel` do Tailscale trava sem a capability `funnel`** (rc=124, sem
   mensagem). Repetido com `--bg`, `--yes`, outra porta e após desligar o
   `serve` na 443 — sempre trava. `serve` responde imediatamente.
   *Resolvido de outro jeito: o Tailscale foi removido em 2026-11-15, e o
   caminho público passou a ser o nginx do próprio VPS sobre WireGuard.*
2. **`plan` não é `read-only`.** Os dois permitem as mesmas ferramentas, mas
   `plan` carrega a persona "proponha mudanças": uma pergunta simples voltou
   com um plano de três itens para editar o corpus.
3. **Três cópias do `subprocess`** (uma por endpoint) significavam três
   lugares para esquecer o modo de permissão e o timeout. Agora existe uma
   função só, `responder_com_motor`.
4. **`DEFAULT_MODEL` e `WINNEX_MODEL` eram variáveis diferentes com padrões
   diferentes**, e o `/health` dizia `deepseek-chat` enquanto o `/v1/models`
   dizia `Qwen2.5-Coder-3B-Instruct-GPTQ` — nenhum dos dois era o que o motor
   usava. **Corrigido em 2026-11-15** separando o nome público do técnico:
   `WINNEX_PUBLIC_MODEL` (`winnex-chat`) é o que o cliente vê,
   `WINNEX_MODEL` (`qwen3-4b`) é o que o provedor recebe. O `/health`
   mostra os dois, com rótulos distintos.
5. **O provedor recusa nome de modelo que não esteja na lista dele.** Medido
   em 2026-11-15 com o DeepSeek: `winnex-chat` devolve `HTTP 400 — The
   supported API model names are deepseek-flash, deepseek-v4-pro`. Foi por isso
   que existiu o alias `winnex-chat`, um processo à parte na porta 8085.
   **O alias foi desativado em 2026-11-19** (`WINNEX_ALIAS_URL=` vazio) e o
   provedor padrão passou a ser o `sg-core`, que não recusa nome: o gateway
   manda `WINNEX_MODEL` direto.
6. **`EnvironmentFile` do systemd não é um script de shell.** Um valor com
   `(` quebra um `source` no bash (o systemd lê como texto puro). Foi assim que
   o `start-demo.sh --status` passou a imprimir motor e corpus em branco.

## Licença

BSL 1.1 — Winnex Brasil Soluções Empresariais LTDA-ME.
