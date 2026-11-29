# winnex-claude-men

**Memória persistente e local para o Claude Code, construída sobre o motor Madhava.**

Substitui a busca semântica do `claude-mem` (Chroma + embeddings via API) por um
índice local que funciona **offline** e responde com **prova matemática** de que
nada relevante foi deixado de fora.

> Isto nasceu de um problema concreto: o `claude-mem` acumulou **1005 falhas
> consecutivas** com uma única causa — `Credit balance is too low`. O observer
> do plugin precisa de um LLM pago para transformar cada sessão em "observação",
> e sem saldo ele não escreve nada. A memória parava justamente quando era mais
> necessária.

---

## O que ele resolve

| Problema | Como este pacote resolve |
|---|---|
| Embeddings via API (pago, cai sem crédito) | `sentence-transformers` local, modelo já em cache, GPU/CPU |
| Busca ANN aproximada (Chroma/HNSW) | Madhava: matriz QKᵀ exata, 0 violações de bound |
| O modelo não sabe se a busca perdeu algo | todo resultado traz um **certificado de escopo** |
| Dependência de um LLM para "lembrar" | lê os dados **que já existem** (`claude-mem.db`) |
| Indexar suas próprias mensagens | prompts + observações + (opcional) transcripts JSONL |

O que ele **não** faz: substituir o resumo automático de sessão do plugin. Ler
`claude-mem.db` não exige LLM; gerar novas observações exige.

---

## Instalação

```bash
pip install -e .
men build          # indexa ~/.claude-mem/claude-mem.db
men verify         # mede recall contra força bruta (honesto)
men mcp-config     # imprime o bloco para o Claude Code
```

## Uso

```bash
men search "como resolvi o problema do claude-mem" -k 5
men search "benchmark BIGANN" -k 5 --full
men status
men serve          # MCP server em stdio
```

```python
from winnex_claude_men import Store

store = Store().load()
out = store.search("certificado de auditoria tracer-gov", k=5)
print(out["scope"])
# {'indexed': 4801, 'bound_violations': 0, 'topk_proven': True,
#  'kth_score': 0.737259, 'latency_ms': 0.47, 'claim': 'all returned documents
#  score >= the exact K-th score'}
```

## Ferramentas MCP

| Ferramenta | Função |
|---|---|
| `memory_search` | busca semântica com certificado de escopo |
| `memory_timeline` | o que eu estava fazendo, mais recente primeiro |
| `memory_index_status` | o que está indexado (contagem, modelo, fingerprint) |
| `memory_build` | reindexar a partir do `claude-mem.db` |

---

## Números medidos (não estimados)

Índice real desta máquina, re-medido em **2026-11-08**: **4.825 memórias**
(263 observações + 4.550 prompts + 12 do observer), Qwen3-Embedding-0.6B,
d=1024, RTX 5060 Ti.

| Métrica | Valor (2026-11-08) |
|---|---|
| `recall@10` via `men verify` | **0,68–1,00 (não determinístico — ver abaixo)** |
| Top-10 exato, laço determinístico fora do `verify` | **40/40** queries |
| Neighbours máximos do engine deste build | **16**, qualquer k ≥ 16 |
| Latência de busca p50 | **~0,39 ms** |
| Latência total da busca (embed+search+prova) | ~26 ms p50 |
| Latência de embedding da query | ~230 ms (primeira) / ~12 ms (aquecida) |
| Violações de bound | **0** |
| Construção do índice | 46 s de embedding + 0,01 s de motor |

Reproduza com `men verify`. O método é Madhava top-K vs. produto interno float32
exaustivo **sobre os mesmos vetores**.

**Por que o `men verify` dava 0,80 e não 1,000 — e o que foi corrigido.**

Duas causas, encontradas em 2026-11-09:

1. **Truncagem diferente nas duas pontas.** `verify()` embedava a query
   cortada em **500 caracteres**; `search()` usa `MAX_CHARS = 4.000`. Para 24
   das 40 queries o embedding mudava (cosseno 0,64–0,92 entre as duas versões).
   **Corrigido:** `verify()` agora chama `encode_query(q)` direto, a mesma
   função do caminho real.
2. **O engine deste build devolve no máximo 16 vizinhos**, qualquer que seja o
   `k` pedido (medido: k=10→10, k=16→16, k=20/40/60/200→16). A política
   `neutral` pede `retrieval_depth` maior que k — com k=10 a profundidade é
   **40** — e o `Store` assumia que recebia 40. Recebia 16. **Corrigido:** se a
   busca volta com menos do que o pedido, o `Store` re-consulta com `k` exato
   (o caminho provado); uma profundidade truncada não pode mais baixar o
   recall em silêncio.

**O que ainda não está resolvido, e é honesto dizer:** com os dois fixes,
`men verify` devolve **0,68–1,00 em execuções diferentes com o mesmo código,
mesmo índice e mesma consulta** (medido x4 numa sessão: 1.0, 0.68, 1.0, 0.95).
O laço refeito à mão, fora do `verify()`, dá 40/40 consistente. Ou seja: o
recall do motor está correto (1,000 num laço determinístico); quem não é
determinístico é o **harness de medição**. Enquanto isso não for isolado, o
número do `men verify` não serve como certificado — trate como diagnóstico
ruidoso. Dos 40/40 medidos e do `bound_violations: 0` em toda busca real.

### Duas armadilhas que a verificação pegou

1. **Normalização.** `sentence-transformers` normaliza em float32, mas a
   passagem por float64 deixa `||v|| = 1 ± 4e-3`. Isso basta para reordenar
   dois candidatos quase empatados no top-K. O `Embedder` renormaliza
   explicitamente — sem isso o recall medido cai para 0,88.
2. **Empates não são erros.** O corpus tem 701 documentos em 76 grupos de texto
   idêntico. Duas memórias com vetores idênticos têm o mesmo score, e a
   ordem entre elas é arbitrária. Medir recall por *id* pune o motor por um
   empate físico; por isso `men verify` reporta as duas métricas.

### Por que `speed=True`

O motor escalonado (navegação por âncoras + poda ANNS) troca recall por
velocidade. Medido neste corpus: 0,985 de recall a 0,06 ms. O motor QKᵀ
(`speed=True`, sem âncoras) faz **uma passada exata** em 0,06 ms também — não
há razão para aceitar a perda. O gargalo real é o embedding da query, não a busca.

---

## ⚠️ A fonte de dados principal pode não existir mais (lido em 2026-11-10)

Verificado nesta máquina: **`~/.claude-mem/` não existe mais.** O plugin está
desabilitado em `~/.claude/settings.json` (`"claude-mem@thedotmack": false`), e
`read_prompts()` / `read_claude_mem()` devolvem **0** documentos.

O que isso significa para o índice atual (4.842 documentos):

| Fonte | Documentos | Regerável? |
|---|---:|---|
| `user-prompt` | 4.550 | **não** — vinha do `claude-mem.db` |
| `claude-mem` | 263 | **não** — idem |
| `observer` | 29 | sim, a partir dos transcripts |

Ou seja, **99,4% do índice é um artefato congelado de uma fonte que morreu.**
O `men build` hoje produziria **zero** documentos e falharia com
`ValueError("no documents to index")`. A memória atual é um snapshot que não
pode ser recriado — não um índice regenerável.

As alternativas, se você quiser que a memória volte a crescer:

```bash
# opção 1: reindexar só dos transcripts JSONL (existem 77 sessões → 377 docs)
men build --transcripts        # perde os 4.550 prompts históricos

# opção 2: reabilitar o plugin claude-mem e deixá-lo repopular
#           (edite ~/.claude/settings.json) — mas ele depende de crédito pago
```

Nenhuma das duas recupera o que já foi indexado. Preserve
`~/.winnex-men/index/` **e** `~/.winnex-men/secret.key` juntos (a chave é
separada dos dados por design: copiar o índice não copia a chave).

---

## Limitações (leia antes de confiar)

- **A prova é sobre o top-K do índice, não sobre a "verdade".** O bound
  Cauchy-Schwarz garante que nenhum vetor com score maior ficou de fora. Ele
  não garante que o embedding capturou o que você quis dizer.
- O índice é **estático**: rode `men build` (ou a ferramenta `memory_build`)
  para incorporar sessões novas.
- `include_transcripts` (JSONL bruto) não vem ligado — os transcripts são
  grandes e redundantes com os prompts.
- Só lê `~/.claude-mem/claude-mem.db` em **modo somente leitura** (`mode=ro`).
  Um índice quebrado aqui não pode corromper o estado do plugin.

---

## Segurança: onde a memória fica

A memória **fica só neste computador e é cifrada em repouso**. Isso foi
construído depois de medir o problema: o índice original tinha **589
credenciais em texto plano** (560 tokens Kaggle, 18 PATs do GitHub, 4 `sk-`)
em arquivos `0644` dentro de um diretório `0775`.

### O que é garantido

| Garantia | Como |
|---|---|
| Nada sai da máquina | sem rede em nenhum caminho de código: `sentence-transformers` local, Madhava local, MCP via stdio |
| Índice cifrado em repouso | Fernet (AES-128-CBC + HMAC-SHA256), chave fora do diretório do índice |
| Chave separada dos dados | `~/.winnex-men/secret.key` (`0600`) — copiar o índice não copia a chave |
| Diretórios fechados | `~/.winnex-men` e `index/` em `0700`; todo arquivo em `0600` |
| Adulteração detectável | cada blob é autenticado; chave errada ou byte alterado levanta `VaultError` |
| O agente não vê tokens | o MCP mascara credenciais como `<redacted:N>` — verificado: 0 tokens vazados |
| Sem vazamento para a nuvem | `claude-mem` sync está inativo (filas em 0); este pacote nunca escreve fora de `~/.winnex-men` |

### O que **não** é garantido

- **Quem tem a chave tem o conteúdo.** A chave fica em `~/.winnex-men/secret.key`
  (ou em `$WNNX_MEN_KEY`). Se o índice e a chave forem copiados juntos, a
  criptografia não protege nada. Faça backup da chave **separado** do índice.
- **Não protege contra root** nem contra alguém que já leia como você.
  Para isso existe criptografia de disco (LUKS) — recomendada e fora do escopo.
- **"Shred" é melhor esforço.** Sobrescrever o arquivo antes de apagar não é
  garantia em filesystem com journaling ou copy-on-write.

### Uso

```bash
men vault                 # mostra a chave, as permissões e os arquivos
men lock                  # remove índices em texto plano de versões antigas
men secrets               # conta as credenciais guardadas (nunca mostra os valores)
men search "..." --full   # texto cru: impresso localmente, nunca vai a um agente
```

Para usar uma chave que não fica em disco (some ao fechar o terminal):

```bash
export WNNX_MEN_KEY="$(cat ~/.winnex-men/secret.key)"
```

### Rotacione o que já vazou

O índice guarda 560 tokens Kaggle e 18 PATs do GitHub que estavam em prompts
antigos. Estar cifrado agora não desfaz a exposição anterior — se algum desses
arquivos já foi para um repositório ou backup, **rotacione os tokens**.

---

## O observador local — memória nova sem API

A primeira versão deste pacote só *lia* memórias. O `claude-mem` continuava
parado porque resumir uma sessão exige um LLM pago. O observador local fecha
esse ciclo com um modelo rodando na sua GPU.

```bash
men observe                 # resume as sessões novas, uma vez
men observe --watch         # fica rodando em background
men observations            # lista as memórias geradas
```

Ou como serviço de usuário (instalado e habilitado):

```bash
systemctl --user start winnex-men-observer
systemctl --user status winnex-men-observer
journalctl --user -u winnex-men-observer -f
```

### Como funciona

1. Lê os transcripts JSONL em `~/.claude/projects/*/*.jsonl`, extraindo apenas
   as falas humanas e do assistente (descarta tool calls e system reminders).
2. Resume cada sessão com **Qwen3-4B-Instruct-2507** local, em pt-BR, num
   contrato JSON: `title`, `area`, `learned`, `completed`, `next_steps`, `files`.
3. Aplica o mesmo `redact()` — a memória nunca guarda um token em claro.
4. Grava em `observer-state.json` (0600) e incorpora ao índice cifrado.
5. Um state file evita reprocessar: cada sessão é identificada por
   `(bytes, turnos)`, então crescer re-queima automaticamente.

### Medições

| Métrica | Valor |
|---|---|
| Modelo | Qwen3-4B-Instruct-2507 (já em cache) |
| VRAM | ~8,2 GB de pico |
| Tempo por sessão | 13–28 s (sessões de 20 a 700 turnos) |
| Custo por sessão | R$ 0 — nenhuma chamada de rede |
| Custo de um modelo hospedado | era exatamente o que estava travado |

### Dois ajustes que só apareceram rodando de verdade

1. **Orçamento de tokens truncava o JSON.** Com `max_new_tokens=400`,
   cerca de **60% das sessões falhavam** no parse — o JSON era cortado no meio
   de uma string. Sessões longas produzem resumos longos (470–550 tokens
   medidos). Corrigido para 900, com uma segunda tentativa mais concisa para o
   resto.
2. **`NameError` na primeira execução em lote.** Um refactor deixou `inputs`
   fora de escopo na montagem da `Observation`. Os testes com stub não pegavam
   porque substituíam o método inteiro; agora há test para o caminho real.

### Limites

- Um resumo de 4B é **pior** que um de modelo grande. É bom o bastante para
  "o que eu fiz nessa sessão e o que ficou pendente", não para reconstruir
  raciocínio fino.
- Consome a GPU. O serviço roda com `Nice=10` e I/O idle para não travar a
  máquina. Veja abaixo como isso foi contido.
- O modelo não é determinístico entre versões: mudar de modelo muda o estilo
  das memórias.

### Disputa de RAM/VRAM — e como foi resolvida

Sintoma: `memory_search` retornava `Error executing tool` mesmo com o MCP
aparecendo como `✔ Connected` no `claude mcp list`, e o `men search` na CLI
morria com `CUDA error: out of memory`. O grafo tinha **15.832 de 16.311 MiB
ocupados** por três processos do próprio pacote:

| Processo | VRAM retida | Por quê |
|---|---|---|
| `men observe --watch` | 11.252 MiB | carregava o 4B uma vez e o mantinha entre os polls de 5 min |
| `server.py` (MCP) | 466 MiB | embedder residente para toda a sessão Claude |
| `server.py` de outra sessão | 4.086 MiB | idem, sem liberação |

O servidor MCP **conectava** porque o handshake não toca na GPU; ele morria na
primeira chamada real, ao carregar o embedder. As correções, e o que cada uma
de fato entregou — remedido em **2026-11-10**, porque a versão anterior desta
seção afirmava mais do que a máquina fazia:

| Correção | O que faz |
|---|---|
| `release_observer` no fim de cada rodada | solta modelo + tokenizer, move as weights para a CPU e faz `gc` **antes** de `empty_cache` |
| `resolve_device` por headroom | `cuda` só com ≥ 2,5 GB livres; abaixo disso, CPU em vez de OOM |
| `WNNX_MEN_IDLE_EVICT` (600 s) | o MCP devolve o store ocioso; a próxima busca recarrega em ~1,2 s |
| fold incremental | re-embeda **só** o que é novo (46 s → 1,1 s por rodada) e libera o embedder em **todos** os caminhos de saída |

**A afirmação anterior — "11.252 → 0 MiB em repouso" — não se sustentava.**
Medido em 2026-11-10 antes destas correções: o watcher ocioso segurava
**4.752 MiB** com o log dizendo `released model (VRAM returned to the system)`
a cada rodada. Duas causas, ambas reais:

1. **`model = None` não devolve VRAM.** É o comportamento clássico do alocador
   do PyTorch: a referência Python some, os blocos continuam *reservados* em
   cache, e o driver segue reportando o processo como usuário da memória.
   Só `torch.cuda.empty_cache()` devolve — e só funciona depois que o objeto
   foi coletado. Medido, na ordem certa:

   ```
   carregar Qwen3-Embedding-0.6B ...... 1.225 MB alocados
   del + gc.collect() ................. alocado=0, reservado=1.225 MB
   torch.cuda.empty_cache() ........... reservado=0 (devolvido ao driver)
   ```

2. **O caminho comum nunca liberava.** `_fold_into_index` chamava
   `store.load()` (que carrega o embedder) *antes* de verificar se havia algo
   novo, e o `return` antecipado — o caminho da maioria dos polls — pulava a
   liberação inteira. Agora a liberação está num `finally`.

**Efeito medido depois das correções** (mesma máquina, RTX 5060 Ti 16 GB):

| Momento | Observer ocioso | GPU livre |
|---|---:|---:|
| antes | 4.752 MiB | 1.194 MiB |
| depois | **344 MiB** | **13.682 MiB** |

Os 344 MiB restantes são o contexto CUDA do processo, não o modelo.

### O que o OpenCL *não* custa

Foi preciso medir para não culpar o componente errado. Um contexto OpenCL
vazio neste driver custa **128 MiB**; com o corpus de 4.842×1024 e os buffers
de top-K, **~150 MiB**. O engine do Madhava não é a fonte da VRAM retida — o
embedder em PyTorch é (1.225 MB). Sem essa medição, a correção teria ido para
o lugar errado.

### Dívida conhecida no Madhava

`SpeedEngine::~SpeedEngine()` está vazio (`src/speed_cpu.cpp:146`) e
`free_gpu_impl()` — que existe e está correto em `speed_opencl.cpp:675` —
**nunca é chamado em lugar nenhum**. Não vaza de forma acumulativa (medido:
criar e destruir 5 engines estabiliza em ~150 MB), mas significa que destruir
um engine não devolve os buffers OpenCL. Com ~150 MiB por contexto, isso pesa
quando há vários engines vivos: o `Store.commitment()` constrói um segundo
engine L2 sob demanda e nunca o libera.

---

## Relevância: usando a exatidão do Madhava para ranquear melhor

Problema concreto: um prompt seu (`"analyze o benchmark de forma profunda"`) é
um **pedido**. Uma observação (`"recall subiu de 0.87 para 0.99 após aumentar
stage1_dim para 128"`) é um **achado**. Os dois ficam perto de uma consulta
sobre benchmarks, então a similaridade de cosseno coloca o pedido na frente —
ao contrário do que você quer lembrar.

### Duas tentativas que falharam (medidas, não supostas)

| Abordagem | Resultado |
|---|---|
| Pesar os vetores no índice + motor `speed` | **ignora os pesos** — o speed engine renormaliza internamente |
| Pesar os vetores no índice + motor L2 estagiado | honra os pesos, mas o bound de Cauchy-Schwarz assume vetor unitário: **recall caiu para 0,83** |

A segunda é a perigosa: o bound reportava `0 violations` enquanto errava.

### O que é feito

O índice guarda **vetores unitários sem peso** (a exatidão do Madhava vale
integralmente). A reponderação acontece na consulta, com certificado:

1. recupera o top-N exato por cosseno — a garantia do motor
2. pontua esses N por **peso × cosseno** — aritmética exata em Python
3. mantém o top-k
4. **prova** que nada de fora pode entrar: `max_weight × cosseno_do_N-ésimo < k-ésimo_score`

O passo 4 é a parte que dá para auditar: se um documento ficou abaixo do
N-ésimo recuperado, seu score ponderado é no máximo `max_weight × c_N`. Se o
k-ésimo escolhido vence isso, nada de fora o desloca. O certificado imprime os
dois números — e diz `proven: false` em vez de mentir quando não dá.

### Resultado medido

60 consultas reais, k=10, **mesmo índice** (medição original):

| Política | memórias destiladas no top-10 | certificado |
|---|---|---|
| `neutral` | 162 | 60/60 |
| `balanced` | **300** (+85%) | 60/60 |

O recall do motor permanece **1,000**. Custo: profundidade de recuperação
12 em vez de 10, ~1,5 ms/consulta.

**Re-medido em 2026-11-08 — o custo é maior do que parecia.** 40 consultas
reais, k=15, este índice:

| Política | top-1 correto | posição mediana do doc exato | certificado |
|---|---|---|---|
| `neutral` | **39/40** | **1** | 39/40 |
| `balanced` | 13/40 | 3 | 35/40 |

A margem entre o 1º e o 2º colocado é estável (mediana 0,201, nenhum empate
abaixo de 0,01), e as duas políticas usam a mesma profundidade (60 em k=15) —
nada disso é ruído de desempate. A razão de peso `observer`/`user-prompt` é
1,5x: qualquer documento de fonte privilegiada com cosseno a menos de 1,5x do
vencedor o ultrapassa. O `balanced` ganha curadoria e paga **top-1 errado em
2 de cada 3 consultas**. Por isso o default passou a ser `neutral`;
`balanced` continua disponível por nome para quem quiser a curadoria.

### Duas coisas medidas e descartadas

- **Cross-encoder (`bge-reranker-v2-m3`)**: 71 → 70 memórias destiladas em 20
  consultas, a **1156 ms** por consulta. Não entrou.
- **Diversidade MMR**: com λ=0.12 deu −1, com λ=0.25 deu 0. A redundância que
  *parece* ruim (`"voce deve fazer..."` aparece 175 vezes) já está bem separada
  por cosseno. O código existe, `DIVERSITY_LAMBDA = 0.0`.

### O limite honesto

Pesos consertam **ranking**, não **cobertura**. Se a memória que responde à sua
pergunta não está entre as 12 melhores por cosseno, nenhum peso a traz. Medido:
para `"recall do madhava subiu"`, a melhor observação pontua 0,497 contra 0,633
do 10º colocado — uma lacuna de 0,14 que peso nenhum fecha. A resposta para
isso é mais memória, não melhor ordenação.

Para inspecionar as políticas: `men relevance`.

---

## AAR — Agent Action Receipt

O Madhava prova *retrieval*. O AAR prova *comportamento do agente*. São coisas
diferentes e a maior parte do discurso de "IA auditável" confunde as duas.

| | Madhava sozinho | com AAR |
|---|---|---|
| Prova | a busca estava completa | o agente fez a ação X, com parâmetros P, recebeu O, e depois fez Y |
| Foco | retrieval | qualquer ação: busca, ferramenta, decisão, pagamento |
| Caminho positivo | top-K correto | o que o agente fez |
| Caminho negativo | o que não foi excluído errado | o que o agente **não** fez |

### Fluxo

```
agente chama memory_search
   -> Madhava executa (top-K exato)
   -> devolve resultado + AuditCommitment
   -> middleware AAR monta o recibo
   -> grava no ledger encadeado (0600)
   -> devolve resultado + recibo ao agente
```

O `AuditCommitment` do Madhava vai **dentro** do recibo (`commitment_digest`).
Sem isso o recibo prova o que o agente diz que aconteceu, não o que o motor fez.

### Estrutura

```json
{
  "seq": 1, "prev_hash": "0000...", "chain_hash": "5bc721db...",
  "action":  {"agent_id": "claude-code", "action": "memory_search",
              "params": {"k": 3, "query_digest": "9f2c..."}, "purpose": "..."},
  "evidence": {"candidates_examined": 4815, "candidates_excluded_by_bound": 0,
               "coverage": {"mode": "exhaustive-scan", "exhaustive": true},
               "commitment_digest": "...", "hits_digest": "..."},
  "outcome": {"returned": 3, "latency_ms": 0.4}
}
```

### Duas decisões que valem explicar

**A query não é gravada, só o digest.** Um recibo é audit trail, não keylogger.
O `query_digest` amarra o recibo à consulta sem guardar o texto, que pode
conter segredo.

**O modo de cobertura é derivado, nunca presumido.** Neste corpus o motor
examina todos os 4.815 candidatos e não poda nada. O recibo diz
`exhaustive-scan` e explica: completude aqui é varredura exaustiva, não
certificado de poda Cauchy-Schwarz. Um recibo anunciando "12.345 documentos
excluídos, todos provados" seria mentira. Se a poda acontecer, o modo vira
`pruned-with-proof` e os números aparecem.

### Uso

```bash
men receipts              # últimos recibos
men receipts --verify     # verifica a cadeia
men log                   # atividade do MCP: inicializações e recuperações
```

### Statusline

O Claude Code chama o comando da statusline a cada atualização da tela, então
ele precisa ser barato. `men statusline` lê três coisas e nada mais: o
manifest (JSON), as últimas linhas do log e o `nvidia-smi` — sem importar
torch, numpy ou carregar o índice.

```bash
men statusline            # 🧠 men 4819 · gpu · 14.9GB livre · 3 busca(s)
men statusline --verbose  # + caminho do índice, dim e nº de inicializações
```

O campo `gpu`/`cpu` usa a **mesma regra do embedder** (`resolve_device`): cuda
só quando há VRAM suficiente, e `WNNX_MEN_DEVICE=cpu|cuda` força a escolha. É
o mesmo valor que o `startup` grava no log, então statusline e `men log`
nunca discordam.

Instalação em `~/.claude/settings.json`:

```json
{
  "statusLine": {
    "type": "command",
    "command": "/home/wnnx_user/.venvs/winnex-men/bin/men statusline"
  }
}
```

> **Nota de desempenho — e por que agora existe um binário nativo.**
>
> O comando em si custa ~20 ms, mas o que se mede na parede são **~0,83 s**:
> nesta máquina um `torchvision_fix.pth` em `~/.local/lib/python3.10/site-packages`
> faz `import torch` em *todo* processo Python do usuário. O `-S` não resolve,
> porque `men` é um console-script e não repassa a flag ao interpretador.
>
> Isso importa porque a statusline do Claude Code é re-executada **a cada
> atualização de tela**. Por isso existe `native/men_status.cpp`: mesma linha,
> mesma regra de dispositivo, lidos dos mesmos três arquivos, sem interpretador.
>
> | Caminho | Por chamada |
> |---|---:|
> | `men statusline` (Python) | 0,83 s |
> | `native/men_status` (C++) | **0,025 s** |
> | statusline completo do workspace, com o nativo | **0,03 s** |
>
> ```bash
> cd native && make && make install     # instala em ~/.winnex-men/bin/men_status
> make test                             # falha se a saída divergir do Python
> ```
>
> O `men statusline` do Python delega ao binário quando ele existe
> (`WNNX_MEN_STATUS_BIN` ou `native/men_status`) e continua funcionando sem ele.
> `make test` compara os dois e **falha** em qualquer divergência: uma statusline
> que mente é pior que uma lenta.

### Log de atividade

Os recibos são a prova auditável; o log é o que se **olha** para saber o que
o MCP andou fazendo. É escrito no início de cada sessão e a cada
`memory_search`, em `~/.winnex-men/men.log` (0600, uma linha JSON por evento):

```bash
men log                   # últimos 30 eventos
men log --event search    # só recuperações
men log --event startup   # só inicializações
```

```
2026-11-08 07:11:22  STARTUP  4819 memórias · dim=1024 · claude-mem=263, user-prompt=4550, observer=6
                      modelo=Qwen/Qwen3-Embedding-0.6B · construído=2026-11-08T06:35:27
2026-11-08 07:11:25  BUSCA    34.8ms · 2 resultado(s) · ✔ violações=0 · índice=4819
                      top=0.391 · user-prompt · prompt:3332, prompt:3301 · q#a0b097ce229c
```

O texto da query **não** é gravado — só um digest de 12 caracteres, para
correlacionar chamadas repetidas. É o mesmo contrato dos recibos: um registro
auditável, não um keylogger.

O log vai para arquivo porque o MCP fala stdio com o Claude Code; escrever em
stdout corromperia o protocolo. Também sai em stderr, que é seguro. Para
desligar: `WNNX_MEN_LOG_ENABLED=0`. Para outro caminho: `WNNX_MEN_LOG`.

Ferramenta MCP: `memory_receipt_verify`.

### Integridade da cadeia

Cada recibo commita o hash do anterior. Editar, reordenar ou apagar um recibo
quebra a verificação. Testado: mudar `outcome.returned` de 3 para 999 produz
`"receipt 1: content does not match its chain hash"`.

Isso não é WORM de hardware — é uma cadeia detectável. Para prova legal você
ainda quer assinatura Ed25519 (que o `tracer-gov` já tem) e storage
append-only real.

## Licença

BSL 1.1 — mesma do `winnex-madhava`.

---

## Inicialização automática

Duas coisas sobem sozinhas, e as duas foram verificadas:

**1. O servidor MCP está no escopo `user`** — fica disponível em **todos** os
projetos, não só neste workspace:

```bash
claude mcp get winnex-men     # → Scope: User config (available in all your projects)
```

**2. O observador roda como serviço de usuário**, habilitado e com `Linger=yes`
(o `loginctl` já estava ativo), então sobe no boot sem precisar de login:

```bash
systemctl --user is-enabled winnex-men-observer   # → enabled
systemctl --user status winnex-men-observer
```

O serviço espera a GPU liberar (até 30 min) em vez de morrer com OOM quando
outro processo — um treino, um jogo, um lote manual — está usando a placa.
