# winnex-men-nano

Memória isolada e inferência nativa da Winnex. **Independente do Claude.**

Este pacote nasceu do `winnex-claude-men`: reaproveita a *ideia* (Store +
madhava + embedder), mas não o código acoplado. Ele não importa `mcp`, não lê
transcrições de sessão e não toca em `~/.winnex-men`.

## As duas únicas fontes

| base | conteúdo | origem |
|---|---|---|
| `docs` | documentação pública | `winnex-mail/docs/` (fonte do docs.winnex.ai) |
| `geral` | conhecimento factual (geografia, história, ciência) | Wikipedia PT-BR |

**Não há terceira fonte e não há fallback.** Se a busca não devolver nada acima
do piso de similaridade, a resposta é "não tenho essa informação" — o modelo não
é chamado.

Isso é uma decisão de projeto, não uma limitação: um 0.5B respondendo de memória
própria alucina (*"a capital da França é da região de São Paulo"*, medido em
2026-11-11). O contexto recuperado é o que sustenta a qualidade.

## Instalação

```bash
pip install -e .            # núcleo
pip install -e ".[datasets]"  # + ingest do MMLU (pandas, pyarrow)
```

Requer `winnex-madhava`, `winnex-nano` e o `winnex-claude-men` **apenas** pelo
embedder (`Qwen3-Embedding-0.6B`) — o mesmo modelo, para que os índices sejam
comparáveis.

## Construir as bases

```bash
# docs.winnex.ai
python -m winnex_men_nano.cli build --base docs \
    --root ~/winnex-mail/docs --device cuda

# conhecimento factual (Wikipedia PT-BR)
python -m winnex_men_nano.cli build --base geral \
    --wiki /caminho/0000.parquet --limit 5000 --device cuda
```

## Consultar

```bash
python -m winnex_men_nano.cli search --base docs \
    --query "o que é o madhava" -k 3
```

## Servir

```bash
export WINNEX_GATEWAY_TOKEN=$(cat ~/winnex-ai-gateway/gateway-secret.conf)
export WINNEX_NANO_MODEL=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/<hash>
python -m winnex_men_nano.server --port 8084
```

O servidor escuta em `127.0.0.1` e espera o Tailscale Funnel na frente.

## Decisões medidas (2026-11-11)

| Decisão | Evidência |
|---|---|
| `audit_exhaustive=True` no índice | Com o caminho rápido, dim=1024/n=1000 devolvia `[0,441,943]` em vez de `[0,287,481]` (força bruta). Com exaustivo, exato. |
| `min_score = 0.34` | Consulta PT-BR sobre doc em inglês pontua ~0,386; inglês ~0,467; ruído ≤0,30. |
| `k` do engine fixo | `search(k=3)` devolvia 6 itens porque o engine cortava pelo próprio k. |
| 0.5B em vez de 1.5B | 81,9 tok/s vs 42,8 tok/s em OpenCL. O RAG compensa a capacidade menor. |
| Sem fallback | O 0.5B sem contexto alucina; com contexto acerta. |

## Gargalos conhecidos

- **Embedder em GPU: 88 docs/s** (medido: 89.859 trechos em 1017 s). Em CPU
  cai para 6,4 docs/s — sempre use `--device cuda` para indexar.
- **O build do madhava não é gargalo**: 1,54 s para 89.859 vetores de dim 1024.
- **Cross-lingual derruba o score**: doc em inglês + pergunta em PT-BR dá ~0,386
  contra ~0,467 em inglês. Por isso a base factual é em português — com ela os
  scores sobem para 0,69–0,81.
- **Checkpoints sharded** (`model.safetensors.index.json`) não são suportados
  pelo `winnex-nano` — só arquivo único `model.safetensors`.
- A NVIDIA não responde `CL_DEVICE_GLOBAL_MEM_FREE_MEMORY` (retorna 0); o nano
  contorna usando a memória total.
