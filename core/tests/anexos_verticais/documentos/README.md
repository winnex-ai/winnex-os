# Testes de análise de documentos por vertical

Testes de aceitação do sistema de análise de documentos: hospitais,
engenharia, advocacia e obra. Medem a **relevância** que o produto mostra ao
visitante, com documentos com a estrutura real de cada setor.

## Por que existem

O produto promete que o usuário vê "como o documento perdeu ou ganhou
relevância ao longo da conversa". Esta é a forma de verificar a promessa sem
chamar o modelo: a `forca_analise` é o cosseno exato entre a pergunta e o
documento, e pode ser calculada para qualquer pergunta.

Medido em 2026-11-17 — ver
`analises/relatorios/RELATORIO_ANALISE_DOCUMENTOS_VERTICAIS_20261117.md`.

## Como rodar

Precisa do encoder do gateway. Ele mora fora deste repositório:

```bash
export WNNEX_EMBEDDER_PATH=~/winnex-ai-gateway/embed_vetores.py

python3 teste_trajetoria.py documentos/hospital
python3 teste_trajetoria.py documentos/engenharia
python3 teste_trajetoria.py documentos/advocacia
python3 diag_encoder.py     # o custo é o tamanho do documento?
python3 diag_chunk.py       # o chunking reduz o custo?
```

Sem o encoder vivo, cada chamada sobe um processo e paga ~7 s de import do
torch. Para medir o caminho do produto, suba o servidor:

```bash
python3 "$WNNEX_EMBEDDER_PATH" --servidor &
```

## O que cada teste responde

| script | pergunta |
|---|---|
| `teste_trajetoria.py` | o documento líder muda quando o assunto muda? a força cai? |
| `diag_encoder.py` | o custo escala com o **tamanho** ou com a **quantidade** de textos? |
| `diag_chunk.py` | fatiar em 256 caracteres reduz o custo do encoder? |

## O que observar

- **`max` abaixo de 0,399** = nenhum documento no assunto (o piso está em
  `kPisoDeAssunto`, `include/winnex/anexos.hpp`). O sistema deve recusar, não
  apontar o menos irrelevante.
- **`max` caindo ao longo dos turnos** = a medida de afastamento funciona.
- **Com 1 documento, a fração é sempre 100%** — por construção. O servidor
  reporta `fracao_significativa: false` e o painel mostra só a força.
