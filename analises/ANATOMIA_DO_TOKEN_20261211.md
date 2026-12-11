# A anatomia do token: decomposição por fase de um motor de inferência nativo

**Data:** 2026-12-11
**Motor:** `sg-core` — C++17/C++20, OpenCL via `dlopen`, sem runtime de ML embaixo
**Modelo de referência:** Qwen3-4B (36 camadas, hidden 2.560, 32 cabeças ×
head_dim 128, intermediate 9.728, vocab 151.936)
**Placas:** RTX 5060 Ti 16 GB (local) e NVIDIA T4 16 GB (Kaggle)

---

## 1. O que este documento é

Uma frase de resultado de benchmark — "43 tok/s" — não é um diagnóstico. Ela
agrega 36 camadas × 7 projeções × 4 fases num único número, e números
agregados escondem exatamente a informação que decide o que otimizar.

Este documento registra a **decomposição por fase do custo de um token**, o
instrumento que a produz, e — mais importante — os três casos em que essa
decomposição **refutou** a conclusão que o número agregado sugeria.

A contribuição que se reivindica aqui não é a tabela. É o **método**: um
instrumento que mede fases separadas, com um resíduo (`NÃO MEDIDO`) explícito
que diz quanto do tempo ficou fora do instrumento. Um instrumento que mede 66%
de uma camada e cala sobre os outros 34% não é um diagnóstico — é um palpite
com casas decimais.

---

## 2. O instrumento

`PhaseTimers` é uma struct global em `forward.cpp`, com um `ScopedTimer` que
acumula em slots `double` por fase. A ligação é por variável de ambiente e por
flag de linha de comando; a flag vence.

```
WINNEX_PHASE_TIMERS=1          variável de ambiente
--medir-fases / --sem-medir-fases    linha de comando (vence o ambiente)
```

As fases medidas, por camada, no decode (`seq_len == 1`):

| slot | o que mede |
|---|---|
| `qkv` | as três projeções Q/K/V |
| `attn` | a atenção em si, separada da montagem de Q/K/V |
| `oproj` | a projeção O, sozinha |
| `mlp` | gate + up + down + SiLU |
| `norm` | RMSNorm (entrada e pós-atenção) |
| `rope` | RoPE |
| `kvmem` | o `memcpy` de K/V para o cache |
| `load` | `load_layer` — o carregamento dos pesos |
| `NAO_MEDIDO` | `1 camada − Σ fases` |

A última linha é a que dá valor ao resto. Sem ela, cada fase medida parece
maior do que é e o diagnóstico fecha cedo.

### 2.1. Um defeito de instrumento que custou uma sessão inteira

A flag `--medir-fases` **não ligava nada**. O campo `medir_fases` era escrito
em quatro lugares e lido em zero. O estado real vinha de `getenv`, avaliado na
inicialização estática de `forward.cpp` — antes de `main` existir.

O sintoma foi exatamente o que um instrumento quebrado produz: a flag foi
ligada, nada apareceu, e a conclusão natural ("o motor não tem essa informação")
estava errada. A correção foi tri-estado (`-1` = ninguém decidiu) mais um setter
em runtime (`ForwardEngine::fases_ligar`), porque `setenv` depois do
`static`-init não muda o que já foi lido.

**Lição registrada:** um instrumento que não mede precisa *falhar alto*. Um
`false` silencioso é indistinguível de "esta fase não existe".

---

## 3. O resultado, e o que ele refutou

### 3.1. A fase dominante era `load`, não I/O (CPU)

Primeira medição com o instrumento funcionando, Qwen3-4B em CPU:

```
1 camada = 84,56 ms
  load   = 71,54 ms   (84,6%)
  attn   =  0,001 ms
```

`load` é o nome que o motor dá ao carregamento dos pesos. A leitura natural é
**I/O de disco**. Estava errado: o arquivo tem 4,03 GB, o mmap é preguiçoso e o
disco entrega 6,40 GB/s — 0,63 s para o modelo inteiro, uma vez.

O que `load` media era `Wnxf::int8_transposto`: alocar uma matriz nova e
transpor, para as sete projeções de cada camada, **a cada token**. Trabalho
`O(out·in)` que não depende do token. Medido isoladamente: 74,4 ms por camada,
2.679 ms por token.

Correção: materializar a transposição **uma vez por camada**, preguiçosamente.

| configuração | parede | tok/s | `load`/camada | `TOTAL` |
|---|---|---|---|---|
| sem cache | 294,7 s | 0,16 | 70,1 ms | 4.470 ms/tok |
| com cache | 100,0 s | 0,48 | 0,015 ms | 1.511 ms/tok |

`load` caiu 4.600×; o token, 2,96×. **A diferença entre as duas quedas é o
diagnóstico**: `load` era 84% do token e deixou de ser, e o que sobrava era
outra coisa — que o instrumento então nomeou.

### 3.2. A correção move o gargalo, não o elimina

Com `load` resolvido, o mesmo instrumento apontou `lm_head = 1.448 ms`, 96% do
token. Ele lia a tabela `vocab × H` — 151.669 × 2.560, 1,55 GB em f32 — para
produzir **um** vetor de logits, e desquantizava 580 MB por token para isso.

Correção: enviar o payload int8 direto ao kernel, sem materializar f32.

| etapa | `lm_head` | token |
|---|---|---|
| antes | 1.448 ms | 1.511 ms |
| depois | 137 ms | 238,8 ms |

Mesmo pedido de 192 tokens, a cadeia inteira: **275,6 s → 47,1 s (5,86×)**. Em
nenhum passo o teto de banda foi o que limitou — cada correção moveu o gargalo
de lugar. É o que se quer de uma correção, e é o que um número agregado nunca
mostra.

### 3.3. Na GPU, a fase dominante é outra

Mesmo instrumento, mesmo modelo, modo `device`, `--medir-fases` ligado:

| fase | ms/camada | % da camada |
|---|---|---|
| `mlp` | 0,447 | 48,6% |
| `attn` | 0,265 | 28,8% |
| `qkv` | 0,106 | 11,5% |
| `oproj` | 0,078 | 8,5% |
| `load` | 0,003 | 0,3% |
| `NAO_MEDIDO` | 0,055 | 6,0% |
| **1 camada** | **0,92** | |
| `lm_head` | 2,80 | (fora da camada) |
| **TOTAL** | **35,46 ms/token** | **28,2 tok/s** |

Duas leituras mudam na placa:

1. **`load` deixa de existir como problema nos dois modos** — 0,003 ms aqui e
   0,015 ms no CPU. A correção não é artefato do caminho de CPU.
2. **A fase dominante passa a ser o MLP, não a atenção.** Otimizar `attn`
   primeiro seria olhar para o segundo lugar.

E um terceiro número que só a placa produz: `NAO_MEDIDO` cai de 66% (CPU) para
6% (device). No CPU, dois terços da camada estavam fora do cronômetro; no
device, o instrumento enxerga quase tudo.

### 3.3.1. O caminho int8 completo, e o que ele revelou

O `.wnxf` servido em modo `device` é o caminho que o formato existe para
permitir: pesos em byte na placa, cache de transposição ligado, `lm_head`
int8. Medido, mesma máquina, mesmo pedido de 256 tokens:

| caminho | TOTAL | tok/s | `load`/camada |
|---|---|---|---|
| safetensors bf16 (`device`) | 35,46 ms | 28,2 | 0,003 ms |
| `.wnxf` int8 (`device`) | 34,1 ms | 29,3 | 0,005 ms |

A diferença é pequena, e isso é um resultado — não uma decepção. Nesta placa o
decode **não é limitado por banda de peso**: 4,03 GB por token a 34 ms seriam
118 GB/s, muito abaixo dos ~448 GB/s de pico. O que limita é o lançamento de
kernel e a latência de sincronização por projeção (7 × 36 = 252 por token), que
o formato não muda. A economia de banda do int8 só vira velocidade quando a
banda é o teto — e aqui não é.

É exatamente o tipo de conclusão que o número agregado esconde: "int8 é igual a
bf16" e "int8 economiza metade dos bytes" são ambos verdade, e só a decomposição
diz qual dos dois importa nesta máquina.


### 3.4. `NAO_MEDIDO` negativo: o instrumento se audita

Numa medição, `NAO_MEDIDO` saiu **−5%**. Um resíduo negativo é impossível se as
fases são disjuntas e a camada é o todo — e foi exatamente o que revelou que
dois `ScopedTimer` aninhavam sobre a mesma região. O slot não estava errado por
imprecisão; estava errado por **contagem dupla**, e o sinal denunciou.

Um instrumento que só reporta o que mediu não tem como se auditar. O resíduo é
o que transforma a tabela num argumento.

---

## 4. Por que isso é raro, e por que importa

Projetos de inferência publicam tok/s, latência p50/p95, e — nos melhores casos
— um profiling de kernel via Nsight ou `torch.profiler`. O que **não** é comum
é uma decomposição por fase que:

1. **Cobre o caminho de produção**, não um microbenchmark isolado. Os números
   acima saem do mesmo binário que serve o modelo, sob o mesmo `serve.cpp`.
2. **Publica o resíduo.** Um profiling de kernel mede kernels; tudo que não é
   kernel (montagem de Q/K/V no host, cópias, sincronizações) desaparece. Aqui
   ele tem nome e porcentagem.
3. **É a mesma tabela em CPU e em GPU**, o que permite comparar a *forma* do
   custo, não só a magnitude.
4. **Se audita pelo sinal.** O resíduo negativo é uma asserção de consistência
   que o próprio instrumento verifica.

O valor prático é direto: em cada um dos três casos acima, o número agregado
apontava para o lugar errado. Um motor que mede 29% do seu próprio teto não
sabe se os 71% são atenção, MLP, ou custo de lançamento de kernel — e sem essa
distinção o número mais importante do projeto é um beco sem saída.

---

## 5. Limites deste documento

O que **não** está medido, e por que:

- **`NAO_MEDIDO` no CPU ainda é 66%.** A decomposição é boa em `device` e
  incompleta em CPU. As fases que faltam estão nomeadas na §2; o que falta é
  instrumentá-las.
- **Uma placa, um modelo.** Toda a tabela é Qwen3-4B em duas GPUs de 16 GB. A
  forma do custo deve se manter em outros tamanhos; a magnitude, não.
- **A medição de GPU usou média acumulada.** O `[decode]` reporta a média desde
  o início do processo, não o regime. Medido: numa execução de 243 tokens o
  `lm_head` deu 29,01 → 25,09 → 22,19 (decrescente, convergindo para 10,67
  medido em processo novo). Os números da §3.3 são de regime, medidos após
  aquecimento — mas a diferença de 2× entre média acumulada e regime é real e
  precisa ser dita, não escondida.
- **Prefill não está nesta decomposição.** Ele tem slots próprios
  (`p_proj`, `p_attn`, `p_mlp`, `p_norm`, `p_rope`, `p_kv`, `p_load`), medidos
  com `seq_len > 1`, e merece documento próprio.

---

## 6. Como reproduzir

```bash
# CPU
./build/sg-core /caminho/qwen3-4b --bind 127.0.0.1 --port 31990 --medir-fases

# GPU (modo device)
./build/sg-core /caminho/qwen3-4b-formato-wnxf --bind 127.0.0.1 --port 31990

# uma requisição; o relatório sai no log ao encerrar o turno
curl -s -X POST http://127.0.0.1:31990/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3-4b","max_tokens":256,
       "messages":[{"role":"user","content":"..."}]}'

# o relatório
grep -E "DECODE/camada|DECODE/token|^\[phase\]|NAO_MEDIDO" serve.log
```

O relatório final tem dois formatos, com nomes de chave diferentes — um
defeito conhecido, registrado aqui para que quem ler o log não o confunda com
dois números:

```
[decode] ... | 1 camada=0.920  fases=0.865  NAO_MEDIDO=0.055 ms
DECODE/camada: medido=0.920  fases=0.865  NAO_MEDIDO=0.055
```

---

## 7. Referência de código

| arquivo | o que está lá |
|---|---|
| `sg-core/src/forward.cpp` | `PhaseTimers`, `ScopedTimer`, `fases_ligar`, `materialise_int8` |
| `sg-core/src/serve.cpp` | `--medir-fases`, o relatório de encerramento |
| `sg-core/src/forward_gpu.cpp` | os kernels; `[gpu]` e o relatório de device |
| `sg-core/tests/test_cache_int8.cpp` | o teste que prova que o cache é lido, não só escrito |
