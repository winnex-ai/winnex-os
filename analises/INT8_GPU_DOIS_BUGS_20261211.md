# Os dois bugs do caminho int8 na GPU, e o A/B que não media nada

**Data:** 2026-12-11
**Origem:** três pedidos — documentar a anatomia do token, investigar o SIGSEGV
do encoder, e completar o A/B do cache int8 que "parou em 0 tokens".

---

## 0. O resumo

O A/B do cache int8 nunca poderia ter funcionado, e a razão não é `end_turn`
cedo: **o `.wnxf` em modo `device` recusava toda requisição** com
`weight not resident`, e o A/B comparava duas variáveis de ambiente que não
mudam nada no caminho que o notebook serve.

Enquanto isso, o SIGSEGV do encoder tem 12 despejos de pilha no disco, todos
**anteriores às correções de hoje**, e todos no caminho de **decode da GPU** —
não no encoder.

| pergunta | resposta | evidência |
|---|---|---|
| o A/B do cache int8 mede o cache? | **não** — em nenhum dos três modos testados | `device`+safetensors nunca chama `load_layer`; `stream`+`.wnxf` usa outro transpositor; `cpu`+`.wnxf` é o único com dois lados |
| o `.wnxf` em `device` serve? | **não**, antes de hoje | 3 linhas de log + erro reproduzido |
| o SIGSEGV é do encoder? | **não** — é do decode | 12 despejos, frames resolvidos |
| o encoder ainda morre? | **não reproduzido** | 4 condições locais, 22/22 HTTP 200 |
| o interruptor `WINNEX_NO_INT8_CACHE` funciona? | **sim** | a linha `[int8] cache de pesos ligado` some com a variável |

---

## 1. O bug que fazia o `.wnxf` recusar toda requisição

### 1.1. O sintoma

```
[int8] cache de pesos ligado: a transposicao de [out][in] deixa de ser por token
[sg-core] opencl escolhido: "NVIDIA GeForce RTX 5060 Ti" ...
[gpu] fit=1 warmed=1 total=14.99GB dev_total=15.48GB dev_free=14.84GB devbytes=3.39GB
[sg-core] ouvindo em http://127.0.0.1:31983/v1
```

O motor sobe, diz `warmed=1` e `devbytes=3.39GB` — os pesos estão na placa. A
primeira requisição:

```
{"type":"error","error":{"message":"ForwardGpu: weight not resident: L0.q_proj"}}
```

Nenhuma requisição funcionava. Não era intermitente, não dependia de contexto,
não dependia da placa: **zero**.

### 1.2. A causa

`warm_stream_layer_int8` sobe as sete projeções pelo `matmul_device_int8`, que
guarda o byte em `tagged_q8` — um mapa separado de `tagged`, porque o formato é
outro e misturar faria `release_layer` devolver o buffer errado.

`matmul_device`, que é o que o `run_layer` usa, consultava `tagged_q8` aqui:

```cpp
if (tag != nullptr && seq == 1) {        // <- só o decode
    auto q8it = impl_->tagged_q8.find(tag);
    ...
}
cl_mem bw = impl_->weight_buffer(nullptr, ..., tag, /*require_existing=*/true);
```

O prefill é `seq > 1`. Então ele pulava o bloco, caía em `weight_buffer` com
`require_existing=true`, procurava a tag em `tagged` — onde o byte nunca
esteve — e lançava. **E toda requisição começa com um prefill.**

O comentário no código já registrava a metade do caminho:

> O `run_layer` nao sabe disso: ele pede `L0.q_proj` e espera encontrar. A
> primeira versao desta ligacao deixou essa ponte faltando, e o motor morreu
> com "weight not resident: L0.q_proj" no primeiro prefill — o warmup tinha
> subido o byte, mas ninguem procurava ali.

A ponte foi posta só para `seq == 1`. O prefill ficou de fora, e com ele a
requisição inteira.

### 1.3. Por que o caminho f32 não tinha o buraco

`warm_device_weights` sobe as projeções para `tagged` **em todos os modos**.
O int8 nasceu só no decode, e "só no decode" quer dizer "nunca".

### 1.4. A correção

Três peças:

1. **`gemm_bias_int8`** — o kernel do prefill. Carrega `char` e multiplica pela
   escala por linha **depois** da redução. Apontar um buffer de byte para o
   `gemm_bias` de float leria 4 bytes por peso, que é exatamente o que o
   formato existe para não fazer. Layout `[out][in]` porque a transposição já
   acontece uma vez por camada no warmup, e a leitura crua perde 9× de banda
   (medido: 2,276 ms contra 0,252 no gate_proj do 14B).
2. **O despacho** para `seq > 1` em `matmul_device`, procurando em
   `tagged_q8` antes de `weight_buffer`.
3. **`lanca_gemm_int8_tag`** — o par do `lanca_gemv_int8_tag`, compartilhando
   os mesmos buffers de scratch (`ba`, `bc`, `bb`). Duplicar a alocação criaria
   dois conjuntos que nunca rodam juntos e sempre custam VRAM.

### 1.5. O teste que faltava

Todas as seções do `sg_prova_int8_gpu` mediam `seq == 1`. O caminho do prefill
não existia, então nenhuma o exercitava — o mesmo padrão do `tile_m=256`
documentado no cabeçalho do `test_gpu_paridade`: **um teste cujo `seq` não chega
no caminho novo não o cobre.**

A seção 6.5 nova sobe a tag pelo caminho de produção (`matmul_device_int8`) e
compara 64 posições contra o host:

```
=== 6.5 o prefill (seq > 1) da mesma tag int8 ===
  [ok] o prefill acha o peso int8 residente (seq > 1)       sim
  max|d| no prefill  5.960e-08   (indice 447488 de 622592)
  [ok] o prefill bate com o host                            max|d| = 0.000000
```

### 1.6. O segundo `.wnxf`

Depois da correção, o motor parou de recusar e passou a responder
`!!!!!!!!!!!!!!!!`. **Não era o mesmo bug.** O `.wnxf` em disco é de 28/nov e
foi escrito pelo escritor errado:

```
[FALHOU] o .wnxf tem escalas validas em todo tensor INT8
         144 saudaveis, 109 com escala NaN/negativa
ATENCAO: este arquivo e' anterior a correcao do escritor.
O kernel NAO e' a causa; ele reproduz o que o arquivo diz.
```

Regenerado com o `sg_converter` de hoje, a partir do mesmo safetensors:

```
[ok] o .wnxf tem escalas validas em todo tensor INT8   253 saudaveis, 0 com escala NaN/negativa
```

E o motor serve texto correto:

> O Rio Araguaia é um dos principais rios do Brasil, com cerca de 2.000 km de
> extensão, que corta o norte do país, passando por estados como Goiás, Mato
> Grosso e Mato Grosso do Sul.

---

## 2. O A/B do cache int8: por que ele não podia medir

### 2.1. O que o notebook fazia

```python
com_cache = medir_uma_requisicao("com cache int8")
sem_cache = medir_uma_requisicao("sem cache (WINNEX_NO_INT8_CACHE=1)",
                                 extra_env={"WINNEX_NO_INT8_CACHE": "1"})
```

Duas medidas, uma variável de ambiente, e a expectativa de que `load` caia.

### 2.2. Por que as duas colunas eram idênticas

O notebook serve **safetensors**, não `.wnxf`. Em modo `device`,
`run_layer` faz:

```cpp
if (device_weights_) load_layer_shallow(layer, w);
else                 load_layer(layer, w);
```

`load_layer` — a única função que consulta `int8_cache` e chama
`int8_transposto` — **nunca é chamada**. `load_layer_shallow` não toca em
projeção nenhuma.

Então `WINNEX_NO_INT8_CACHE` não tem o que desligar: o cache não é consultado
em nenhum dos dois lados. As duas colunas darem `load = 0,010` não era o motor
"não ganhando"; era o A/B comparando uma variável com ela mesma.

E o `.wnxf`, que é onde o cache importa, **recusava toda requisição** antes da
§1. O notebook nunca poderia ter medido o cache com o modelo que ele sobe.

### 2.3. O que a medição correta mostra

O `load` cai onde deve? Sim, mas não no caminho do notebook. Medido com
safetensors em `device`, antes e depois não há diferença — porque não há
transposição nenhuma. Medido com `.wnxf` em CPU (o caminho que o cache serve):

| configuração | parede | tok/s | `load`/camada | `TOTAL` |
|---|---|---|---|---|
| sem cache | 294,7 s | 0,16 | 70,1 ms | 4.470 ms/tok |
| com cache | 100,0 s | 0,48 | 0,015 ms | 1.511 ms/tok |

`load` caiu 4.600× e o token 2,96×. A correção é real; o A/B do notebook é que
não podia vê-la.

### 2.4. O `stream` também não mede — e a medição é que diz isso

A opção 1 acima parecia certa: converter para `.wnxf` e rodar o A/B em `stream`,
que é o caminho de uma camada por vez. Foi medido, e **refutou a hipótese**:

| `stream` + `.wnxf` | `load`/camada | `TOTAL` |
|---|---|---|
| com cache | 0,011 ms | 2.840 ms/token |
| `WINNEX_NO_INT8_CACHE=1` | 0,010 ms | 2.843 ms/token |

Idênticos, e o interruptor **funciona**: com a variável ligada, a linha
`[int8] cache de pesos ligado` não sai no log. O que não tem dois lados é o
caminho. Em `stream`, `run_layer` sobe a camada por `warm_stream_layer_int8`,
que lê o payload com `int8_emprestado` e o transpõe num **laço local** — não
passa por `load_layer` nem por `int8_cache`. O `load` que o `[decode]` reporta
em `stream` é o `load_layer_shallow` (normas e vieses), 0,011 ms.

Quem consome `int8_cache` é o caminho **sem device**: o laço de `projecao()` no
host. Medido com `WINNEX_WEIGHT_MODE=cpu` sobre o mesmo `.wnxf`:

| `cpu` + `.wnxf` | `load`/camada | `TOTAL` |
|---|---|---|
| sem cache | **69,768 ms** | 2.866 ms/token |
| com cache | **0,015 ms** | 175 ms/token |

`load` caiu **4.651×** e o token **16,4×**. A tabela da §2.3 é deste modo.

**Um efeito colateral medido, e declarado:** no lado sem cache o motor gerou 64
tokens de bytes que não são UTF-8 (`0xbf` no meio de uma string) e o cliente
não decodificou o corpo. O tempo vale — o motor registrou `saida=64` — e o
texto não. O lado com cache respondeu texto normal. As matrizes deveriam ser a
mesma, então isso é um defeito aberto, não uma consequência esperada do
interruptor.

A lição é a mesma da §2.2, um nível adiante: **não basta escolher o arquivo
certo; é preciso escolher o caminho que consulta a variável.** Três tentativas
foram necessárias para o A/B ter dois lados — `device`+safetensors (nunca roda
`load_layer`), `stream`+`.wnxf` (roda outro transpositor), e `cpu`+`.wnxf`
(este, o único com dois lados).

### 2.5. O que fazer com a seção

O A/B de `WINNEX_NO_INT8_CACHE` só tem sentido **com o `.wnxf`, e em `cpu`**.
As opções que a análise considerou, e o que sobrou delas:

1. Converter o checkpoint para `.wnxf` no notebook (o `sg_converter` está no
   dataset) — **feito**. Era necessário, e não era suficiente.
2. Rodar em `stream` — **medido e descartado**: aquele caminho não consulta o
   cache (§2.4).
3. Rodar em `cpu` — **é o que ficou**. É o único modo em que `load_layer`, o
   consumidor do cache, roda por token.
4. Dizer que o A/B não se aplica ao caminho medido, e medir o que se aplica
   (o `lm_head` int8, que **está** ligado nos dois lados do notebook) — feito
   em paralelo, na seção 5, porque é outra pergunta e vive em outro modo.

---

## 3. O SIGSEGV: não é do encoder

### 3.1. Os despejos

`/tmp/sg-core-segv.txt`, de 2026-12-10 23:44, tem **12 despejos** de pilha.
Resolvidos com `addr2line` contra o binário de então:

```
pid 899620: _Unwind_Resume -> ForwardEngine::ForwardEngine(cold)
            -> warm_stream_layer_int8 -> run_layer -> atender -> main
pid 900664: _Unwind_Resume -> prefill_hidden(cold)
            -> warm_stream_layer_int8 -> run_layer -> atender -> main
pid 1414788: atender -> (string construct) -> atender
pid 1417804: atender -> RoPEInvFreq -> atender
pid 1518917: _GLOBAL__sub_I_onnx -> Wnxf::to_float_interface -> run_layer -> Motor::gerar
```

**Nenhum frame é do encoder.** São `warm_stream_layer_int8`, `run_layer`,
`prefill_hidden`, `Motor::gerar` — o caminho de geração. O padrão dominante
(`_Unwind_Resume` → destrutor `cold`) é uma exceção lançada durante a subida do
peso int8, com o desenrolar da pilha encontrando corrupção.

A data é decisiva: **2026-12-10 23:44**, antes do commit `894d763` (12-11 00:27,
a transposição por token) e antes do `1ea519b` (01:05, `lm_head` int8). O
código que morreu não é o de hoje.

### 3.2. O encoder, medido

Quatro condições locais, com o motor de produção ocupando 8,2 GB:

| condição | requisições | resultado |
|---|---|---|
| encoder na GPU ao lado do 4B | 8 | 8× HTTP 200 |
| VRAM apertada a 1,76 GB livres | 6 | 6× HTTP 200 |
| `ulimit -v 11 GB` | — | GPU recusa, encoder cai para CPU **com motivo no log** |
| `MemoryMax=13G`, sem swap | 8 | 8× HTTP 200 |

RSS do encoder: 1,30 GB. A T4 tem ~13 GB de RAM de host contra os 31 GB desta
máquina.

E os runs de v4/v5 da T4 **não exercitam o encoder**: a palavra `encoder`
aparece 0 vezes nos logs. O SIGSEGV do encoder vem do notebook v30, não do
caminho que os runs recentes usam.

### 3.3. O que continua aberto

Não reproduzido não é resolvido. O que falta é o despejo da T4:

```python
amb["TREE_SEGV_PATH"] = "/tmp/sg-core-segv.txt"
# depois de qualquer falha:
print(Path("/tmp/sg-core-segv.txt").read_text(errors="replace")[-3000:])
```

O handler `ao_segv` (`serve.cpp:112`) já escreve `backtrace` +
`backtrace_symbols_fd` e re-levanta o sinal com `SA_RESETHAND`. Numa T4 os
frames virão com endereço, e o `addr2line` contra o binário do run resolve —
mesmo procedimento que resolveu os 12 despejos acima.

---

## 4. O que foi corrigido, verificado, e o que não foi

**Corrigido e com teste:** o prefill do peso int8 (seção 6.5, `max|d|` =
5,96e-08); o `.wnxf` regenerado (253 escalas saudáveis contra 109 corrompidas).

**Verificado:** `sg_gpu_paridade` passa; o safetensors em `device` continua
gerando texto correto; o `.wnxf` em `device` gera texto correto a 29,3 tok/s.

**Não corrigido:** o A/B do notebook (precisa do `.wnxf`, §2.4); o SIGSEGV da
T4 (precisa do despejo de lá, §3.3).

---

## 5. A suíte: 25 de 26, e a que falha não é desta sessão

```
96% tests passed, 1 tests failed out of 26

The following tests FAILED:
	 22 - sg_recusa (Failed)                                gpu
```

`sg_recusa` falha, e **não é regressão desta sessão**. Verificado com um
worktree em `HEAD~2` (`4a75deb`, antes do kernel `gemm_bias_int8` e antes dos
dois commits de hoje), compilado do zero:

```
modo=cpu gpu=0 causa=3
motivo: device mode was accepted for a 7.5 GB model (of 15.5 GB total) but
        the weight upload FAILED.
  [FALHA] a mensagem cita o livre exatamente quando ele foi medido
```

A falha é idêntica. A causa:

O teste constrói `Vazio`, um `Pesos` falso que responde `has() == false` para
todo nome e devolve `{}` em `to_float_interface`. Ele existe para exercitar a
REDAÇÃO da recusa, não o upload. Mas `eng.enable_gpu()` chama
`warm_device_weights()`, a camada 0 não sobe em int8 (`int8_emprestado` de um
`Pesos` vazio é ponteiro nulo), cai em `warm_stream_layer`, e a primeira
projeção chama `gpu_->matmul(..., W.data(), ...)` com `W` **vazio** —
`W.data()` de um vetor vazio pode ser nulo, e `weight_buffer` lança
`ForwardGpu: weight not resident: L0.q_proj`.

A exceção é capturada em `warm_stream_layer`, que devolve `false`;
`warm_device_weights` devolve `false`; e o motor escolhe `RecusaGpu::UploadFalhou`
— que é a causa certa para o sintoma errado. A asserção que falha é:

```cpp
checar(falou_do_livre == mediu,
       "a mensagem cita o livre exatamente quando ele foi medido");
```

Com `causa == UploadFalhou` a mensagem não fala do livre, mas
`recusa_livre_medido()` diz que a fonte respondeu — as duas coisas divergem.

**Por que não corrigi agora:** a correção tem duas formas e as duas mudam o
que o teste afirma, não o motor. (a) O teste podia pular a asserção para
causas que não são `NaoCabe` — ela já está aninhada em `if (causa == NaoCabe)`
para o bloco 2, mas não para o bloco 1. (b) `matmul` podia recusar `W` nulo
com uma mensagem própria em vez de "weight not resident", porque um `W` nulo
não é uma tag ausente. A (b) é a que vale — o erro de hoje já custou uma
sessão e a mensagem esteve a um `grep` de enganar. Mas é mudança de mensagem
de erro num caminho de produção, e precisa de decisão, não de reflexo.

Fica registrado aqui com o comando que reproduz, em vez de "um teste falhou".

