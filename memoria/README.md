# memoria — a memória permanente do admin

O que o admin sobe pelo painel fica aqui, vetorizado, organizado por grupo, e é
**o que o visitante do grupo recebe no prompt**.

O estudo que precede este código — com as medições, as três arquiteturas
possíveis e o porquê de cada escolha — está em
`analises/MEMORIA_PERMANENTE_ADMIN_20261121.md`.

---

## Por que um diretório por grupo, e não um índice com filtro

Medido (§4 do estudo): o `Store` do `winnex-claude-men` guarda `docs.enc`,
`vectors.enc` e um `manifest.json` que tem só **contagem por fonte**. Ele não
filtra por metadado — `search()` não aceita filtro.

Então há duas saídas: mexer no `Store.search` (código compartilhado com a
memória de sessão do operador) ou **dar a cada grupo o seu índice**. A segunda
foi escolhida por um motivo que não é performance:

> um grupo não vê o outro porque **não há o que filtrar** — a busca abre o
> diretório do grupo do visitante e só ele.

Isso elimina a classe de defeito que este projeto já corrigiu duas vezes
(workspace por papel, sessão por pergunta): o isolamento que depende de uma
condição escrita em Python é o que falha quando a condição muda.

---

## Estrutura

```
~/.winnex-memoria/
  grupos/<sha256(grupo)[:16]>/     docs.enc  vectors.enc  manifest.json
  entrada/<sha256(arquivo)>/       o arquivo ORIGINAL que o admin subiu
  registro.jsonl                   doc_id → grupo, de, para, arquivo, estado
```

- **`grupos/`**: um índice `Store` por grupo, cifrado em repouso com a mesma
  chave do men (`~/.winnex-men/secret.key`, Fernet). O `%` vetorizado é
  `manifest.count / documentos do grupo no registro`.
- **`entrada/`**: o arquivo original, 0700, **nunca apagado**. A fonte de
  verdade de um documento é o que o admin subiu — trocar o encoder ou refazer
  um OCR exige o original, não o texto já vetorizado.
- **`registro.jsonl`**: append-only, uma linha por documento. Guarda o escopo
  (grupo, de quem, para quem) porque o `Store` não tem onde guardá-lo.

O nome do grupo é **hash, não texto** — o mesmo motivo que a conta e a sessão
usam: o caminho aparece em `ls`, em log e em suporte, e `contratos-2026` num
nome de diretório é informação em texto claro.

---

## O fluxo

```
admin: arquivo + grupo + usuários
   │
   ▼  POST /demo/admin/memoria/upload   (papel == admin)
registro.jsonl  estado="recebido"  +  entrada/<sha>/<nome>

       fila (processo separado, um lote por vez)
   │  1. winnex-code --extrair-texto <arquivo>       (sem modelo)
   │  2. divide em chunks (~800 chars, sobreposição 100)
   │  3. Store(...).merge_documents(chunks)          (acrescenta, não remonta)
   │  4. registro.jsonl  estado="vetorizado"
   ▼
painel: GET /demo/admin/memoria   →  % por grupo, o que falhou, o que está na fila
```

### Por que a vetorização é uma fila, e não parte do upload

Medido (§10): carga do encoder **2,4 s**, build de 3 documentos **0,48 s**. Para
100 documentos de 10 páginas são minutos. Uma requisição HTTP que leva minutos
não é um upload — é um timeout esperando acontecer, e o painel mostraria uma
barra travada (o defeito que o `/demo/admin/barra` já documenta).

A fila processa **lotes**: o encoder é pago uma vez por lote, não por arquivo.

---

## Duas regras que o código tem de respeitar

1. **`merge_documents`, nunca `add`.** `add` reconstrói o índice inteiro: um
   upload de 10 documentos reembeda o corpus todo do grupo.
2. **A ingestão não usa o `ChunkEngine` do nano.** Medido: ele é
   *model-driven* e, sem um modelo na outra ponta, devolve `[{doc_id: -1, text:
   ""}]`. Ele existe para o modelo decidir fronteira; a memória divide por
   tamanho, como o coletor do site já faz.

## O que ainda não existe

- **Grupo como entidade.** Não há cadastro de grupos: a primeira versão nasce
  no ato do upload ("este documento vai para estes e-mails") e grava a relação
  aqui. Um cadastro depois lê este registro, não o substitui.
- **A consulta na resposta.** O passo que faz o visitante *receber* a memória
  ainda não existe. Ele toca o prompt de todo turno e precisa de um teste que
  prove os dois lados: que o do grupo recebe, e que o de fora não recebe.
