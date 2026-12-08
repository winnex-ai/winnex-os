# memoria — the admin's permanent memory

What the admin uploads through the panel lives here: vectorised, organised by
group, and it is **what a visitor of that group receives in the prompt**.

The study preceding this code — with the measurements, the three possible
architectures and the reason for each choice — is in
`analises/MEMORIA_PERMANENTE_ADMIN_20261121.md`.

---

## Why a directory per group, and not an index with a filter

Measured (§4 of the study): the `Store` in `winnex-claude-men` keeps `docs.enc`,
`vectors.enc` and a `manifest.json` that holds only **a count per source**. It
does not filter by metadata — `search()` accepts no filter.

So there are two ways out: modify `Store.search` (code shared with the operator's
own session memory) or **give each group its own index**. The second was chosen
for a reason that is not performance:

> a group does not see another because **there is nothing to filter** — the
> search opens the directory of the visitor's group, and only that one.

This removes the class of defect this project has already fixed twice (workspace
per role, session per question): isolation that depends on a condition written in
Python is the isolation that fails when the condition changes.

---

## Structure

```
~/.winnex-memoria/
  grupos/<sha256(group)[:16]>/     docs.enc  vectors.enc  manifest.json
  entrada/<sha256(file)>/          the ORIGINAL file the admin uploaded
  registro.jsonl                   doc_id → group, from, to, file, state
```

- **`grupos/`**: one `Store` index per group, encrypted at rest with the same key
  as `men` (`~/.winnex-men/secret.key`, Fernet). The vectorised `%` is
  `manifest.count / documents of the group in the registry`.
- **`entrada/`**: the original file, 0700, **never deleted**. The source of truth
  for a document is what the admin uploaded — changing the encoder or redoing OCR
  requires the original, not the already-vectorised text.
- **`registro.jsonl`**: append-only, one line per document. It keeps the scope
  (group, from whom, to whom) because `Store` has nowhere to put it.

The group name is a **hash, not text** — the same reason the account and the
session use one: the path shows up in `ls`, in logs and in support, and
`contracts-2026` in a directory name is information in clear text.

---

## The flow

```
admin: file + group + users
   │
   ▼  POST /demo/admin/memoria/upload   (role == admin)
registro.jsonl  state="received"  +  entrada/<sha>/<name>

       queue (separate process, one batch at a time)
   │  1. winnex-code --extrair-texto <file>       (no model)
   │  2. split into chunks (~800 chars, overlap 100)
   │  3. Store(...).merge_documents(chunks)       (appends, does not rebuild)
   │  4. registro.jsonl  state="vectorised"
   ▼
panel: GET /demo/admin/memoria   →  % per group, what failed, what is queued
```

### Why vectorisation is a queue and not part of the upload

Measured (§10): encoder load **2.4 s**, build of 3 documents **0.48 s**. For 100
documents of 10 pages that is minutes. An HTTP request that takes minutes is not
an upload — it is a timeout waiting to happen, and the panel would show a frozen
bar (the defect `/demo/admin/barra` already documents).

The queue processes **batches**: the encoder is paid once per batch, not per file.

---

## Two rules the code must respect

1. **`merge_documents`, never `add`.** `add` rebuilds the whole index: uploading
   10 documents re-embeds the group's entire corpus.
2. **Ingestion does not use nano's `ChunkEngine`.** Measured: it is
   *model-driven* and, without a model on the other end, returns
   `[{doc_id: -1, text: ""}]`. It exists so the model decides boundaries; memory
   splits by size, as the site's collector already does.

## What does not exist yet

- **Group as an entity.** There is no group registry: the first version is created
  at upload time ("this document goes to these e-mails") and records the relation
  here. A registry added later reads this record; it does not replace it.
- **The lookup in the answer.** The step that makes the visitor actually *receive*
  the memory does not exist yet. It touches every turn's prompt and needs a test
  that proves both sides: that the group's own visitor receives it, and that
  someone outside does not.
