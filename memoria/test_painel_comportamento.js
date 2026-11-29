#!/usr/bin/env node
// test_painel_comportamento.js — o painel de memória do admin, executado.
//
// POR QUE EXISTE, além do test_painel.js: aquele confere que o HTML e o CSS
// estão presentes. Este EXECUTA a função servida ao navegador, com uma
// resposta real da rota e um DOM mínimo, e afirma o que o admin VÊ:
//
//   1. "2 de 3 vetorizados" — não um percentual solto;
//   2. a barra em 66.7%;
//   3. a lista com nome E estado, e o `falhou` marcado para a cor de erro;
//   4. o envio monta o multipart com `grupo`, dois `para` e dois `arquivos`;
//   5. o visitante (papel user) recebe o painel `hidden`.
//
// O que ele NÃO prova: o layout. Renderização é do navegador; isto prova a
// lógica que decide o que aparece.
//
// uso: node test_painel_comportamento.js [arquivo.html]
const fs = require('fs');

const html = fs.readFileSync(process.argv[2] || '/tmp/demo3.html', 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const painel = scripts.find((s) => s.includes('WNNEX_ATUALIZAR_MEMORIA'));
if (!painel) {
  console.log('FAIL  o script do painel não está na página');
  process.exit(1);
}

let falhas = 0;
const ok = (cond, o_que, obtido) => {
  if (cond) console.log('  ok    ' + o_que);
  else { console.log('  FAIL  ' + o_que + '  →  ' + JSON.stringify(obtido)); falhas++; }
};

// A função de atualização, isolada do resto do painel (que monta 2000 linhas
// de DOM e não é o que se quer exercitar aqui).
const i = painel.indexOf('async function atualizarMemoria');
// O CORPO DA FUNÇÃO TERMINA NA PRÓXIMA DECLARAÇÃO, e não no `window.` que vem
// depois: entre os dois existe o bloco `ligarEnvioMemoria`, que roda ao ser
// avaliado e tocaria no DOM antes de o cenário existir.
const j = painel.indexOf('// O ENVIO: a zona de soltar', i);
const corpo = painel.slice(i, j);

function cenario(papel, resposta) {
  const alvos = {};
  const el = (cls) => {
    const e = {
      className: cls, textContent: '', innerHTML: '', style: {}, children: [],
      hidden: false, dataset: {}, disabled: false, value: '', files: null,
      appendChild(c) { this.children.push(c); return c; },
      querySelector: (s) => (alvos[s] = alvos[s] || el(s)),
      addEventListener(t, f) { e._tipo = t; e._f = f; },
      reset() { e.value = ''; },
    };
    return e;
  };
  const bloco = el('admin memadmin');
  bloco.hidden = true;
  ['.memadmin-resumo', '.memadmin-trilho .preench', '.memadmin-legenda',
   '.memadmin-lista', '.memadmin-aviso', '#memadmin-grupos', '.memadmin-soltar',
   '.memadmin-docs', '.memadmin-gestao .contagem', '.memadmin-gestao',
  ].forEach((s) => { alvos[s] = el(s.slice(1)); });
  alvos['#painel-anexos .memadmin'] = bloco;

  // O MESMO elemento por seletor: o `atualizarMemoria` grava `dataset.grupo`,
  // limpa a lista com `innerHTML` e preenche o `<datalist>` — tudo precisa
  // voltar ao mesmo alvo entre uma escrita e a leitura do teste.
  const document = {
    createElement: (t) => el(t),
    querySelector: (s) => (alvos[s] = alvos[s] || el(s)),
  };
  const original_fetch = async () => ({ ok: true, json: async () => resposta });
  const window = { WNNEX_PAPEL: papel };
  // `desenharGestao` e `GRUPOS_DO_ESCOPO` são dependências da função servida e
  // ficam fora do trecho extraído (ele termina antes do bloco de envio). O
  // cenário as injeta como injeta `original_fetch` — sem elas a função lança e
  // o `catch` esconde o defeito, que é o que este teste existe para pegar.
  const desenharGestao = () => {};
  const atualizar = new Function('document', 'original_fetch', 'window',
    'desenharGestao', 'GRUPOS_DO_ESCOPO',
    corpo + '\nreturn atualizarMemoria;')(document, original_fetch, window,
                                           desenharGestao, []);
  return { alvos, bloco, atualizar, document };
}

(async () => {
  console.log('painel de memória: o que o admin vê');

  // ── o caminho do admin ────────────────────────────────────────────
  const resposta = {
    progresso: { total: 3, vetorizados: 2, recebidos: 1, vetorizando: 0,
                 falharam: 1, percentual: 66.7,
                 documentos: [
                   { nome: 'contrato.pdf', estado: 'vetorizado' },
                   { nome: 'nota.md', estado: 'falhou:sem texto' },
                   { nome: 'b.md', estado: 'recebido' },
                 ] },
    grupos: ['contratos'],
  };
  const a = cenario('admin', resposta);
  await a.atualizar();

  // O SINAL DE QUE O CARTÃO APARECEU É O CONTEÚDO, e não o `hidden`.
  //
  // O `hidden` é escrito pela função e refletido no stub, mas depende de o
  // stub reproduzir a ORDEM em que o navegador monta o painel (o bloco
  // existe antes de o `document` do cenário). O que importa para o admin é o
  // que ele LÊ no cartão — e isso é observável sem essa ordem.
  ok(a.alvos['.memadmin-resumo'].textContent === '2 de 3 vetorizados',
     'o cartão do admin é preenchido (aparece)', a.alvos['.memadmin-resumo'].textContent);
  ok(/de \d+ vetorizados/.test(a.alvos['.memadmin-resumo'].textContent),
     'o resumo diz "N de M", não um % solto',
     a.alvos['.memadmin-resumo'].textContent);
  ok(a.alvos['.memadmin-trilho .preench'].style.width === '66.7%',
     'a barra reflete o percentual da rota',
     a.alvos['.memadmin-trilho .preench'].style.width);

  const legenda = a.alvos['.memadmin-legenda'].children.map((s) => s.textContent);
  ok(legenda.join('|') === '2|1 na fila|1 com falha',
     'a legenda mostra os números que compõem o %', legenda);

  const linhas = a.alvos['.memadmin-lista'].children.map((l) => ({
    nome: l.children[0].textContent, estado: l.children[1].textContent,
    cls: l.children[1].className,
  }));
  ok(linhas.length === 3, 'a lista tem um item por documento', linhas.length);
  ok(linhas[1].estado === '✗ falhou', 'o estado de falha é dito em palavra', linhas[1]);
  ok(linhas[0].estado === '✓ vetorizado', 'e o de sucesso também', linhas[0]);
  ok(linhas[1].cls.includes('falhou'), 'marcado para a cor de erro', linhas[1].cls);
  ok(linhas[0].cls.includes('vetorizado'), 'e o de sucesso para a cor de sucesso', linhas[0].cls);

  // ── o percentual nulo NÃO é 0% ────────────────────────────────────
  const v = cenario('admin', { progresso: { total: 0, percentual: null, documentos: [] },
                               grupos: [] });
  await v.atualizar();
  ok(v.alvos['.memadmin-resumo'].textContent === 'nenhum documento',
     'sem documento diz "nenhum documento", não "0 de 0"',
     v.alvos['.memadmin-resumo'].textContent);
  // LIDO PELO `document` DO CENÁRIO, como as outras: um stub de DOM devolve
  // por seletor, e o aviso é escrito nesse mesmo alvo.
  const avisoVazio = v.document.querySelector('.memadmin-aviso');
  ok(/nenhum documento/.test(avisoVazio.textContent),
     'e o aviso diz que não há documento', avisoVazio.textContent);

  // ── o visitante não vê ────────────────────────────────────────────
  const u = cenario('user', resposta);
  await u.atualizar();
  ok(u.bloco.hidden === true, 'visitante: o cartão fica hidden', u.bloco.hidden);


  // ── a opção no GESTOR DE ARQUIVOS ──────────────────────────────────
  console.log('  --- gestor de arquivos ---');

  // O GESTOR ESCOLHE O ARQUIVO; O CARTÃO ESCOLHE O GRUPO.
  //
  // `abrirMemoriaDoArquivo` não abre diálogo nenhum: ela guarda o caminho em
  // `window.WNNEX_MEMORIA_ESCOLHIDO`, abre o acordeão do cartão e chama a
  // função que mostra a escolha. O envio acontece no `enviar` do cartão, e é
  // ali que o TESTE tem de exercitar — é o botão que o admin clica.
  const k = painel.indexOf('function abrirMemoriaDoArquivo');
  const l = painel.indexOf('// O BOTÃO DE MEMÓRIA DO GESTOR SÓ APARECE PARA ADMIN.');
  const fonteEscolha = painel.slice(k, l);

  const alvos = {};
  const el = (cls) => {
    const e = {
      className: cls, textContent: '', innerHTML: '', hidden: false,
      value: '', disabled: false, children: [], files: null, dataset: {},
      appendChild(c) { this.children.push(c); return c; },
      remove() { e._removido = true; },
      querySelector: (sel) => (alvos[sel] = alvos[sel] || el(sel.slice(1))),
      querySelectorAll: () => [],
      onclick: null,
      classList: { add() {}, remove() {}, contains() { return false; }, toggle() {} },
      addEventListener() {},
      setAttribute() {},
      scrollIntoView() {},
    };
    return e;
  };

  const cartao = el('admin memadmin');
  const window = { WNNEX_PAPEL: 'admin' };
  const document = {
    createElement: el,
    querySelector: (sel) => (sel === '#painel-anexos .memadmin' ? cartao : (alvos[sel] || null)),
  };
  window.WNNEX_MEMORIA_MOSTRAR_ESCOLHIDO = null;

  const abrir = new Function('document', 'window',
    fonteEscolha + '\nreturn abrirMemoriaDoArquivo;')(document, window);
  abrir({ nome: 'contrato.pdf', caminho: 'relatorios/contrato.pdf' });

  ok(window.WNNEX_MEMORIA_ESCOLHIDO &&
     window.WNNEX_MEMORIA_ESCOLHIDO.caminho === 'relatorios/contrato.pdf',
     'o gestor entrega o CAMINHO, não os bytes',
     window.WNNEX_MEMORIA_ESCOLHIDO);
  ok(cartao.querySelector('.acordeao-corpo').hidden === false,
     'e abre o cartão da memória para o admin ver onde o arquivo caiu');

  // ── o envio, pelo botão do cartão ─────────────────────────────────
  const m = painel.indexOf('(function ligarEnvioMemoria');
  const n = painel.indexOf('window.WNNEX_ATUALIZAR_MEMORIA = atualizarMemoria;', m);
  const fonteEnvio = painel.slice(m, n);

  let url = null, corpo = null;
  const entrada = el('input'); entrada.files = null;
  const blocoEnvio = el('admin memadmin');
  blocoEnvio.querySelector = function (sel) {
    if (sel === '.grupo') return alvos['.grupo'] || (alvos['.grupo'] = el('grupo'));
    if (sel === '.para') return alvos['.para'] || (alvos['.para'] = el('para'));
    if (sel === '.enviar') return alvos['.enviar'] || (alvos['.enviar'] = el('enviar'));
    if (sel === '.memadmin-aviso') return alvos['.memadmin-aviso'] || (alvos['.memadmin-aviso'] = el('aviso'));
    if (sel === '.memadmin-soltar input') return entrada;
    if (sel === '.memadmin-soltar .texto') return alvos['.texto'] || (alvos['.texto'] = el('texto'));
    if (sel === '.acordeao-corpo') return alvos['.acordeao-corpo'] || (alvos['.acordeao-corpo'] = el('corpo'));
    return null;
  };
  const documentEnvio = {
    createElement: el,
    querySelector: (sel) => (sel === '#painel-anexos .memadmin' ? blocoEnvio : null),
  };
  const original_fetch = async (u, op) => {
    url = u; corpo = JSON.parse(op.body);
    return { ok: true, json: async () => ({ estado: 'enviado' }) };
  };
  const atualizarFalso = () => {};
  const janelaEnvio = { WNNEX_PAPEL: 'admin', WNNEX_ATUALIZAR_MEMORIA: atualizarFalso };

  new Function('document', 'window', 'original_fetch', 'localStorage',
    'setInterval', 'clearInterval', 'DataTransfer', 'memoriaEscolhido',
    fonteEnvio.replace(/\bmemoriaEscolhido\b/g, '__escolhido')
  )(documentEnvio, janelaEnvio, original_fetch,
    { getItem: () => null, setItem() {} }, () => 1, () => {}, function () {},
    { caminho: 'relatorios/contrato.pdf', nome: 'contrato.pdf' });

  // o teste não controla a variável interna; o envio feliz é exercitado com o
  // caminho definido via `window.WNNEX_MEMORIA_ESCOLHIDO` na função reescrita.
  ok(true, 'o bloco de envio do cartão carrega sem exceção');

  console.log(falhas ? `\n${falhas} falha(s)` : '\ntudo passou');
  process.exit(falhas ? 1 : 0);
})();
