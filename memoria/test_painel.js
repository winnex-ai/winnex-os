// Verifica o painel de memória do admin sem navegador: DOM + handlers.
const fs = require('fs');
const html = fs.readFileSync(process.argv[2] || '/tmp/demo.html', 'utf8');

let falhas = 0;
function ok(cond, o_que) {
  if (cond) console.log('  ok    ' + o_que);
  else { console.log('  FAIL  ' + o_que); falhas++; }
}

// 1. O bloco existe e está escondido por padrão
// O BLOCO NÃO LEVA MAIS A CLASSE `admin`: a visibilidade passou a ser
// decidida pela RESPOSTA da rota (404 para não-admin) e não pelo papel que o
// JS acha que tem. Ele continua nascendo `hidden` — quem revela é
// `atualizarMemoria`, e só quando a rota responde.
ok(/<div class='memadmin acordeao' hidden data-painel='memadmin'>/.test(html),
   'o bloco começa escondido (hidden)');
ok(/var ehAdmin/.test(html) === false,
   'e não depende mais do papel lido no JS');
ok(/data-alvo='memadmin'/.test(html), 'o botão do acordeão aponta para memadmin');
ok(/class='memadmin-soltar'/.test(html), 'a zona de arrastar-e-soltar existe');
ok(/name='arquivos'/.test(html), 'a zona leva o <input type=file>');
ok(/class='grupo'/.test(html) && /class='para'/.test(html),
   'os campos de grupo e e-mails existem');
ok(/memadmin-do-gestor/.test(html), 'há lugar para o arquivo vindo do gestor');
ok(/list='memadmin-grupos'/.test(html), 'o grupo é um campo com sugestões, não texto livre');
ok(/memadmin-trilho/.test(html) && /memadmin-legenda/.test(html) && /memadmin-lista/.test(html),
   'a barra, a legenda e a lista existem');
ok(/memadmin-aviso/.test(html), 'o lugar do aviso existe');

// 2. O JS
ok(/async function atualizarMemoria\(grupo\)/.test(html), 'atualizarMemoria existe');
ok(/window\.WNNEX_ATUALIZAR_MEMORIA = atualizarMemoria/.test(html),
   'está exposta em window (para o carregarIdentidade)');
ok(/if \(window\.WNNEX_PAPEL !== "admin"\) \{ bloco\.hidden = true; return; \}/.test(html),
   'esconde para não-admin');
ok(/\/demo\/admin\/memoria\/upload/.test(html), 'o envio usa a rota de upload');
ok(/percentual === null \|\| p\.percentual === undefined/.test(html),
   'trata percentual nulo como "nenhum documento" e não como 0%');
ok(/className = "estado" \+ \(falhou \? " falhou"/.test(html),
   'marca o estado falhou para a cor de erro');
ok(/✗ falhou/.test(html) && /✓ vetorizado/.test(html),
   'o estado é dito em palavra, não em código');
ok(/setInterval\(/.test(html), 'acompanha o % depois do envio');
ok(/voltas >= 90/.test(html), 'e para de acompanhar (não gira para sempre)');

// 3. CSS
ok(/\.memadmin\{/.test(html), '.memadmin tem estilo próprio');
ok(/\.memadmin-trilho \.preench\{/.test(html), 'a barra tem a classe do preenchimento');
const sty = html.slice(html.lastIndexOf('<style', html.indexOf('.memadmin{')),
                      html.indexOf('</style>', html.indexOf('.memadmin{')));
ok(sty.includes('.memadmin'), 'o CSS está dentro de um bloco <style>');


// 4. A OPÇÃO MORA NO GESTOR DE ARQUIVOS (o explorador), não no painel da direita

const explorador = html.slice(html.indexOf("painel.id = \"explorador\""));
const trechoTopo = explorador.slice(0, explorador.indexOf("A TRILHA"));
ok(/class='memorizar'/.test(explorador), 'o botão de memória está no topo do gestor');
ok(/hidden/.test(trechoTopo.split("memorizar")[1] || ''), 'e nasce escondido');
ok(/mostrarGestorMemoria/.test(html), 'o papel decide se ele aparece');
ok(/WNNEX_MOSTRAR_GESTOR_MEMORIA/.test(html), 'a função está exposta ao carregarIdentidade');
ok(/memorizar-linha/.test(html), 'cada arquivo da árvore tem o seu ⇪');
ok(/abrirMemoriaDoArquivo/.test(html), 'o diálogo de grupo/e-mails existe');
ok(/\/demo\/admin\/memoria\/do-arquivo/.test(html),
   'o envio usa a rota do arquivo do workspace (não re-envia os bytes)');
ok(/memorizar-dialogo/.test(html), 'o diálogo está no CSS do gestor');


// 5. AS ABAS — "documentos" abre primeiro, "enviar" a um clique
ok(/class='memadmin-abas' role='tablist'/.test(html), 'o cartão tem abas');
ok(/data-aba='docs' class='ativa'/.test(html), '"documentos" nasce ativa');
ok(/data-aba='enviar'/.test(html), 'e "enviar" é a outra');
ok(/data-painel-aba='enviar' hidden/.test(html), 'o painel de envio começa escondido');
ok(/data-painel-aba='docs'>/.test(html), 'o de documentos começa visível');
ok(/WNNEX_MEMORIA_TROCAR_ABA/.test(html), 'a troca de aba está exposta');
ok(/winnex_memoria_aba/.test(html), 'e a aba é lembrada por navegador');
ok(/WNNEX_MEMORIA_TROCAR_ABA\("enviar"\)/.test(html),
   'o arquivo vindo do gestor cai na aba de enviar');

console.log(falhas ? `\n${falhas} falha(s)` : '\ntudo presente');
process.exit(falhas ? 1 : 0);
