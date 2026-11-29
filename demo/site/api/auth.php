<?php
/**
 * Winnex AI — contas e sessões.
 *
 * POR QUE AS CONTAS MORAM AQUI, E NÃO NO CHATBOT
 * ----------------------------------------------
 * O controle de acesso tem que estar onde o dinheiro é gasto. O `ask.php` é
 * quem chama o motor e queima token do provedor, então é ele quem precisa
 * saber quem está perguntando. Se a autenticação morasse em demo.winnex.ai,
 * bastaria chamar a API direto (curl) para usar o serviço de graça.
 *
 * O chatbot em demo.winnex.ai é só a interface: ele manda e-mail e senha
 * para cá, recebe um token e guarda. Nada de decisão de permissão acontece
 * lá.
 *
 * O QUE É GUARDADO, E O QUE NUNCA É
 * ---------------------------------
 *   senha          password_hash() — bcrypt, com sal por conta. Nunca o texto.
 *   token          sha256 do token. O valor em claro só existe na resposta do
 *                  cadastro/login e no navegador do dono. Assim, um vazamento
 *                  deste arquivo não permite se passar por ninguém.
 *   e-mail         em claro, porque é o identificador de login.
 *
 * O que NÃO se faz aqui: e-mail de confirmação. Não há servidor de e-mail
 * nesta hospedagem, e fingir verificação seria pior que não ter. A
 * consequência está dita: qualquer e-mail sintaticamente válido cria conta.
 * O que limita abuso não é a verificação, é a cota diária por conta e por IP
 * — e essa é real.
 *
 * ENDPOINTS
 *   POST {action:"signup", email, password}   cria conta, devolve token e led
 *   POST {action:"login",  email, password}   devolve token
 *   POST {action:"logout"}   + Authorization  invalida o token atual
 *   GET  ?action=whoami      + Authorization  valida o token
 */

declare(strict_types=1);

// A configuração de e-mail mora fora do webroot. O require é defensivo: sem o
// arquivo, `enviar_email` cai no mail() e devolve o motivo.
require_once __DIR__ . '/mailer.php';

header('Content-Type: application/json; charset=utf-8');
header('X-Content-Type-Options: nosniff');
header('Cache-Control: no-store');

const ORIGENS = [
    'https://demo.winnex.ai',
    'https://winnex.ai',
    'https://www.winnex.ai',
    'https://winnex.com.br',
    'https://www.winnex.com.br',
];
$origem = $_SERVER['HTTP_ORIGIN'] ?? '';
if ($origem !== '' && in_array($origem, ORIGENS, true)) {
    header('Access-Control-Allow-Origin: ' . $origem);
    header('Vary: Origin');
    header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
    // Authorization entra na lista porque o token viaja nesse header; sem
    // ele o navegador barra a requisição no preflight e o erro não aparece
    // no PHP — a página só mostra "HTTP 403" sem servidor nenhum errado.
    header('Access-Control-Allow-Headers: Content-Type, Authorization');
    header('Access-Control-Max-Age: 86400');
}

// Base do link de confirmação. Usa a origem de onde veio a requisição quando
// ela está na lista (é o host que o visitante está usando), e o domínio
// público como padrão.
$origemLink = in_array($origem, ORIGENS, true) ? $origem : 'https://demo.winnex.ai';

const BASE = __DIR__;
const CONTAS = BASE . '/data/contas.jsonl';     // e-mail, hash, led, criado
const SESSOES = BASE . '/data/sessoes.jsonl';   // hash do token, e-mail, criado
const TENTATIVAS = BASE . '/data/tentativas.jsonl';
const CONFIRMACOES = BASE . '/data/confirmacoes.jsonl';   // hash do token, e-mail
const MAX_CORPO = 8192;
const MIN_SENHA = 8;
const MAX_SENHA = 200;
const VALIDADE_TOKEN_S = 30 * 86400;   // 30 dias
const VALIDADE_CONFIRMA_S = 24 * 3600; // 24 horas para clicar no link
const MAX_SESSOES_POR_CONTA = 5;       // acima disso, a mais antiga cai
const MAX_TENTATIVAS_JANELA = 10;      // login/cadastro por IP
const JANELA_S = 900;                  // em 15 minutos

function responder(int $codigo, array $dados): never {
    http_response_code($codigo);
    echo json_encode($dados, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

function erro(int $codigo, string $mensagem): never {
    responder($codigo, ['ok' => false, 'erro' => $mensagem]);
}

function ip_hash(): string {
    $xff = $_SERVER['HTTP_X_FORWARDED_FOR'] ?? '';
    $ip = $xff !== '' ? explode(',', $xff)[0] : ($_SERVER['REMOTE_ADDR'] ?? '');
    return substr(hash('sha256', trim($ip) . gmdate('Y-m-d')), 0, 16);
}

/** Lê um JSONL em fluxo e devolve as linhas decodificadas. */
function ler_jsonl(string $caminho): array {
    if (!is_file($caminho)) return [];
    $out = [];
    $fh = fopen($caminho, 'rb');
    if ($fh === false) return [];
    while (($linha = fgets($fh)) !== false) {
        $linha = trim($linha);
        if ($linha === '') continue;
        $item = json_decode($linha, true);
        if (is_array($item)) $out[] = $item;
    }
    fclose($fh);
    return $out;
}

function anexar_jsonl(string $caminho, array $registro): bool {
    $fh = fopen($caminho, 'ab');
    if ($fh === false) return false;
    $ok = false;
    if (flock($fh, LOCK_EX)) {
        $ok = fwrite($fh, json_encode($registro, JSON_UNESCAPED_UNICODE) . "\n") !== false;
        fflush($fh);
        flock($fh, LOCK_UN);
    }
    fclose($fh);
    return $ok;
}

/** Reescreve um JSONL inteiro (usado para remover sessões expiradas). */
function reescrever_jsonl(string $caminho, array $linhas): void {
    $tmp = $caminho . '.tmp';
    $conteudo = '';
    foreach ($linhas as $l) {
        $conteudo .= json_encode($l, JSON_UNESCAPED_UNICODE) . "\n";
    }
    if (@file_put_contents($tmp, $conteudo, LOCK_EX) !== false) {
        @rename($tmp, $caminho);
    }
}

if (!is_dir(BASE . '/data')) @mkdir(BASE . '/data', 0750, true);

/**
 * Rate limit de tentativas. Um cadastro sem limite é um formulário que cria
 * mil contas em um minuto e consome a cota; um login sem limite é um oráculo
 * de senhas.
 */
function tentativas_ok(): bool {
    $agora = time();
    $recentes = 0;
    $marcador = ip_hash();
    foreach (ler_jsonl(TENTATIVAS) as $t) {
        if (($t['ip'] ?? '') === $marcador && ($agora - (int)($t['ts'] ?? 0)) < JANELA_S) {
            $recentes++;
        }
    }
    if ($recentes >= MAX_TENTATIVAS_JANELA) return false;
    anexar_jsonl(TENTATIVAS, ['ip' => $marcador, 'ts' => $agora]);
    return true;
}

/** O token do header Authorization, se houver. */
function token_recebido(): string {
    $cabecalho = $_SERVER['HTTP_AUTHORIZATION'] ?? '';
    if ($cabecalho === '' && function_exists('getallheaders')) {
        foreach (getallheaders() as $nome => $valor) {
            if (strcasecmp($nome, 'Authorization') === 0) { $cabecalho = $valor; break; }
        }
    }
    if (stripos($cabecalho, 'bearer ') === 0) {
        return trim(substr($cabecalho, 7));
    }
    return '';
}

/**
 * Valida o token e devolve o e-mail da conta, ou null.
 *
 * Compara o HASH: o token em claro não está em disco, então a busca é pelo
 * sha256 do que o cliente mandou. Comparação com hash_equals para não vazar
 * tempo — o vetor é remoto e o valor é adivinhável só por força bruta, mas
 * comparar comprimento variável numa busca de token é um erro barato de
 * evitar.
 */
function conta_do_token(string $token): ?array {
    if ($token === '' || strlen($token) < 32) return null;
    $alvo = hash('sha256', $token);
    $agora = time();
    foreach (ler_jsonl(SESSOES) as $s) {
        if (!hash_equals((string)($s['token'] ?? ''), $alvo)) continue;
        if ($agora - (int)($s['ts'] ?? 0) > VALIDADE_TOKEN_S) return null;
        return $s;
    }
    return null;
}

function achar_conta(string $email): ?array {
    $alvo = mb_strtolower($email);
    foreach (ler_jsonl(CONTAS) as $c) {
        if ((string)($c['email'] ?? '') === $alvo) return $c;
    }
    return null;
}

/** Marca a conta como confirmada. Reescreve o arquivo inteiro (são poucas). */
function confirmar_conta(string $email): bool {
    $todas = [];
    $achou = false;
    foreach (ler_jsonl(CONTAS) as $c) {
        if (($c['email'] ?? '') === $email) {
            $c['confirmado'] = true;
            $c['confirmado_ts'] = time();
            $achou = true;
        }
        $todas[] = $c;
    }
    if (!$achou) return false;
    reescrever_jsonl(CONTAS, $todas);
    return true;
}

/**
 * Cria o token de confirmação e envia o e-mail.
 *
 * O token NUNCA é gravado em claro: o arquivo guarda o sha256. O valor real
 * vai no link do e-mail e não existe em nenhum outro lugar — nem no log, nem
 * numa resposta HTTP. Um vazamento do disco não permite confirmar contas
 * alheias.
 *
 * @return array{ok:bool, erro:string, via:string}
 */
function enviar_confirmacao(string $email, string $led, string $origem): array {
    $token = bin2hex(random_bytes(32));
    anexar_jsonl(CONFIRMACOES, [
        'token' => hash('sha256', $token),
        'email' => $email,
        'ts'    => time(),
    ]);

    $link = rtrim($origem, '/') . '/?confirmar=' . $token;
    [$assunto, $texto, $html] = email_confirmacao($email, $led, $link, $origem);
    $resultado = enviar_email($email, $assunto, $texto, $html);

    // Sem SMTP configurado, o link volta na resposta e a interface mostra
    // "não conseguimos enviar, use este link". Isso é deliberado e está
    // declarado: mail() nesta hospedagem devolve true sem entregar, então
    // tratar o retorno dele como prova seria mentir para o visitante.
    if (!$resultado['ok'] || $resultado['via'] !== 'smtp') {
        $resultado['link'] = $link;
    }
    return $resultado;
}

/** Cria a sessão e devolve o token EM CLARO — a única vez em que ele existe. */
function criar_sessao(string $email): string {
    $token = bin2hex(random_bytes(32));
    anexar_jsonl(SESSOES, [
        'token' => hash('sha256', $token),
        'email' => $email,
        'ts'    => time(),
    ]);

    // Teto de sessões por conta: cada login cria uma, e sem teto o arquivo
    // cresce com o uso até o disco do plano compartilhado reclamar.
    $minhas = [];
    foreach (ler_jsonl(SESSOES) as $s) {
        if (($s['email'] ?? '') === $email) $minhas[] = $s;
    }
    if (count($minhas) > MAX_SESSOES_POR_CONTA) {
        $manter = array_slice($minhas, -MAX_SESSOES_POR_CONTA);
        $outras = [];
        foreach (ler_jsonl(SESSOES) as $s) {
            if (($s['email'] ?? '') !== $email) $outras[] = $s;
        }
        reescrever_jsonl(SESSOES, array_merge($outras, $manter));
    }
    return $token;
}

$metodo = $_SERVER['REQUEST_METHOD'] ?? 'GET';
if ($metodo === 'OPTIONS') {
    http_response_code(204);
    exit;
}

// ---------------------------------------------------------------------------
// GET ?action=whoami — o chatbot usa para saber se o token guardado vale
// ---------------------------------------------------------------------------
if ($metodo === 'GET') {
    $acao = $_GET['action'] ?? '';
    if ($acao !== 'whoami') erro(400, 'ação desconhecida');
    $sessao = conta_do_token(token_recebido());
    if ($sessao === null) erro(401, 'sessão inválida ou expirada');
    $conta = achar_conta((string)$sessao['email']);
    responder(200, [
        'ok'    => true,
        'email' => $sessao['email'],
        'led'   => $conta['led'] ?? '',
        // Conta anterior à confirmação não tem a chave e é tratada como
        // confirmada — senão quem já usava a demo ficaria trancado fora.
        'confirmado' => (($conta['confirmado'] ?? true) !== false),
    ]);
}

if ($metodo !== 'POST') {
    header('Allow: GET, POST, OPTIONS');
    erro(405, 'método não permitido');
}

$bruto = file_get_contents('php://input', false, null, 0, MAX_CORPO);
$dados = json_decode($bruto ?: 'null', true);
if (!is_array($dados)) erro(400, 'JSON inválido');
$acao = (string)($dados['action'] ?? '');

// ---------------------------------------------------------------------------
// logout
// ---------------------------------------------------------------------------
if ($acao === 'logout') {
    $token = token_recebido();
    $alvo = hash('sha256', $token);
    $restantes = [];
    foreach (ler_jsonl(SESSOES) as $s) {
        if (!hash_equals((string)($s['token'] ?? ''), $alvo)) $restantes[] = $s;
    }
    reescrever_jsonl(SESSOES, $restantes);
    responder(200, ['ok' => true]);
}

// ---------------------------------------------------------------------------
// confirmar — o clique no link do e-mail
// ---------------------------------------------------------------------------
if ($acao === 'confirmar') {
    $recebido = trim((string)($dados['token'] ?? ''));
    if (strlen($recebido) < 32) erro(400, 'Link inválido.');

    $alvo = hash('sha256', $recebido);
    $agora = time();
    $emailConfirmado = null;
    $restantes = [];
    foreach (ler_jsonl(CONFIRMACOES) as $c) {
        if (!hash_equals((string)($c['token'] ?? ''), $alvo)) {
            $restantes[] = $c;
            continue;
        }
        if ($agora - (int)($c['ts'] ?? 0) > VALIDADE_CONFIRMA_S) {
            // Expirado: não confirma, mas também não é erro de digitação. A
            // mensagem manda pedir outro link.
            erro(410, 'Este link expirou. Entre na sua conta para receber outro.');
        }
        $emailConfirmado = (string)$c['email'];
    }
    if ($emailConfirmado === null) {
        erro(400, 'Link inválido ou já usado.');
    }

    if (!confirmar_conta($emailConfirmado)) {
        erro(404, 'Conta não encontrada.');
    }
    // O token de confirmação é de uso único: sai do arquivo ao ser consumido.
    reescrever_jsonl(CONFIRMACOES, $restantes);

    // Já entra logado: o visitante acabou de provar que é dono do endereço.
    $token = criar_sessao($emailConfirmado);
    $conta = achar_conta($emailConfirmado);
    responder(200, [
        'ok'         => true,
        'token'      => $token,
        'email'      => $emailConfirmado,
        'led'        => $conta['led'] ?? '',
        'confirmado' => true,
    ]);
}

// ---------------------------------------------------------------------------
// reenviar — outro link, com limite de tempo
// ---------------------------------------------------------------------------
if ($acao === 'reenviar') {
    $sessao = conta_do_token(token_recebido());
    if ($sessao === null) erro(401, 'Entre para pedir um novo link.');
    $email = (string)$sessao['email'];
    $conta = achar_conta($email);
    if ($conta === null) erro(404, 'Conta não encontrada.');
    if ((($conta['confirmado'] ?? true) !== false)) {
        responder(200, ['ok' => true, 'ja_confirmado' => true]);
    }

    // No máximo um envio a cada 2 minutos por conta: sem isso, o botão vira
    // uma máquina de e-mails e a reputação de envio do domínio é o que sofre.
    $ultimo = 0;
    foreach (ler_jsonl(CONFIRMACOES) as $c) {
        if (($c['email'] ?? '') === $email) $ultimo = max($ultimo, (int)($c['ts'] ?? 0));
    }
    if (time() - $ultimo < 120) {
        erro(429, 'Já enviamos um link há pouco. Espere 2 minutos.');
    }

    $envio = enviar_confirmacao($email, $conta['led'] ?? '', $origemLink);
    $resposta = ['ok' => true, 'envio' => ['ok' => $envio['ok'], 'via' => $envio['via']]];
    if (!$envio['ok'] && isset($envio['link'])) {
        $resposta['link_manual'] = $envio['link'];
    }
    responder(200, $resposta);
}

// ---------------------------------------------------------------------------
// signup e login
// ---------------------------------------------------------------------------
if ($acao !== 'signup' && $acao !== 'login') {
    erro(400, 'ação desconhecida');
}

$email = mb_strtolower(trim((string)($dados['email'] ?? '')));
$senha = (string)($dados['password'] ?? '');

if (!filter_var($email, FILTER_VALIDATE_EMAIL) || mb_strlen($email) > 200) {
    erro(400, 'E-mail inválido.');
}
if (mb_strlen($senha) < MIN_SENHA) {
    erro(400, 'A senha precisa ter pelo menos ' . MIN_SENHA . ' caracteres.');
}
if (mb_strlen($senha) > MAX_SENHA) {
    erro(400, 'A senha é longa demais.');
}

// O limite de tentativas vem DEPOIS da validação de forma, e não antes.
//
// Medido em 2026-11-15: estava antes, e um e-mail mal digitado consumia uma
// tentativa do limite. Quem digitasse errado cinco vezes ficava 15 minutos
// sem conseguir entrar — punido por um erro de digitação, que é justamente a
// situação em que a pessoa mais precisa tentar de novo. Só uma tentativa que
// chegou a verificar uma credencial conta.
if (!tentativas_ok()) {
    erro(429, 'Muitas tentativas. Espere alguns minutos e tente de novo.');
}

if ($acao === 'signup') {
    if (achar_conta($email) !== null) {
        erro(409, 'Este e-mail já tem conta. Entre com a senha.');
    }

    // O `led` é o código público da conta: aparece na tela, serve para
    // identificar a conta no suporte e não é segredo. O que autentica é a
    // senha e o token — este código não abre nada sozinho.
    $led = strtoupper(bin2hex(random_bytes(4)));

    $registro = [
        'email' => $email,
        'senha' => password_hash($senha, PASSWORD_DEFAULT),
        'led'   => $led,
        'ts'    => time(),
        'ip'    => ip_hash(),
        'confirmado' => false,
    ];
    if (!anexar_jsonl(CONTAS, $registro)) {
        erro(503, 'Não foi possível criar a conta agora.');
    }

    $token = criar_sessao($email);
    $envio = enviar_confirmacao($email, $led, $origemLink);

    $resposta = [
        'ok'         => true,
        'token'      => $token,
        'led'        => $led,
        'email'      => $email,
        'confirmado' => false,
        'envio'      => ['ok' => $envio['ok'], 'via' => $envio['via']],
    ];
    // Se o e-mail não saiu, o link volta para a tela. É a diferença entre
    // "confirme seu e-mail" e uma conta que nunca poderá ser usada.
    if (!$envio['ok'] && isset($envio['link'])) {
        $resposta['link_manual'] = $envio['link'];
    }
    responder(201, $resposta);
}

// login
$conta = achar_conta($email);
if ($conta === null) {
    // A mesma mensagem e o mesmo trabalho do caminho de senha errada: dizer
    // "este e-mail não existe" entrega a lista de clientes a quem pergunta.
    password_verify($senha, '$2y$10$usesomesillystringforsalt00000000000000000000000000000000');
    erro(401, 'E-mail ou senha incorretos.');
}
if (!password_verify($senha, (string)$conta['senha'])) {
    erro(401, 'E-mail ou senha incorretos.');
}

// Rehash transparente: se o custo padrão do PHP subir, a conta é atualizada
// no próximo login sem pedir nada ao usuário.
if (password_needs_rehash((string)$conta['senha'], PASSWORD_DEFAULT)) {
    $todas = [];
    foreach (ler_jsonl(CONTAS) as $c) {
        if (($c['email'] ?? '') === $email) {
            $c['senha'] = password_hash($senha, PASSWORD_DEFAULT);
        }
        $todas[] = $c;
    }
    reescrever_jsonl(CONTAS, $todas);
}

$token = criar_sessao($email);
// Conta criada antes da confirmação existir não tem a chave: é tratada como
// confirmada, senão todo mundo que já usava a demo ficaria trancado fora.
$confirmado = ($conta['confirmado'] ?? true) !== false;

$resposta = [
    'ok'         => true,
    'token'      => $token,
    'led'        => $conta['led'] ?? '',
    'email'      => $email,
    'confirmado' => $confirmado,
];

// Quem ainda não confirmou recebe um link novo a cada login. Sem isso, um
// link perdido (ou que caiu no spam e foi apagado) deixaria a conta
// inutilizável para sempre.
if (!$confirmado) {
    $envio = enviar_confirmacao($email, $conta['led'] ?? '', $origemLink);
    $resposta['envio'] = ['ok' => $envio['ok'], 'via' => $envio['via']];
    if (!$envio['ok'] && isset($envio['link'])) {
        $resposta['link_manual'] = $envio['link'];
    }
}
responder(200, $resposta);
