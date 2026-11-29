<?php
/**
 * Winnex AI — API pública.
 *
 * DOIS CAMINHOS ATÉ O MOTOR, E A RAZÃO DE HAVER DOIS
 * --------------------------------------------------
 * O motor winnex-code roda numa máquina que não é alcançável de fora: as
 * portas 80/443/8443 do IP público estão fechadas.
 *
 * ATUALIZAÇÃO 2026-11-15 — existe caminho direto agora, e é o melhor:
 * o gateway local é publicado em `https://174.138.179.218/` pelo nginx do VPS,
 * sobre WireGuard (10.100.0.1:8084). Não há mais serviço de terceiros: o
 * Tailscale foi removido. Quem quiser o caminho direto preenche
 * `WINNEX_TUNNEL` abaixo com essa URL e `WINNEX_GATEWAY_TOKEN` com o token do
 * gateway — e então este arquivo deixa de depender da ponte por FTPS.
 *
 * O caminho por FTPS continua existindo e é o que está em uso hoje porque não
 * depende de nenhuma porta de entrada: esta máquina é quem disca.
 *
 * Nota histórica: a hospedagem não entra em tailnet (medido 2026-11-15:
 * `<ip-wireguard>:8084` responde "Connection refused"), por isso o caminho
 * direto tem de ser por URL pública — e por isso o VPS faz o proxy.
 *
 * Então este arquivo tem dois caminhos, e prefere o melhor que funciona:
 *
 *   1. TÚNEL (preferido). POST direto ao gateway pelo WireGuard, streaming.
 *      Ativo assim que a URL for preenchida (hoje: o VPS por WireGuard): basta
 *      apontar WINNEX_TUNNEL para https://174.138.179.218/ask_sync, e o nginx
 *      do VPS precisa rotear /ask_sync (hoje ele só roteia /health e /v1/).
 *      Um `HEAD /health` decide, com resultado memorizado por 60 s — para não
 *      pagar uma tentativa de conexão em cada pergunta.
 *
 *   2. PONTE POR ARQUIVO (o que funciona hoje). A pergunta é gravada em
 *      data/pedidos.jsonl, um daemon na máquina do motor busca por FTPS,
 *      roda o motor e devolve a resposta em data/respostas/<id>.json. A
 *      página faz polling do id.
 *
 * O caminho 2 não é um remendo descartável: é o que garante que a demo
 * funcione sem depender de uma permissão de console. Quando o Funnel for
 * habilitado, o caminho 1 assume sozinho e a página continua igual — o
 * protocolo é o mesmo (POST devolve id; GET devolve a resposta).
 *
 * LIMITES
 * -------
 * Endereço público sem validação enche o disco de um plano compartilhado e a
 * conta do provedor de IA. Pergunta até 800 caracteres, histórico até 6
 * turnos truncados, 300 pedidos por dia, IDs de 24 hex que nunca vêm do
 * cliente para virar caminho de arquivo.
 */

declare(strict_types=1);

header('Content-Type: application/json; charset=utf-8');
header('X-Content-Type-Options: nosniff');
header('Cache-Control: no-store');

// CORS — sem isto a página NÃO funciona, e o erro não aparece no PHP.
//
// O chatbot está em demo.winnex.ai e a API em api.winnex.ai: origens
// diferentes. O navegador manda um OPTIONS antes do POST e, se a resposta não
// trouxer Access-Control-Allow-Origin, bloqueia a requisição sem enviá-la.
// Medido em 2026-11-15: o OPTIONS devolvia 405 e a página mostrava só
// "HTTP 405", sem nada errado no servidor.
//
// Lista explícita em vez de "*" porque o endpoint gasta modelo de verdade.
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
    // Authorization está aqui porque o token de sessão viaja nesse header.
    // Sem ele, o preflight do navegador barra a chamada e o PHP nem roda —
    // a página mostra "HTTP 403" sem servidor nenhum errado.
    header('Access-Control-Allow-Headers: Content-Type, Authorization');
    header('Access-Control-Max-Age: 86400');
}

const BASE = __DIR__;
const PEDIDOS = BASE . '/data/pedidos.jsonl';
const RESPOSTAS = BASE . '/data/respostas';
const MAX_PERGUNTA = 800;
const MAX_TURNOS_HISTORICO = 6;
const MAX_RESPOSTA_HISTORICO = 1500;
const TETO_DIA = 300;
const MAX_CORPO = 65536;

// Retenção. Uma resposta guarda a pergunta de um visitante; guardar para
// sempre é um passivo que ninguém pediu. 24 horas bastam: a página desiste
// em 3 minutos, e ninguém volta a um link de resposta no dia seguinte.
const RETENCAO_S = 86400;
const LIMPEZA_A_CADA = 20;   // a cada N pedidos, não em todo pedido

const CONTAS = BASE . '/data/contas.jsonl';
const SESSOES = BASE . '/data/sessoes.jsonl';
const VALIDADE_TOKEN_S = 30 * 86400;

/**
 * Exige sessão válida. Devolve o e-mail da conta ou encerra com 401.
 *
 * POR QUE O TOKEN É CONFERIDO AQUI E NÃO EM demo.winnex.ai
 * --------------------------------------------------------
 * Porque é aqui que o modelo é pago. Um limite no chatbot seria contornável
 * com um `curl` na API. O chatbot guarda o token e o envia; quem decide se
 * ele vale é este arquivo.
 */
function conta_autenticada(): string {
    $cabecalho = $_SERVER['HTTP_AUTHORIZATION'] ?? '';
    if ($cabecalho === '' && function_exists('getallheaders')) {
        foreach (getallheaders() as $nome => $valor) {
            if (strcasecmp($nome, 'Authorization') === 0) { $cabecalho = $valor; break; }
        }
    }
    if (stripos($cabecalho, 'bearer ') !== 0) {
        erro(401, 'Entre para usar a demo. Crie uma conta em poucos segundos.');
    }
    $token = trim(substr($cabecalho, 7));
    if (strlen($token) < 32) erro(401, 'Sessão inválida.');

    $alvo = hash('sha256', $token);
    $agora = time();
    $sessoes = [];
    $fh = is_file(SESSOES) ? fopen(SESSOES, 'rb') : false;
    if ($fh === false) erro(401, 'Sessão inválida.');
    while (($linha = fgets($fh)) !== false) {
        $s = json_decode(trim($linha), true);
        if (!is_array($s)) continue;
        $sessoes[] = $s;
        if (!hash_equals((string)($s['token'] ?? ''), $alvo)) continue;
        fclose($fh);
        if ($agora - (int)($s['ts'] ?? 0) > VALIDADE_TOKEN_S) {
            erro(401, 'Sua sessão expirou. Entre de novo.');
        }
        $email = (string)$s['email'];

        // Confirmar o e-mail é requisito para gastar modelo. A confirmação
        // existe para provar que o endereço é de quem se cadastrou — e uma
        // conta não confirmada é uma conta anônima com um e-mail inventado.
        // A checagem fica AQUI, e não na interface: é o mesmo motivo pelo
        // qual a sessão é verificada aqui.
        if (!conta_confirmada($email)) {
            erro(403, 'Confirme seu e-mail para usar o chat. '
                    . 'Enviamos um link para ' . $email . '.');
        }
        return $email;
    }
    fclose($fh);
    erro(401, 'Sessão inválida.');
}

/** A conta confirmou o e-mail? Conta sem a chave é anterior à confirmação. */
function conta_confirmada(string $email): bool {
    $caminho = BASE . '/data/contas.jsonl';
    if (!is_file($caminho)) return false;
    $fh = fopen($caminho, 'rb');
    if ($fh === false) return false;
    while (($linha = fgets($fh)) !== false) {
        $c = json_decode(trim($linha), true);
        if (!is_array($c) || ($c['email'] ?? '') !== $email) continue;
        fclose($fh);
        return ($c['confirmado'] ?? true) !== false;
    }
    fclose($fh);
    return false;
}

/** Quantos pedidos esta conta fez hoje. A cota é por conta, não só por IP. */
function pedidos_da_conta_hoje(string $email): int {
    if (!is_file(PEDIDOS)) return 0;
    $hoje = gmdate('Y-m-d');
    $total = 0;
    $fh = fopen(PEDIDOS, 'rb');
    if ($fh === false) return 0;
    while (($linha = fgets($fh)) !== false) {
        if (strpos($linha, '"dia":"' . $hoje . '"') === false) continue;
        $r = json_decode(trim($linha), true);
        if (is_array($r) && ($r['conta'] ?? '') === $email) $total++;
    }
    fclose($fh);
    return $total;
}

// ---------------------------------------------------------------------------
// CAMINHO DIRETO — o gateway publicado pelo nginx do VPS sobre WireGuard
// ---------------------------------------------------------------------------
// Este é o caminho PRINCIPAL desde 2026-11-15. O gateway serve o motor
// winnex-code; o nginx do VPS expõe /ask_sync em HTTPS e faz proxy pelo túnel
// até 10.100.0.1:8084. Não há serviço de terceiros no caminho.
//
// A ponte por FTPS (data/pedidos.jsonl + daemon) continua existindo como
// reserva, mas deixou de ser o caminho normal — ela depende de um serviço FTP
// que já caiu uma vez (medido: porta 21 em timeout em 2026-11-15 19:53).
const WINNEX_TUNNEL = 'https://174.138.179.218';
// Token do gateway (diferente do token de sessão do visitante). Lido de um
// arquivo 0600 fora do docroot: o valor nunca entra neste arquivo, que é
// versionado, nem no repositório do site.
//   ~/.config/winnex-demo/gateway-token   (modo 0600)
// No servidor, o arquivo fica em /ask-gateway-token.php (negado pelo
// .htaccess via FilesMatch "^_"), enviado por FTP junto com este.
const WINNEX_GATEWAY_TOKEN_FILE = '/ask-gateway-token.php';
const TUNNEL_TIMEOUT_S = 5;      // decidir se o gateway responde
const TUNNEL_RESPOSTA_S = 120;   // uma pergunta pode ler o corpus

/** Lê o token do gateway do arquivo protegido. Nunca do código. */
function gateway_token(): string {
    static $token = null;
    if ($token !== null) return $token;
    $token = '';
    $candidatos = [
        __DIR__ . '/../_gateway-token.php',   // local / deploy
        __DIR__ . '/_gateway-token.php',
    ];
    foreach ($candidatos as $arquivo) {
        if (!is_file($arquivo) || !is_readable($arquivo)) continue;
        $bruto = (string)@file_get_contents($arquivo);
        // Aceita "TOKEN" puro ou uma constante PHP definida no arquivo.
        if (preg_match("/define\\(\\s*'WINNEX_GATEWAY_TOKEN'\\s*,\\s*'([^']+)'/", $bruto, $m)) {
            $token = $m[1];
        } else {
            $token = trim($bruto);
        }
        if ($token !== '') break;
    }
    return $token;
}

function erro(int $codigo, string $mensagem): never {
    http_response_code($codigo);
    echo json_encode(['ok' => false, 'erro' => $mensagem], JSON_UNESCAPED_UNICODE);
    exit;
}

/** Nada de IP em claro no disco. */
function ip(): string {
    $xff = $_SERVER['HTTP_X_FORWARDED_FOR'] ?? '';
    $ip = $xff !== '' ? explode(',', $xff)[0] : ($_SERVER['REMOTE_ADDR'] ?? '');
    return substr(hash('sha256', trim($ip) . date('Y-m-d')), 0, 16);
}

/** Conta pedidos de hoje lendo o JSONL em fluxo (não carrega o arquivo todo). */
function pedidos_hoje(): int {
    if (!is_file(PEDIDOS)) return 0;
    $hoje = gmdate('Y-m-d');
    $total = 0;
    $fh = fopen(PEDIDOS, 'rb');
    if ($fh === false) return 0;
    while (($linha = fgets($fh)) !== false) {
        if (strpos($linha, '"dia":"' . $hoje . '"') !== false) $total++;
    }
    fclose($fh);
    return $total;
}

/**
 * Apaga respostas antigas e compacta o JSONL de pedidos.
 *
 * Roda a cada LIMPEZA_A_CADA pedidos, não em todos: varrer o diretório a cada
 * pergunta custaria mais que o problema que resolve. O JSONL é reescrito com
 * as linhas de hoje — um arquivo que cresce para sempre é o mesmo passivo em
 * outro formato.
 */
function limpar_antigos(): void {
    $limite = time() - RETENCAO_S;

    if (is_dir(RESPOSTAS)) {
        foreach ((array)@scandir(RESPOSTAS) as $nome) {
            if (!is_string($nome) || !str_ends_with($nome, '.json')) continue;
            $caminho = RESPOSTAS . '/' . $nome;
            $quando = @filemtime($caminho);
            if ($quando !== false && $quando < $limite) @unlink($caminho);
        }
    }

    if (!is_file(PEDIDOS)) return;
    $hoje = gmdate('Y-m-d');
    $linhas = [];
    $fh = fopen(PEDIDOS, 'rb');
    if ($fh === false) return;
    while (($linha = fgets($fh)) !== false) {
        if (strpos($linha, '"dia":"' . $hoje . '"') !== false) $linhas[] = $linha;
    }
    fclose($fh);
    // Escreve em temporário e renomeia: um STOR parcial deixaria o arquivo
    // truncado, e os pedidos do dia se perderiam no meio da escrita.
    $tmp = PEDIDOS . '.tmp';
    if (@file_put_contents($tmp, implode('', $linhas), LOCK_EX) !== false) {
        @rename($tmp, PEDIDOS);
    }
}

/**
 * O gateway responde? Memorizado por 60 s num arquivo, porque o teste custa
 * uma conexão de rede e o resultado muda raramente.
 *
 * Antes isto testava a existência do Funnel. Agora testa o gateway publicado
 * pelo nginx do VPS — e o teste é o mesmo `/health`, que informa qual motor
 * está servindo e se o binário existe no disco.
 */
function tunel_disponivel(): bool {
    if (WINNEX_TUNNEL === '' || gateway_token() === '') return false;

    $marca = BASE . '/data/.tunel_ok';
    if (is_file($marca) && (time() - filemtime($marca)) < 60) return true;

    $ctx = stream_context_create([
        'http' => [
            'method' => 'GET',
            'timeout' => TUNNEL_TIMEOUT_S,
            'ignore_errors' => true,
        ],
        // O certificado do VPS é autoassinado enquanto não houver nome com
        // Let's Encrypt; o tráfego é cifrado pelo WireGuard + TLS mesmo assim.
        // ATENÇÃO: 'ssl' é opção de wrapper, IRMÃ de 'http' — aninhada dentro
        // de 'http' ela é ignorada em silêncio e a verificação volta a falhar.
        'ssl' => ['verify_peer' => false, 'verify_peer_name' => false],
    ]);
    $corpo = @file_get_contents(WINNEX_TUNNEL . '/health', false, $ctx);
    if ($corpo === false) return false;

    @file_put_contents($marca, (string)time());
    return true;
}

/** POST ao motor pelo gateway. Devolve o JSON decodificado, ou null. */
function chamar_tunel(string $pergunta, array $historico): ?array {
    // O gateway exige o token dele, que é diferente do token de sessão do
    // usuário: um autentica o visitante, o outro autentica a API perante o
    // motor. Fica em arquivo separado porque os dois vazem por caminhos
    // diferentes — se o token do gateway fosse o do usuário, qualquer conta
    // da demo poderia chamar o motor direto.
    $token = gateway_token();
    if ($token === '') return null;

    $cabecalhos = "Content-Type: application/json\r\n"
                . "Authorization: Bearer " . $token . "\r\n";
    $ctx = stream_context_create([
        'http' => [
            'method' => 'POST',
            'timeout' => TUNNEL_RESPOSTA_S,
            'ignore_errors' => true,
            'header' => $cabecalhos,
            'content' => json_encode(
                ['q' => $pergunta, 'history' => $historico],
                JSON_UNESCAPED_UNICODE
            ),
        ],
        'ssl' => ['verify_peer' => false, 'verify_peer_name' => false],
    ]);
    $corpo = @file_get_contents(WINNEX_TUNNEL . '/ask_sync', false, $ctx);
    if ($corpo === false) return null;
    $dados = json_decode($corpo, true);
    return is_array($dados) ? $dados : null;
}

$metodo = $_SERVER['REQUEST_METHOD'] ?? 'GET';

// O preflight é um OPTIONS sem corpo: pergunta se pode pedir, não pede dado.
// Responder 405 aqui faz o navegador desistir do POST que viria depois.
if ($metodo === 'OPTIONS') {
    http_response_code(204);
    exit;
}

// ---------------------------------------------------------------------------
// GET: buscar a resposta de um pedido (só no caminho de ponte por arquivo)
// ---------------------------------------------------------------------------
if ($metodo === 'GET') {
    // A resposta contém a conversa de quem perguntou: exige a mesma sessão que
    // criou o pedido. Sem isto, o id (que está na URL) bastaria para ler a
    // pergunta de outra pessoa.
    $conta = conta_autenticada();

    $id = $_GET['id'] ?? '';
    // O ID vem do cliente e vira caminho de arquivo: se não for exatamente
    // 24 hex, não é um ID nosso e não vira caminho. Sem esta checagem,
    // "../../config" seria lido como resposta.
    if (!is_string($id) || !preg_match('/^[a-f0-9]{24}$/', $id)) {
        erro(400, 'id inválido');
    }
    $arquivo = RESPOSTAS . '/' . $id . '.json';
    if (!is_file($arquivo)) {
        echo json_encode(['ok' => true, 'estado' => 'processando']);
        exit;
    }
    $bruto = file_get_contents($arquivo);
    if ($bruto === false) erro(500, 'falha ao ler a resposta');
    $dados = json_decode($bruto, true);
    if (!is_array($dados)) erro(500, 'resposta ilegível');
    // O dono do pedido é quem pode ler. A comparação é do e-mail da sessão
    // com o e-mail gravado junto do pedido — nunca do id sozinho.
    if (($dados['conta'] ?? null) !== $conta) {
        erro(403, 'Este pedido não é desta conta.');
    }
    $dados['ok'] = true;
    $dados['estado'] = 'pronto';
    echo json_encode($dados, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

// ---------------------------------------------------------------------------
// POST: a pergunta
// ---------------------------------------------------------------------------
if ($metodo !== 'POST') {
    header('Allow: GET, POST, OPTIONS');
    erro(405, 'método não permitido');
}

$bruto = file_get_contents('php://input', false, null, 0, MAX_CORPO);
if ($bruto === false || $bruto === '') erro(400, 'corpo ausente');

$dados = json_decode($bruto, true);
if (!is_array($dados)) erro(400, 'JSON inválido');

$pergunta = trim((string)($dados['q'] ?? ''));
if ($pergunta === '') erro(400, 'pergunta vazia');
if (mb_strlen($pergunta) > MAX_PERGUNTA) {
    erro(400, 'pergunta muito longa (máximo ' . MAX_PERGUNTA . ' caracteres)');
}

// A sessão vem depois da validação de forma: uma pergunta malformada é 400
// para todo mundo, e não vale gastar uma leitura de sessão para descobrir.
$conta = conta_autenticada();

// Histórico: vem do navegador, então é dado não confiável. Só o formato
// esperado passa, e cada resposta é truncada aqui — nunca no daemon, que não
// deve confiar no que lê do disco.
$historico = [];
if (isset($dados['history']) && is_array($dados['history'])) {
    foreach ($dados['history'] as $turno) {
        if (!is_array($turno)) continue;
        $q = trim((string)($turno['q'] ?? ''));
        $a = trim((string)($turno['a'] ?? ''));
        // Uma pergunta sem resposta ainda é contexto: o visitante pode ter
        // perguntado algo que falhou e reformulado. Descartar o turno inteiro
        // porque `a` está vazio fazia a conversa perder o fio — foi o que
        // aconteceu em 2026-11-15, quando o turno 2 respondeu "preciso saber
        // de qual lista você fala" sobre uma lista que o turno 1 havia dado.
        if ($q === '') continue;
        $historico[] = [
            'q' => mb_substr($q, 0, MAX_PERGUNTA),
            'a' => mb_substr($a, 0, MAX_RESPOSTA_HISTORICO),
        ];
    }
    $historico = array_slice($historico, -MAX_TURNOS_HISTORICO);
}

if (pedidos_hoje() >= TETO_DIA) {
    erro(429, 'A demo pública atingiu o limite de perguntas de hoje. '
            . 'Escreva para pay@winnex.ai e falamos sobre uma instalação sua.');
}

// Cota por conta, além da global. A global protege a fatura; a por conta
// impede que uma conta criada em 10 segundos consuma o dia inteiro de todos.
const TETO_CONTA_DIA = 40;
if (pedidos_da_conta_hoje($conta) >= TETO_CONTA_DIA) {
    erro(429, 'Você chegou ao limite de ' . TETO_CONTA_DIA . ' perguntas por dia. '
            . 'Escreva para pay@winnex.ai para falar de uma instalação sua.');
}

// --- caminho 1: o túnel, quando ele responde -------------------------------
if (tunel_disponivel()) {
    $resposta = chamar_tunel($pergunta, $historico);
    if ($resposta !== null && isset($resposta['texto'])) {
        $resposta['ok'] = true;
        $resposta['estado'] = 'pronto';
        $resposta['via'] = 'tunel';
        echo json_encode($resposta, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
        exit;
    }
    // Cai para a ponte: um túnel que aceita /health e falha no /ask é pior
    // que um túnel ausente, e o visitante não tem como saber a diferença.
}
// --- caminho 2: a ponte por arquivo ----------------------------------------
if (!is_dir(BASE . '/data')) @mkdir(BASE . '/data', 0750, true);
if (!is_dir(RESPOSTAS)) @mkdir(RESPOSTAS, 0750, true);

$id = bin2hex(random_bytes(12));   // 24 hex
$registro = [
    'id'        => $id,
    'q'         => $pergunta,
    'historico' => $historico,
    'ts'        => time(),
    'dia'       => gmdate('Y-m-d'),
    'ip'        => ip(),
    'conta'     => $conta,
];

$fh = fopen(PEDIDOS, 'ab');
if ($fh === false) erro(503, 'não foi possível registrar o pedido agora');
if (flock($fh, LOCK_EX)) {
    fwrite($fh, json_encode($registro, JSON_UNESCAPED_UNICODE) . "\n");
    fflush($fh);
    flock($fh, LOCK_UN);
}
fclose($fh);

// Limpeza oportunista: a cada N pedidos, varre o que passou da retenção.
if (random_int(1, LIMPEZA_A_CADA) === 1) {
    @limpar_antigos();
}

echo json_encode(['ok' => true, 'id' => $id, 'estado' => 'na_fila', 'via' => 'fila']);
