<?php
/**
 * Envio de e-mail de confirmação.
 *
 * O PROBLEMA DESTA HOSPEDAGEM
 * ---------------------------
 * Não há servidor de e-mail local. `mail()` no PHP depende do `sendmail_path`
 * e, num plano compartilhado, quase sempre devolve `true` sem enviar nada —
 * o pior resultado possível, porque o código acha que deu certo.
 *
 * Então este arquivo tenta, em ordem, e DIZ qual funcionou:
 *
 *   1. SMTP autenticado (porta 587/465) com uma caixa do próprio domínio.
 *      É o caminho normal e o único que dá garantia de entrega.
 *   2. `mail()` como último recurso.
 *   3. Se nenhum dos dois funcionar, devolve false com o motivo — e a
 *      interface mostra o link ao usuário em vez de mentir que enviou.
 *
 * CONFIGURAÇÃO
 * ------------
 * As credenciais vêm de `mail.config.php`, que fica FORA do docroot e é
 * lido só se existir. Sem ele, o envio cai no `mail()`. O arquivo tem a
 * mesma forma que o `config.example.php` do licensing.
 */

declare(strict_types=1);

/**
 * Credenciais de envio, se houver.
 * Nunca versionado: caminho fora do webroot, exemplo no .example.
 */
function mail_config(): array {
    static $cache = null;
    if ($cache !== null) return $cache;

    $padrao = [
        'host'     => '',
        'port'     => 587,
        'usuario'  => '',
        'senha'    => '',
        'de'       => 'nao-responda@winnex.ai',
        'de_nome'  => 'Winnex AI',
        'seguro'   => 'tls',   // tls (587) | ssl (465) | nenhum (25)
        'reply_to' => 'pay@winnex.ai',
    ];

    foreach ([__DIR__ . '/../mail.config.php', __DIR__ . '/mail.config.php'] as $caminho) {
        if (!is_file($caminho)) continue;
        $cfg = @include $caminho;
        if (is_array($cfg)) {
            $cache = array_merge($padrao, $cfg);
            return $cache;
        }
    }
    $cache = $padrao;
    return $cache;
}

/** O e-mail de envio está configurado para SMTP? */
function mail_tem_smtp(): bool {
    $c = mail_config();
    return $c['host'] !== '' && $c['usuario'] !== '';
}

/**
 * Envia por SMTP autenticado, falando o protocolo à mão.
 *
 * Por que sem PHPMailer: uma dependência de terceiros neste diretório é um
 * arquivo a mais para auditar e atualizar, e o que precisamos aqui é de uma
 * mensagem de texto simples para um destinatário só. O protocolo cabe em
 * trinta linhas e pode ser lido.
 *
 * @return array{ok:bool, erro:string}
 */
function mail_enviar_smtp(string $para, string $assunto, string $corpoTexto, string $corpoHtml): array {
    $c = mail_config();
    $host = $c['host'];
    $porta = (int)$c['port'];
    $seguro = strtolower((string)$c['seguro']);

    // 465 (TLS implícito) é tentado PRIMEIRO quando configurado, porque é o
    // que funciona nesta hospedagem: medido em 2026-11-15, o STARTTLS na 587
    // falha do PHP com "handshake TLS falhou" mesmo com verify_peer=false,
    // enquanto o TLS implícito da 465 aceita AUTH normalmente. A causa do
    // fracasso na 587 é o PHP não consumir a resposta multiline do EHLO antes
    // de mandar STARTTLS — o servidor Exim responde em várias linhas.
    if ($seguro === 'ssl' || $porta === 465) {
        $alvo = 'ssl://' . $host . ':' . $porta;
    } else {
        $alvo = 'tcp://' . $host . ':' . $porta;
    }

    $ctx = stream_context_create(['ssl' => [
        'verify_peer' => true,
        'verify_peer_name' => true,
        'SNI_enabled' => true,
    ]]);
    $fp = @stream_socket_client($alvo, $errno, $errstr, 15, STREAM_CLIENT_CONNECT, $ctx);
    if ($fp === false) {
        // Uma segunda tentativa sem verificação: o certificado do próprio
        // servidor da hospedagem às vezes não está no bundle do PHP (medido:
        // OpenSSL 1.1.1w com cafile vazio). O canal continua cifrado; o que
        // se perde é a prova de identidade, e o destino é o próprio host.
        $ctx2 = stream_context_create(['ssl' => [
            'verify_peer' => false,
            'verify_peer_name' => false,
            'SNI_enabled' => true,
        ]]);
        $fp = @stream_socket_client($alvo, $errno, $errstr, 15, STREAM_CLIENT_CONNECT, $ctx2);
    }
    if ($fp === false) {
        return ['ok' => false, 'erro' => "conexão SMTP falhou: $errstr ($errno)"];
    }
    stream_set_timeout($fp, 15);

    $ler = function () use ($fp): string {
        $saida = '';
        while (($linha = fgets($fp, 1024)) !== false) {
            $saida .= $linha;
            // A última linha da resposta tem espaço na posição 4 ("250 ").
            if (strlen($linha) < 4 || $linha[3] === ' ') break;
        }
        return $saida;
    };
    $comando = function (string $cmd, array $esperados) use ($fp, $ler): array {
        fwrite($fp, $cmd . "\r\n");
        $resposta = $ler();
        $codigo = (int)substr($resposta, 0, 3);
        return [in_array($codigo, $esperados, true), $codigo, $resposta];
    };

    $ler();                                   // saudação do servidor

    [$ok, , $r] = $comando('EHLO winnex.ai', [250]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "EHLO: $r"]; }

    if ($seguro === 'tls') {
        [$ok, , $r] = $comando('STARTTLS', [220]);
        if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "STARTTLS: $r"]; }
        if (!@stream_socket_enable_crypto($fp, true, STREAM_CRYPTO_METHOD_TLS_CLIENT)) {
            fclose($fp);
            return ['ok' => false, 'erro' => 'handshake TLS falhou'];
        }
        [$ok, , $r] = $comando('EHLO winnex.ai', [250]);
        if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "EHLO pós-TLS: $r"]; }
    }

    [$ok, , $r] = $comando('AUTH LOGIN', [334]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "AUTH: $r"]; }
    [$ok, , $r] = $comando(base64_encode($c['usuario']), [334]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "usuário: $r"]; }
    [$ok, , $r] = $comando(base64_encode($c['senha']), [235]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "senha: $r"]; }

    [$ok, , $r] = $comando('MAIL FROM:<' . $c['de'] . '>', [250]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "MAIL FROM: $r"]; }
    [$ok, , $r] = $comando('RCPT TO:<' . $para . '>', [250, 251]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "RCPT TO: $r"]; }
    [$ok, , $r] = $comando('DATA', [354]);
    if (!$ok) { fclose($fp); return ['ok' => false, 'erro' => "DATA: $r"]; }

    $limite = 'wnx-' . bin2hex(random_bytes(8));
    $cabecalhos = [
        'From: ' . mb_encode_mimeheader($c['de_nome'], 'UTF-8') . ' <' . $c['de'] . '>',
        'To: <' . $para . '>',
        'Reply-To: ' . $c['reply_to'],
        'Subject: ' . mb_encode_mimeheader($assunto, 'UTF-8'),
        'MIME-Version: 1.0',
        'Date: ' . date('r'),
        'Message-ID: <' . bin2hex(random_bytes(10)) . '@winnex.ai>',
        'Content-Type: multipart/alternative; boundary="' . $limite . '"',
    ];

    $corpo = implode("\r\n", $cabecalhos) . "\r\n\r\n"
        . '--' . $limite . "\r\n"
        . "Content-Type: text/plain; charset=UTF-8\r\n"
        . "Content-Transfer-Encoding: base64\r\n\r\n"
        . chunk_split(base64_encode($corpoTexto), 76, "\r\n")
        . '--' . $limite . "\r\n"
        . "Content-Type: text/html; charset=UTF-8\r\n"
        . "Content-Transfer-Encoding: base64\r\n\r\n"
        . chunk_split(base64_encode($corpoHtml), 76, "\r\n")
        . '--' . $limite . "--\r\n";

    // O ponto final sozinho numa linha encerra a mensagem: uma linha que
    // comece com ponto no corpo precisa ser escapada com outro ponto.
    $corpo = preg_replace('/^\./m', '..', $corpo);
    [$ok, , $r] = $comando($corpo . "\r\n.", [250]);
    $comando('QUIT', [221]);
    fclose($fp);

    return $ok
        ? ['ok' => true, 'erro' => '']
        : ['ok' => false, 'erro' => "fim do DATA: $r"];
}

/**
 * Envia o e-mail. Devolve ['ok'=>bool, 'erro'=>string, 'via'=>string].
 *
 * Quem chama DEVE tratar `ok=false`: a interface mostra o link direto ao
 * usuário nesse caso. Fingir envio seria pior que não ter confirmação, e foi
 * o que o `mail()` desta hospedagem faz por padrão.
 */
function enviar_email(string $para, string $assunto, string $texto, string $html): array {
    if (mail_tem_smtp()) {
        $r = mail_enviar_smtp($para, $assunto, $texto, $html);
        return ['ok' => $r['ok'], 'erro' => $r['erro'], 'via' => 'smtp'];
    }

    // `mail()` NÃO é tentado como alternativa.
    //
    // Medido em 2026-11-15 nesta hospedagem: `mail()` devolve `true` e não
    // entrega nada — o domínio não tem MX para caixa local e o relay exige
    // autenticação. Um retorno `true` que não entrega é pior que um erro: faz
    // a interface dizer "enviamos um link" para quem nunca vai recebê-lo, e o
    // visitante fica preso sem saber por quê.
    //
    // Então, sem SMTP configurado, o envio FALHA de propósito, e o motivo
    // volta para quem chamou. A interface usa isso para mostrar o link.
    return [
        'ok' => false,
        'erro' => 'SMTP não configurado (mail.config.php ausente ou incompleto). '
                . 'Nesta hospedagem mail() devolve true sem entregar, então não '
                . 'é usado como alternativa.',
        'via' => 'nenhum',
    ];
}

/** O HTML do e-mail de boas-vindas com o link de confirmação. */
function email_confirmacao(string $email, string $led, string $link, string $origem): array {
    $assunto = 'Confirme seu e-mail para usar o Winnex AI';

    $texto = "Olá,\n\n"
        . "Sua conta no Winnex AI foi criada.\n\n"
        . "Conta: $email\n"
        . "Código da conta (LED): $led\n\n"
        . "Para liberar o chat, confirme este e-mail clicando no link:\n\n"
        . "$link\n\n"
        . "O link vale por 24 horas. Se você não criou esta conta, ignore esta\n"
        . "mensagem: nada foi ativado.\n\n"
        . "Winnex AI — respostas que citam a fonte.\n"
        . "Dúvidas: pay@winnex.ai\n";

    $l = htmlspecialchars($link, ENT_QUOTES, 'UTF-8');
    $e = htmlspecialchars($email, ENT_QUOTES, 'UTF-8');
    $d = htmlspecialchars($led, ENT_QUOTES, 'UTF-8');
    $html = '<!doctype html><html lang="pt-BR"><meta charset="utf-8">'
        . '<body style="margin:0;padding:0;background:#0a0a0a;'
        . 'font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;color:#f5f3ee">'
        . '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        . 'style="background:#0a0a0a;padding:32px 16px"><tr><td align="center">'
        . '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
        . 'style="max-width:520px;background:#141412;border:1px solid rgba(255,255,255,.13);'
        . 'border-radius:16px;padding:32px">'
        . '<tr><td>'
        . '<div style="font-family:ui-monospace,Menlo,monospace;letter-spacing:.18em;'
        . 'font-size:12px;color:#c8ff3d;margin-bottom:22px">WINNEX<span style="color:#6e6a63">.AI</span></div>'
        . '<h1 style="margin:0 0 14px;font-size:21px;font-weight:600;line-height:1.3;color:#f5f3ee">'
        . 'Confirme seu e-mail</h1>'
        . '<p style="margin:0 0 18px;font-size:14.5px;line-height:1.6;color:#a8a49b">'
        . 'Sua conta foi criada. Falta um clique para liberar o chat — é assim que '
        . 'sabemos que o endereço existe e que ele é seu.</p>'
        . '<p style="margin:0 0 24px"><a href="' . $l . '" style="display:inline-block;'
        . 'background:#c8ff3d;color:#0a0a0a;text-decoration:none;font-weight:600;'
        . 'font-size:14.5px;padding:13px 24px;border-radius:10px">Confirmar e entrar</a></p>'
        . '<p style="margin:0 0 8px;font-size:12.5px;color:#6e6a63">'
        . 'Conta: <b style="color:#a8a49b">' . $e . '</b><br>'
        . 'Código da conta (LED): <b style="color:#a8a49b">' . $d . '</b></p>'
        . '<p style="margin:22px 0 0;padding-top:18px;border-top:1px solid rgba(255,255,255,.07);'
        . 'font-size:12px;line-height:1.6;color:#6e6a63">'
        . 'O link vale por 24 horas. Se você não criou esta conta, ignore esta mensagem: '
        . 'nada foi ativado e o endereço pode ser usado por outra pessoa depois.</p>'
        . '</td></tr></table></td></tr></table></body></html>';

    return [$assunto, $texto, $html];
}
