#!/bin/sh
# mkstick.sh — turn the built image into a bootable USB stick.
#
# WHY THIS RUNS ON THE HOST AND NOT IN A CONTAINER
# ------------------------------------------------
# Assembling a disk image needs loop devices and mount, which a container only
# has with --privileged. Building it inside one would mean the build itself
# needed the isolation it is meant to provide, which is the wrong shape.
#
# WHAT IT PRODUCES
# ----------------
#   winnex-stick.img   a disk image with two partitions:
#                        p1  FAT32/EFI, the bootloader
#                        p2  squashfs, the live root filesystem
#   and writes it to a device with `--device /dev/sdX`.
#
# WHAT IT DOES NOT DO
# -------------------
# It does not download a distro. The base is the boot files this machine already
# has (/boot/vmlinuz-* and /boot/initrd.img-*), which is deliberate: an image
# that fetches its own kernel at build time cannot be built offline, and the
# stick is for the case where the network is not a given.
#
# BSL 1.1 | pay@winnex.ai

set -eu

# A RAIZ DA ÁRVORE, para achar o motor e o modelo sem caminho absoluto.
# `core/boot/mkstick.sh` está a dois níveis de `core/` de `winnex-ai-os/`.
TREE="${TREE:-$(cd "$(dirname "$0")/../.." && pwd)}"

IMAGE="${IMAGE:-winnex-boot}"
OUT="${OUT:-out}"
SIZE_MB="${SIZE_MB:-4096}"
DEVICE=""

while [ $# -gt 0 ]; do
    case "$1" in
        --device) DEVICE="$2"; shift 2 ;;
        --size)   SIZE_MB="$2"; shift 2 ;;
        --out)    OUT="$2"; shift 2 ;;
        *) echo "usage: $0 [--device /dev/sdX] [--size MB] [--out dir]" >&2; exit 2 ;;
    esac
done

say() { printf '\033[1;36mmkstick\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mmkstick\033[0m %s\n' "$*" >&2; exit 1; }

# --- what this machine can offer -------------------------------------------
KERNEL="${KERNEL:-$(ls -1 /boot/vmlinuz-* 2>/dev/null | sort -V | tail -1 || true)}"

# ── O INITRAMFS É O DO PROJETO, NÃO O DO HOST (§146.51) ─────────────────
#
# MEDIDO 2026-11-30: esta linha usava `/boot/initrd.img-*` — o initramfs do
# Ubuntu, de 195 MB, que monta o rootfs Ubuntu. Ele não sabe nada do layout
# deste pendrive: não procura a partição squashfs, não conhece `/mnt/root`,
# não faz `switch_root` para `/opt/winnex/winnex --init`.
#
# O initramfs DO PROJETO é `core/out/initramfs.img` — 487 KB, gzip+cpio,
# com o `/init` cujo `cpio -t` e cujo texto eu li (§146.16): ele procura
# `/dev/sd?2`, monta o squashfs, move `/proc /sys /dev` e faz `switch_root`
# para o `launch.sh`. É esse que o pendrive precisa.
#
# E ele NÃO era usado: o `cp "$INITRD" "$BOOTDIR/initramfs.img"` copiava o do
# host, e o grub apontava para um initramfs que tentaria montar outra coisa.
# O `core/out/initramfs.img` era um artefato órfão dentro do próprio projeto.
_INITRAMFS_PROJETO="$TREE/core/out/initramfs.img"
if [ -f "$_INITRAMFS_PROJETO" ]; then
    INITRD="${INITRD:-$_INITRAMFS_PROJETO}"
elif [ -n "${INITRD:-}" ]; then
    say "warning: initramfs do projeto ausente em $_INITRAMFS_PROJETO; usando $INITRD"
    say "         (um initrd de host NÃO monta a partição squashfs deste stick)"
else
    INITRD="$(ls -1 /boot/initrd.img-* 2>/dev/null | sort -V | tail -1 || true)"
    say "warning: initramfs do projeto ausente; usando o do host ($INITRD)"
fi
[ -n "$KERNEL" ] || die "no kernel in /boot; a live image needs one"
# /boot is mode 0700 on Ubuntu: reading the kernel needs root. Saying so here is
# better than failing at the copy with "Permission denied" three steps later.
if [ ! -r "$KERNEL" ]; then
    die "no read permission on $KERNEL — run with sudo, or pass KERNEL=<readable path>"
fi
[ -n "$INITRD" ] || INITRD=""
say "kernel: $KERNEL"
[ -n "$INITRD" ] && say "initrd: $INITRD"

# ── AS FERRAMENTAS, INCLUINDO A QUE O BOOTLOADER EXIGE (§146.19) ────────
#
# MEDIDO 2026-11-29: `grub-mkimage` não estava nesta lista. O script agora o
# chama na p1; sem ele, o `die` do meio da geração aconteceria DEPOIS de
# truncar 2 GB de imagem e particionar — e o erro certo é no começo.
#
# `mcopy` NÃO entra: o script tem fallback por `mount` (o bloco da p1 e o do
# config na p3). Exigir uma ferramenta que ele sabe dispensar seria uma
# dependência que o próprio script contradiz.
for tool in mksquashfs sfdisk mkfs.vfat dd truncate losetup grub-mkimage; do
    command -v "$tool" >/dev/null 2>&1 \
        || die "$tool not found (apt install dosfstools squashfs-tools grub-efi-amd64-bin)"
done

mkdir -p "$OUT"
IMG="$OUT/winnex-stick.img"

# --- the root filesystem, exported from the image --------------------------
say "exporting the root filesystem of $IMAGE"
CONTAINER=$(docker create "$IMAGE" /bin/true)
ROOTFS="$OUT/rootfs"
rm -rf "$ROOTFS"
mkdir -p "$ROOTFS"
docker export "$CONTAINER" | tar -x -C "$ROOTFS"
docker rm "$CONTAINER" >/dev/null

# Docker inside the live system, and the launcher on first login.
mkdir -p "$ROOTFS/work" "$ROOTFS/var/lib/docker" "$ROOTFS/opt/winnex"
# ── A CÓPIA DO KERNEL FALHAVA EM SILÊNCIO (§146.6) ──────────────────────
#
# MEDIDO 2026-11-29, na imagem de 14/nov: `core/out/rootfs/boot/` tinha
# **zero arquivos**, e o `grub.cfg` dentro da mesma imagem apontava
# `linux /boot/vmlinuz`. A imagem existe, tem 271 MB, e não boota.
#
# A causa é esta linha, na versão anterior:
#
#     cp "$KERNEL" "$ROOTFS/boot/vmlinuz" 2>/dev/null || { mkdir -p ...; cp ...; }
#
# O `2>/dev/null` no primeiro `cp` e o `||` que o repete transformam o erro
# REAL — `Permission denied`, porque `/boot` é 0700 e só root lê — em uma
# segunda tentativa que falha do mesmo jeito, também sem mensagem. O script
# segue, gera a imagem, e o defeito só aparece no boot de outra máquina.
#
# Agora: `mkdir` antes (era a causa do primeiro `cp`), e a cópia verifica a si
# mesma. Um pendrive sem kernel não deve ser gerado em silêncio.
# O KERNEL VAI PARA A p1, JUNTO DO BOOTLOADER (§146.16), E NÃO PARA O ROOTFS.
#
# A cópia para `$ROOTFS/boot/` que o §146.6 corrigiu punha o kernel dentro do
# squashfs — que só é montado DEPOIS que o kernel já está rodando. O caminho
# que o bootloader lê é a p1, e é para lá que `$BOOTDIR` copia (mais abaixo).
# Aqui fica só a conferência de que o kernel é legível; a cópia é a da p1.

# ── O INITRAMFS É RECONSTRUÍDO DO FONTE, NÃO HERDADO (§146.51) ──
#
# MEDIDO 2026-11-30: `core/out/initramfs.img` tinha 0 ocorrência de `launch.sh`
# no `/init` e `core/out/initramfs-root/init` tinha 7. O artefato estava
# velho em relação ao fonte, e nenhum script na árvore repackava um no outro
# — então a correção do `/init` (que passa a chamar o `launch.sh`) nunca
# chegaria ao pendrive.
#
# Um initramfs comprimido que não é reconstruído do seu fonte é a mesma classe
# do §146.34 (imagem docker órfã): existe, tem aparência de pronto, e não é
# reproduzível pelo que está versionado.
_INITRAMFS_ROOT="$TREE/core/out/initramfs-root"
if [ -d "$_INITRAMFS_ROOT" ] && [ -f "$_INITRAMFS_ROOT/init" ]; then
    say "empacotando o initramfs do fonte: $_INITRAMFS_ROOT"
    ( cd "$_INITRAMFS_ROOT" \
      && find . -print0 | cpio --null -o -H newc --quiet 2>/dev/null \
         | gzip -9 > "$OUT/initramfs.img" ) \
      || die "não empacotei o initramfs de $_INITRAMFS_ROOT"
    INITRD="$OUT/initramfs.img"
    # A PROVA: o /init que chegou ao arquivo é o que chama o launch.sh.
    if gzip -dc "$OUT/initramfs.img" 2>/dev/null | cpio -i --to-stdout init 2>/dev/null \
         | grep -q 'winnex/launch.sh'; then
        say "initramfs: $(du -h "$INITRD" | cut -f1), /init chama o launch.sh"
    else
        die "o /init empacotado NÃO chama o launch.sh — o pendrive subiria sem motor"
    fi
fi

# The agent image travels on the stick: a live system with no network still
# needs its environment, and pulling at boot assumes a network that a stranger's
# machine may not have.
if docker image inspect winnex-code-cpp:xy >/dev/null 2>&1; then
    say "saving the agent image to the stick"
    docker save winnex-code-cpp:xy -o "$ROOTFS/opt/winnex/winnex-image.tar"
    docker save alpine/socat:latest -o "$ROOTFS/opt/winnex/socat-image.tar" 2>/dev/null || true
else
    say "warning: winnex-code-cpp:xy absent; the stick will not carry the image"
fi

# ── O MOTOR DE INFERÊNCIA, QUE O PENDRAVE NUNCA LEVOU (§146.24) ─────────
#
# MEDIDO 2026-11-30, na imagem de 14/nov: `unsquashfs -l` do squashfs mostrava
# 8.369 itens e **zero** de sg-core, .wnxf ou .safetensors. O pendrive levava o
# agente de 719 KB e nenhum peso — um sistema que sobe e não infere, porque
# `switch_root ... /opt/winnex/winnex --init` executava o agente sem motor.
#
# O QUE ELE LEVA AGORA, e a escolha é MEDIDA (não estimada):
#
#   sg-core (binário)   0,4 MB
#   gateway.py          776 KB
#   .wnxf do 4B         3,8 GB  -> a imagem inteira fica em ~4,0 GB, e cabe
#                                 num pendrive de 8 GB com espaço para dados
#   safetensors do 4B   7,5 GB  -> precisa de pendrive de 16 GB
#
# ── O PADRÃO PASSOU A SER O SAFETENSORS, E ISSO FOI MEDIDO (2026-12-08) ──
#
# O `.wnxf` era o padrão por caber em 8 GB, com "2,6× mais lento" declarado
# como o preço. A medição mostrou que o preço NÃO é lentidão: é a resposta.
#
#   produção, safetensors, :30001   "A capital do Brasil e"
#     -> "A capital do Brasil é **Bras"   em 0,5 s   HTTP 200
#
#   pendrive, .wnxf, mesma pergunta, temperatura 0,1, repetition_penalty 1,3
#     -> "do do do do"                    em 39 s    HTTP 200
#
# HTTP 200 nos dois. O `.wnxf` carrega os 398 tensores sem corromper, abre a
# porta, conta tokens — e degenera. É a mesma classe que o MAPA_WINNEX.md
# registra para o winnex-nano: "produz lixo sem fine-tuning". O TREE já dizia
# que o `.wnxf` está "fora da produção"; agora se sabe por quê.
#
# Um pendrive que responde lixo com HTTP 200 é pior que um que não responde:
# o segundo diz que falhou.
#
# O custo honesto: 7,5 GB exige pendrive de 16 GB. Quem tiver só 8 GB pode
# ainda usar `MODELO=<caminho>/model.wnxf`, com o aviso acima impresso.
MODELO="${MODELO:-$HOME/winnex-models/qwen3-4b/model.safetensors}"
SG_CORE_BIN="${SG_CORE_BIN:-$TREE/sg-core/build/sg-core}"
mkdir -p "$ROOTFS/opt/winnex/bin" "$ROOTFS/opt/winnex/modelos"

# ── O BINÁRIO TEM DE SER DO MESMO libc DO ROOTFS (§146.26) ──────────────
#
# MEDIDO 2026-11-30, DEPOIS de eu ter escrito este bloco: o `sg-core` de
# `sg-core/build/` é **glibc** (`libc.so.6`, `libstdc++.so.6`), e o rootfs do
# pendrive é **Alpine 3.20**, musl (`libc.musl-x86_64.so.1`). Copiar um para
# o outro produz um pendrive que boota e cujo motor não executa —
# "No such file or directory" no binário que existe, que é o erro mais
# confuso que um loader pode dar.
#
# O `core/boot/Dockerfile.minimal` já sabia disto para o AGENTE, e o
# comentário dele diz a frase exata: *"A binary built on glibc does not run
# here, so it is built here — same source, different libc"*.
#
# A regra agora é verificada, não presumida: o `ldd` do binário diz o loader
# que ele pede, e o do rootfs diz o que ele tem.
# ORDEM: o binário que o DOCKERFILE já deixou no rootfs vence; o do host só
# entra se não houver nenhum. O `docker export` do estágio 1b traz o sg-core
# construído em musl — o libc do próprio rootfs — e copiar o do host por cima
# seria trocar um binário que roda por um que não roda.
if [ -x "$ROOTFS/opt/winnex/bin/sg-core" ]; then
    say "motor: sg-core do rootfs ($(du -h "$ROOTFS/opt/winnex/bin/sg-core" | cut -f1), musl)"
elif [ -x "$SG_CORE_BIN" ]; then
    _pede=$(ldd "$SG_CORE_BIN" 2>/dev/null | grep -oE 'ld-musl|ld-linux' | head -1 || true)
    _tem=$(ls "$ROOTFS"/lib/ld-musl* "$ROOTFS"/lib64/ld-linux* 2>/dev/null \
           | grep -oE 'ld-musl|ld-linux' | head -1 || true)
    if [ -n "$_pede" ] && [ -n "$_tem" ] && [ "$_pede" != "$_tem" ]; then
        say "warning: sg-core do host pede $_pede e o rootfs tem $_tem — NÃO copio"
        say "         o Dockerfile.minimal constrói o motor em musl; use a imagem dele"
    else
        cp "$SG_CORE_BIN" "$ROOTFS/opt/winnex/bin/sg-core" || die "não copiei o sg-core"
        say "motor: sg-core do host ($(du -h "$ROOTFS/opt/winnex/bin/sg-core" | cut -f1))"
    fi
else
    say "warning: nenhum sg-core no rootfs nem em $SG_CORE_BIN — o pendrive sobe SEM motor"
fi

if [ -f "$MODELO" ]; then
    # O NOME É PRESERVADO: o sg-core escolhe o leitor pelo que encontra no
    # diretório (`model.safetensors` ou `model.wnxf`). Renomear um para o
    # outro faria o motor usar o leitor errado — que é como o `.wnxf` chegou
    # ao pendrive com aparência de pronto.
    cp "$MODELO" "$ROOTFS/opt/winnex/modelos/$(basename "$MODELO")" \
        || die "não copiei o modelo"
    say "modelo: $(basename "$MODELO") ($(du -h "$ROOTFS/opt/winnex/modelos/$(basename "$MODELO")" | cut -f1))"
    case "$MODELO" in
        *.wnxf)
            say "AVISO: .wnxf MEDIDO HOJE COMO DEGENERADO (responde 'do do do' onde"
            say "       o safetensors responde 'Brasília'). Use só se não houver"
            say "       pendrive de 16 GB. Ver o bloco de escolha acima." ;;
    esac

    # ── O TOKENIZER VAI JUNTO, E ISSO FOI MEDIDO (§146.55) ──────────────
    #
    # MEDIDO 2026-12-08: o `sg-core` carrega os pesos do `.wnxf` e então
    # precisa de `tokenizer.json` NO MESMO DIRETÓRIO. Sem ele:
    #
    #   [sg-core] carregando .../model.wnxf
    #   [sg-core] tokenizer: cannot read .../model.wnxf/tokenizer.json
    #
    # O motor sobe, abre a porta, e não tokeniza nada. O script copiava só o
    # `.wnxf` — um pendrive que "tem modelo" e não consegue ler uma pergunta.
    #
    # O diretório de origem do tokenizer é o do safetensors do mesmo modelo;
    # `TOKENIZER_DIR` permite apontar outro.
    _TOK_DIR="${TOKENIZER_DIR:-$HOME/winnex-models/qwen3-4b}"
    _faltando=""
    for _f in config.json tokenizer.json tokenizer_config.json; do
        if [ -f "$_TOK_DIR/$_f" ]; then
            cp "$_TOK_DIR/$_f" "$ROOTFS/opt/winnex/modelos/" || die "não copiei $_f"
        else
            _faltando="$_faltando $_f"
        fi
    done
    # generation_config/merges/vocab são opcionais para o motor, mas evitam
    # que ele reconstrua o BPE do zero a cada boot.
    for _f in generation_config.json merges.txt vocab.json; do
        [ -f "$_TOK_DIR/$_f" ] && cp "$_TOK_DIR/$_f" "$ROOTFS/opt/winnex/modelos/" || true
    done
    if [ -n "$_faltando" ]; then
        die "tokenizer incompleto em $_TOK_DIR — falta:$_faltando (o motor não tokeniza sem isso)"
    fi
    say "tokenizer: config.json + tokenizer.json de $_TOK_DIR"
    # A prova, e não a mensagem: o diretório entregue ao motor tem o que ele lê.
    for _f in "$(basename "$MODELO")" config.json tokenizer.json; do
        [ -f "$ROOTFS/opt/winnex/modelos/$_f" ] \
            || die "/opt/winnex/modelos/$_f ausente — o pendrive subiria sem inferir"
    done
    say "         formato próprio: 2,6× mais lento que o safetensors (§124.4)"
else
    say "warning: modelo ausente em $MODELO; o pendrive sobe SEM inferência"
fi

if [ -f "$TREE/gateway/gateway.py" ]; then
    cp "$TREE/gateway/gateway.py" "$ROOTFS/opt/winnex/gateway.py" || true
    say "gateway copiado"
fi

# --- the squashfs and the disk image ---------------------------------------
say "compressing the root filesystem"
mksquashfs "$ROOTFS" "$OUT/rootfs.squashfs" -comp zstd -noappend -quiet

say "creating the ${SIZE_MB}MB image"
rm -f "$IMG"
truncate -s "${SIZE_MB}M" "$IMG"

# Four partitions, and each exists for one reason:
#
#   p1  EFI      64 MB, the bootloader
#   p2  SYSTEM   the squashfs, read-only, mounted at /
#   p3  CONFIG   FAT32, mounted at /boot — winnex.conf lives here, and this is
#                why the config is editable by pulling the stick: FAT32 is read
#                by Windows, Mac and Linux with no driver
#   p4  DATA     ext4, mounted at /work — the work survives a reboot when the
#                stick does, and dies with the stick otherwise
sfdisk "$IMG" >/dev/null <<EOF
label: gpt
,64M,U
,${SIZE_MB}M,L,*
,64M,L
,,L
EOF

LOOP=$(losetup --find --show --partscan "$IMG")
trap 'losetup -d "$LOOP" 2>/dev/null || true' EXIT INT TERM
sleep 1

mkfs.vfat -F32 -n WINNEXEFI "${LOOP}p1" >/dev/null

# ── O BOOTLOADER NA p1, E O KERNEL PARA ONDE ELE APONTA (§146.16) ───────
#
# MEDIDO 2026-11-29: esta script fazia `mkfs.vfat` na p1 e parava aí. A
# partição EFI saía VAZIA — e uma UEFI não carrega um disco que não tem
# `EFI/BOOT/BOOTX64.EFI`. Nada depois disso importa: o initramfs de 487 KB
# com o `/init` certo, o squashfs de 193 MB com o busybox — nenhum deles
# chega a rodar porque não há o que carregue o kernel.
#
# E O KERNEL NÃO VAI PARA O ROOTFS. O fluxo que o `initramfs:/init` implementa
# (lido do artefato, §146.16) é:
#
#     firmware -> BOOTX64.EFI -> grub.cfg (na p1) -> kernel + initramfs
#              -> /init monta p2 -> switch_root -> /opt/winnex/winnex --init
#
# O kernel e o initramfs são lidos PELO BOOTLOADER, da p1. Copiá-los para
# `$ROOTFS/boot/` (a linha que o §146.6 corrigiu) os põe num lugar que o
# esquema de boot não consulta: fica dentro do squashfs, que só é montado
# DEPOIS que o kernel já está rodando.
if ! command -v grub-mkimage >/dev/null 2>&1; then
    die "grub-mkimage ausente: instale grub-efi-amd64-bin (o bootloader vai na p1)"
fi

BOOTDIR="$OUT/boot-efi"
# O KERNEL MORA EM /boot/ DENTRO DA p1, e o grub.cfg aponta para lá.
# MEDIDO 2026-12-08, lendo a p1 da imagem de 14/nov com um leitor de FAT32:
# o layout que BOOTA é /boot/vmlinuz + /boot/initramfs.img + /EFI/BOOT/.
# A versão anterior deste script escrevia /vmlinuz na raiz da p1 — um layout
# diferente do que o `grub.cfg` da imagem em uso descreve, e do que o `/init`
# do initramfs espera encontrar ao procurar a partição squashfs.
rm -rf "$BOOTDIR" && mkdir -p "$BOOTDIR/EFI/BOOT" "$BOOTDIR/boot"
cp "$KERNEL" "$BOOTDIR/boot/vmlinuz"
[ -n "$INITRD" ] && cp "$INITRD" "$BOOTDIR/boot/initramfs.img"

cat > "$BOOTDIR/grub.cfg" <<GRUBCFG
set timeout=3
set default=0
menuentry "Winnex AI OS" {
    insmod part_gpt
    insmod fat
    insmod linux
    search --no-floppy --file --set=root /boot/vmlinuz
    linux /boot/vmlinuz root=/dev/ram0 rw console=tty0
    initrd /boot/initramfs.img
}
GRUBCFG

# Um módulo EFI autocontido: grub + os comandos que o grub.cfg usa (part_gpt,
# fat, linux, normal, search). Sem os módulos embutidos, o `insmod` do cfg
# falha e o menu aparece vazio.
grub-mkimage -O x86_64-efi -o "$BOOTDIR/EFI/BOOT/BOOTX64.EFI" \
    -p / part_gpt fat linux normal search test echo \
    || die "grub-mkimage falhou: sem bootloader a imagem NÃO boota na UEFI"

# ── COPIAR PARA A p1: mcopy SE EXISTIR, MOUNT SE NÃO (§146.16) ─────────
#
# MEDIDO 2026-11-29: `mcopy` (mtools) NÃO está instalado nesta máquina, e o
# bloco do config na p3 já tinha o fallback `mount/umount` por isso. O
# bootloader não tinha: um script que exige uma ferramenta ausente e falha
# no `die` não é melhor que um que funciona sem ela — a p1 é FAT32, e FAT32
# monta em qualquer Linux.
BOOTMNT="$OUT/mnt-boot"
if command -v mcopy >/dev/null 2>&1; then
    mcopy -s -i "${LOOP}p1" "$BOOTDIR/boot" "$BOOTDIR/grub.cfg" ::/ \
        || die "não copiei boot/ e grub.cfg para a p1"
    mcopy -s -i "${LOOP}p1" "$BOOTDIR/EFI" ::/EFI \
        || die "não copiei EFI/BOOT/BOOTX64.EFI para a p1"
else
    say "mcopy ausente: montando a p1 para copiar o bootloader"
    rm -rf "$BOOTMNT" && mkdir -p "$BOOTMNT"
    mount "${LOOP}p1" "$BOOTMNT" || die "não montei a p1 (precisa de root)"
    cp -r "$BOOTDIR/boot" "$BOOTDIR/grub.cfg" "$BOOTMNT/" \
        || { umount "$BOOTMNT"; die "não copiei boot/ e grub.cfg para a p1"; }
    cp -r "$BOOTDIR/EFI" "$BOOTMNT/" \
        || { umount "$BOOTMNT"; die "não copiei EFI/BOOT/BOOTX64.EFI para a p1"; }
    sync
    umount "$BOOTMNT" || die "não desmontei a p1"
fi

# A PROVA DE QUE O BOOTLOADER CHEGOU, e não uma mensagem de sucesso.
# A partição EFI sem BOOTX64.EFI é o defeito que esta seção corrige; dizer
# "bootloader na p1" sem conferir repetiria o `say` otimista do §146.6.
if command -v mdir >/dev/null 2>&1; then
    mdir -i "${LOOP}p1" ::/EFI/BOOT >/dev/null 2>&1 \
        || die "a p1 não tem EFI/BOOT — a UEFI não acharia o bootloader"
fi
say "bootloader na p1: BOOTX64.EFI + vmlinuz + initramfs"

# The root partition holds the squashfs as a raw blob; a live initrd mounts it
# with `mount -t squashfs -o loop`. This keeps the image small and avoids
# needing the root filesystem to be writable, which is the point of a live boot.
dd if="$OUT/rootfs.squashfs" of="${LOOP}p2" bs=4M status=none
mkfs.vfat -F32 -n WINNEXCFG "${LOOP}p3" >/dev/null
mkfs.ext4 -q -L WINNEXDATA "${LOOP}p4" >/dev/null

# The config travels with the stick so the first boot has something to read.
CFGDIR="$OUT/cfg"
rm -rf "$CFGDIR" && mkdir -p "$CFGDIR"
cp boot/config/winnex.conf "$CFGDIR/winnex.conf"
mcopy -i "${LOOP}p3" "$CFGDIR/winnex.conf" ::/winnex.conf 2>/dev/null || {
    mount "${LOOP}p3" /mnt && cp "$CFGDIR/winnex.conf" /mnt/ && umount /mnt
}

say "image ready: $IMG ($(du -h "$IMG" | cut -f1))"

if [ -n "$DEVICE" ]; then
    [ -b "$DEVICE" ] || die "$DEVICE is not a block device"
    say "WRITING TO $DEVICE — this erases everything on it"
    dd if="$IMG" of="$DEVICE" bs=4M conv=fsync status=progress
    sync
    say "written. Remove it safely and boot from it."
else
    say "to write it to a stick: $0 --device /dev/sdX"
    say "ou: dd if=$IMG of=/dev/sdX bs=4M conv=fsync status=progress"
fi
