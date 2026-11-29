# winnex-code-cpp

A coding agent written in C++20. It talks the Anthropic Messages protocol, runs
tools on the machine, and keeps its context inside a budget. The only
dependencies are OpenSSL and a vendored `nlohmann/json`.

It also builds a **bootable USB stick**: a minimal Linux that boots straight into
the agent and brings up its own isolated environment — and it manages **fleets of
machines** through one controller key.

```
26,001 lines · 39 modules · 37 test suites · one 2.7 MB binary
```

## Two halves

The C++ binary is the **engine**: it runs the model, the tools and the modes, and
reports what it does as one JSON object per line on stdout.

The Python package in `python/` is a **front end**: it consumes those events and
draws them. Presentation does not belong in the engine — a change to a border
should not recompile the agent, and every interface written in C++ is a
reimplementation.

```bash
pip install ./python              # the front end
pip install "./python[tui]"  # with Rich
winnex-code-interactive
```

```python
from winnex_code import run
for event in run("create a README"):
    print(event.type, event.text or event.tool)
```

The engine's contract: `text_delta`, `text`, `tool_start`, `tool_end`,
`compaction`, `result`. The last is always `result`, with the final text, the
cost and the exit status.

## Documentation

| | |
|---|---|
| [docs/mds/ARCHITECTURE.md](docs/mds/ARCHITECTURE.md) | how the pieces fit, and why each is shaped that way |
| [docs/mds/COMMANDS.md](docs/mds/COMMANDS.md) | every command and option |
| [docs/mds/MODES.md](docs/mds/MODES.md) | where the work happens: container, device, remote, plan |
| [docs/mds/FLEET.md](docs/mds/FLEET.md) | one controller, many machines, and the tree |
| [docs/mds/BOOT.md](docs/mds/BOOT.md) | the bootable disk, its PID 1 and its configurator |
| [docs/mds/TESTING.md](docs/mds/TESTING.md) | what each suite proves, and what it caught |
| [docs/mds/COMPARISON.md](docs/mds/COMPARISON.md) | measured against Claude Code |
| [docs/mds/DEPENDENCIAS.md](docs/mds/DEPENDENCIAS.md) | what it needs to build and to run: libraries, programs, models, and the four things that live outside this repo |
| [boot/WRITING-THE-STICK.md](docs/mds/boot-WRITING-THE-STICK.md) | writing the stick, step by step |

## Why this exists

Two problems with an agent that runs on your machine:

**It dirties the machine.** Packages in `/usr`, gigabytes in `~/.cache`, entries
in `/usr/local/bin`. Here a project defaults to `container`: the directory that
has said nothing gets the mode that touches nothing, and you opt *out* of it.

**It cannot say what it did.** Here every tool call is a block in a SHA3-256 hash
chain, append-only, outside the working directory — so the answer survives the
box being thrown away.

# Quick start: the bootable stick

From a clean machine to a working stick, in order. Every command below was run
on the machine that built this repository.

## 1. Clone

```bash
git clone https://github.com/winnex-ai/winnex-code-cpp.git
cd winnex-code-cpp
```

## 2. One command

```bash
./setup.sh
```

It checks the platform, installs the packages that are missing, compiles,
runs the tests, installs to `/usr/local/bin`, verifies the binary, and builds
the boot image — saying what it is doing at each step, and naming the step when
something fails.

It asks for `sudo` twice, for the two things that need it: `apt-get` and the
install. It never installs Docker — that repository setup is a policy decision,
and a second Docker on a machine is worse than none.

If you prefer to do it by hand, that is steps 3 to 5 below.

## 3. What setup.sh runs

```bash
sudo apt install -y build-essential cmake libssl-dev \
  squashfs-tools cpio dosfstools grub-efi-amd64-bin

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
sudo cmake --install build
```

| package | needed for |
|---|---|
| `build-essential cmake libssl-dev` | compiling the agent |
| `squashfs-tools` | `mksquashfs`, the read-only root of the stick |
| `cpio` | packing the initramfs |
| `dosfstools` | `mkfs.vfat`, the EFI and CONFIG partitions |
| `grub-efi-amd64-bin` | `grub-mkstandalone`, the bootloader |

Docker must be usable **by your user**, not only by root:

```bash
sudo usermod -aG docker "$USER"
# then open a NEW shell — the group is read at login
docker ps
```



```bash
docker ps          # must work WITHOUT sudo
ls -l /boot/vmlinuz-$(uname -r)    # readable only with sudo; that is fine
```

If `docker ps` fails with `permission denied`, see the group note in step 2.

## 4. Build the boot image (Docker image the stick carries)

```bash
docker build -f boot/Dockerfile.minimal -t winnex-min .
```

This is Alpine + Xorg + NetworkManager + the agent: **~876 MB**. It takes a
while the first time.

## 5. Find the stick

```bash
lsblk -o NAME,SIZE,RM,TRAN,MODEL,SERIAL
```

Look for the device with `RM=1` and `TRAN=usb`:

```
NAME   SIZE RM TRAN MODEL           SERIAL
sda    238G  0 sata Samsung SSD
sdb    7,2G  1 usb  USB DISK 2.0   27009A9D9861BC89     ← this one
└─sdb1 7,2G  1 usb
```

**If no `usb` device appears, the stick was not detected.** Try another USB
port and run it again. Do not guess the device name — `/dev/sda` is usually the
disk your system is on.

The builder can do this for you:

```bash
winnex-code stick list
```

## 6. Check before writing

```bash
winnex-code stick check --device /dev/sdb
```

```
  dispositivo : /dev/sdb
  modelo      : USB DISK 2.0
  tamanho     : 7.2 GB
  transporte  : usb
  removível   : sim
  sistema em  : outro disco

  ok    é seguro gravar neste dispositivo
```

The builder **refuses** four cases before writing a byte:

| refusal | why |
|---|---|
| not a block device | nothing to write to |
| it is a partition (`sdb1`) | the write recreates the table; pass the disk |
| **it holds the running system** | the machine dies mid-write |
| it has mounted partitions | the kernel would keep the old data |

`--force` overrides the "fixed disk" check. It does **not** override the
running-system check — that one is absolute.

## 7. Build the image

```bash
winnex-code stick build --size 6000
```

**No `sudo` for the build.** It creates a file the user owns: the FAT
filesystems are made with `mkfs.vfat`, filled by this project's own FAT32 writer
(no mtools, no mount), and the ext4 with `mke2fs -d`. The only step that needs
root is `write`, because writing to a block device always does.

`sudo` is NOT required. The build produces `out/winnex-stick.img` as a normal
file. The one thing that needs root is reading `/boot/vmlinuz` on a system where
it is mode 0700 — pass `--kernel <path>` if you have a readable copy.

```
stick exportando o root filesystem de winnex-min
stick montando o initramfs
stick comprimindo o root filesystem
stick criando a imagem de 6000MB
stick preenchendo as partições
stick imagem pronta: out/winnex-stick.img (6000 MB)
```

The image keeps the file name `winnex-stick.img` even though the command is now
`winnex-code stick`: the file predates the rename, and scripts point at it.

If your disk is full, `--size 4000` still fits everything.

## 8. Write

```bash
sudo winnex-code stick write --device /dev/sdb
```

It writes with `oflag=direct`, then **reads the device back and compares the
sha256**. A stick whose first megabytes are wrong boots to a kernel panic and
the blame looks like the image's.

**This erases the whole stick.**

## 9. Boot it

1. Plug the stick into the target machine.
2. Open the firmware boot menu (usually `F12`, `F11`, `F9` or `Esc` at power-on).
3. Pick the USB device, in **UEFI** mode (not "Legacy").
4. Secure Boot must be **off**: the bootloader is not signed.

What happens, in order:

```
firmware → EFI/BOOT/BOOTX64.EFI (GRUB, 3 s menu)
         → kernel + initramfs from the EFI partition
         → initramfs finds the squashfs, switch_root into it
         → winnex-code --init   (PID 1)
         → graphical configurator: network, provider, API key
         → the agent, in source mode
         → you build containers from the prompt
```

The configurator opens only when the stick has no API key yet. It falls back to
a text prompt when no video driver comes up, so a machine with an unusual GPU
still gets configured.

## 10. What is on each partition

| | | |
|---|---|---|
| p1 | EFI, FAT32 | `EFI/BOOT/BOOTX64.EFI`, `/boot/vmlinuz`, `/boot/initramfs.img` |
| p2 | SYSTEM, squashfs | the read-only root, mounted as `/` |
| p3 | CONFIG, FAT32 | `winnex.conf` — **edit it from Windows, Mac or Linux** |
| p4 | DATA, ext4 | `/work`, the project survives a reboot when the stick does |

`winnex.conf` on the CONFIG partition is plain `KEY=VALUE`:

```ini
provider=deepseek
base_url=https://api.deepseek.com/anthropic
model=deepseek-chat
api_key=            # empty → the boot asks and writes it back
net_mode=dhcp       # dhcp | static | none
```

Editing it from another machine, with no terminal, is the point of putting it
on a FAT partition.

---

# Quick start: the agent, without the stick

```bash
winnex-code key <your-api-key>    # stored once, mode 0600
winnex-code key --endpoint <url>  # wherever the protocol lives
winnex-code key --model <name>    # whatever that endpoint offers
winnex-code key                   # what is set, with the key masked

winnex-code "explain src/context.cpp"
winnex-code                       # interactive, when both ends are a terminal
```

Nothing in the program names a provider. It speaks one wire protocol
(`/v1/messages`), and any endpoint that speaks it works — DeepSeek, Anthropic,
Moonshot, a local model. The default model is empty on purpose: this build
cannot know what a given endpoint offers, and naming one would be wrong the
first time you point elsewhere.

Setting a key writes `~/.config/winnex-code/credentials` with mode 0600. The
environment variables `WNNEX_API_KEY` and `WNNEX_BASE_URL` still work and
override the file for one shell, which is what a script wants.

Options that change what runs:

```
--mcp-config <file>       connect an MCP server (repeatable)
--plugin-dir <dir>        load plugin .so files
--agents <json|file>      roles the model may delegate to
--checkpoint <dir>        record file changes so a turn can be undone
--undo / --rewind <n>     restore files to before the last turn / turn n
--model <name>            override the model
--max-turns <n>           stop after n round-trips (default 40)
--max-budget-usd <amt>    stop before exceeding this (0 disables)
--allowed / --disallowed  which tools may run
--read-only               Read and Grep only
--add-dir <dir>           allow a subtree outside the working dir
--image <file>            attach an image to the first message (repeatable)
--pdf <file>              attach a PDF to the first message (repeatable)
--permission-mode <mode>  default | acceptEdits | plan | bypassPermissions
--stack-up <file>         bring up a stack of services (see below)
--stack-status <env>      what is running in an environment
--stack-down <env>        remove an environment's services
--init                    run as PID 1 (the boot uses this)
```

`winnex-code commands` prints the same list.

---

# Where the work happens

Four modes, declared per directory in `winnex_foundation.json` — this project's
equivalent of CLAUDE.md, created on first use:

| mode | where | default for |
|---|---|---|
| **`container`** | a disposable container, mounted only at the project | **a project** |
| `device` | this machine, under bubblewrap and the allowed root | the install |
| `remote` | another machine over SSH | a project that needs one |
| `plan` | nowhere; it investigates and writes a plan | before a risky change |

The inversion is the point: a directory that has said nothing gets the mode that
touches nothing. Full detail in [docs/mds/MODES.md](docs/mds/MODES.md).

# Instances: one controller, many machines

```
controller
  +-- build-box  [root@10.0.0.10]  /srv/app  container
        +-- dev  [winnex-code-cpp:xy]  /work
```

A machine is one kind of thing the controller operates. A container is reached
through its machine — `docker exec` inside `ssh` — and the composition comes from
the tree, not from a branch in every caller.

```bash
winnex-code fleet init
winnex-code fleet trust root@10.0.0.10
winnex-code fleet tree instances.example.json
winnex-code fleet agent instances.json "build the project"
```

Full detail in [docs/mds/FLEET.md](docs/mds/FLEET.md).

# Multimodal

Images and PDFs travel as blocks, never as text.

- **`Read` returns pixels.** Reading a PNG hands the model an image block, not
  mojibake cut at the result limit.
- **`Screenshot`** captures with whatever the system has (`grim`, `scrot`,
  `gnome-screenshot`, `import`) and refuses with what is missing when there is
  no display.
- **`--image` / `--pdf`** attach files to the first message, in the *same*
  message as the text.

The media type is decided from the **first bytes**, not the filename. A `.png`
that is not a PNG is refused before the request.

---

# Layout

```
src/            implementation, one file per concern
include/winnex/ headers
tests/          one test binary per module
plugins/        C-ABI plugins, built as .so
tools/          the stick builder, linked into winnex-code as `stick`
boot/           the bootable image, its init and its graphical configurator
third_party/    vendored nlohmann/json
bench/          the X vs Y benchmark
```

Implementation in `src/` — 18,744 lines. The headers add 5,033 and `tools/` adds
1,180, for 23,777 in total. (Recounted 2026-11-18: the numbers here were 17,278 /
13,335 / 3,943 and had been stale since the memory and attachment modules
landed. A README that reports the size of an older program is the first thing a
reader checks and the cheapest thing not to keep true.)

| Module | Lines | Responsibility |
|---|---:|---|
| `tools` | 2100 | Read, Write, Edit, Bash, Screenshot, TodoWrite, Glob, Grep, WebFetch, WebSearch; policy: `deny_commands`, `writable_paths`, hooks |
| `main` | 3041 | the CLI: subcommands, mode resolution, the interactive loop |
| `fleet` | 548 | the controller key, the inventory tree, parallel apply, composition over ssh |
| `http` | 573 | HTTPS via OpenSSL, no libcurl; incremental body reading |
| `client` | 707 | the agent loop: send, run tools, append results, bound the turns |
| `tui` | 648 | terminal handling without a library; the WINNEX wordmark and status bar |
| `scan` | 448 | walking a tree, POSIX ERE matching compiled once, parallel readers |
| `fat32` | 436 | the FAT32 structures, written by hand so the disk builds without root |
| `checkpoint` | 422 | previous file contents per turn, including `Bash` changes read from git |
| `environment` | 390 | Terraform's idea: declarative network, state file, reconciliation |
| `mcp` | 325 | MCP over stdio: initialize, tools/list, tools/call |
| `local_model` | 389 | the small local model, for two jobs only: progress narration and the result classifier. Never durable summaries — measured, a 3B drops the numbers |
| `ocr` | 528 | DeepSeek-OCR linked through libmtmd, read in-process. Returns text **and** the mean probability of its tokens, which becomes the document's confidence |
| `documento` | 1543 | the native PDF reader: page geometry, glyph coverage, and how much of the text was lost |
| `anexos` | 1343 | the attachment registry: content-typed, extracted, ranked, and honest about a failed extraction |
| `anexo` | 258 | one attachment: identify by content, not by name, and refuse a name that escapes the directory |
| `busca` | 126 | the lexical/spectral ranking the engine uses when no vectors are supplied |
| `busca_madhava` | 464 | the same search ranked by exact cosine, with a Cauchy-Schwarz exclusion proof |
| `memory_index` | 412 | the memory index: the same lexical rule as `anexos`, kept in step on purpose |
| `openai_wire` | 286 | translation to and from the OpenAI shape, both directions |
| `providers` | 374 | `providers.json`: the router's fields plus the two this program needs |
| `hrr` | 111 | holographic reduced representations, for binding without dimensions growing |
| `license` | 226 | the offline-verifying entitlement |
| `stack` | 315 | Kubernetes' idea: named services, DNS by name, the source-layer guard |
| `worm` | 311 | append-only audit log with a SHA3-256 hash chain |
| `message` | 257 | the wire protocol as types; silent round-trip failures live here |
| `init` | 256 | what PID 1 must do: mount, reap, handle signals |
| `foundation` | 248 | the project's file: rules, mode, the scaffolder |
| `memory` | 436 | three tiers with three lifetimes: source, project, session |
| `stream` | 264 | SSE to `Completion`, including media blocks |
| `subagent` | 230 | a child agent with its own conversation and budget |
| `context` | 223 | trimming a conversation without separating a tool call from its result |
| `media` | 307 | sniffing, measuring and base64 for images and PDFs |
| `search_tool` | 193 | the Grep tool: find files, then find lines |
| `web_tool` | 203 | WebFetch and WebSearch |
| `credentials` | 176 | the file behind `winnex-code key`; mode 0600 |
| `session` | 171 | line-delimited JSON session files |
| `plugin` | 143 | loading shared objects and running hooks |
| `retry` | 75 | classification and backoff: 401 is not retried, 429 is |

---|---|
| `http` | HTTPS via OpenSSL, no libcurl |
| `message` | the wire protocol as types; silent round-trip failures live here |
| `client` | the agent loop, tool dispatch, budget and turn limits |
| `context` | measuring and compacting the conversation |
| `tools` | Read, Write, Edit, Screenshot, TodoWrite, Glob, Grep, WebFetch, WebSearch, Bash |
| `media` | sniffing, measuring and base64 for images and PDFs |
| `worm` | append-only audit log with a SHA3-256 hash chain |
| `memory` | the three-tier memory ladder: source, project, session |
| `environment` | the isolated network and its state file |
| `stack` | services inside an environment, and the source-layer guard |
| `init` | what PID 1 must do: mount, reap, handle signals |
| `checkpoint` | recording file changes so a turn can be undone |
| `subagent`, `plugin`, `mcp` | delegation, C-ABI plugins, MCP servers |
| `tui`, `stream`, `session` | terminal frame, streaming output, saved sessions |

---

# What is not finished

Said plainly, because a README that only lists what works is a README that
wastes somebody's afternoon.

- **The graphical configurator has never run on real hardware.** It is verified
  to be called, to try `modesetting` → `fbdev` → `vesa`, and to fall back to
  text without a display. Xorg on unknown hardware is where live images fail.
- **The stick has not been booted.** The image is verified by inspection —
  GPT table, `BOOTX64.EFI` with a valid `MZ` signature, kernel and initramfs
  present, squashfs sized to fit. No machine has started from it yet.
- **Secure Boot must be off.** The bootloader is unsigned.
- **The API key is plain text** on the CONFIG partition. Use a key you can
  revoke.
- **No network isolation from the host on a plain run.** Container mode uses
  `--network host` so the model endpoint is reachable; the filesystem is
  isolated, the network is not.
- **The audit chain does not prove completeness.** It proves no record was
  altered. A truncated tail leaves a valid chain.

---

# Conventions

- Every non-obvious decision carries a comment saying **why**; a measured
  mistake is recorded as one rather than quietly fixed.
- A test that checks behaviour exercises the real code path, not a
  reimplementation of it.
- No new dependency without a measured reason. The build is small on purpose.
- **Code is English, end to end**: identifiers, comments, strings the user
  sees, error messages, script output, the bootloader's own messages. A codebase
  that mixes two languages in its output is a codebase where half the messages
  are edited by someone who cannot read them.
- Commit messages are in Portuguese — they are history for this repository's
  owner, not part of the product.

# License

BSL 1.1 — see `LICENSE`. Contact: pay@winnex.ai
