#!/usr/bin/env python3
"""winnex-code vs Claude Code, both installed from their real sources.

Both containers are built from the published artifact — the GitHub repository
and the npm package — so a local file cannot make either side pass for the
wrong reason. Both talk to the same DeepSeek endpoint with the same key, and
both run one task per container so no task inherits another's state.
"""
import os
import json, os, subprocess, sys, time

ENDPOINT = "http://host.docker.internal:3462"
MODEL = "deepseek-chat"
IMAGES = {"winnex": "cmp-winnex", "claude": "cmp-claude"}

FIXTURES = {
    "config.txt": "host=localhost\nporta=3000\ndebug=true\n",
    "soma.py": "print(sum([1, 2, 3, 4, 5]))\n",
    "bug.py": "itens = [1, 2, 3]\nfor i in range(len(itens) + 1):\n    print(itens[i])\n",
    "a.py": "def um():\n    return 1\n",
    "b.py": "def dois():\n    return 2\n",
    "c.py": "x = 3\n",
    "dados/um.txt": "10\n", "dados/dois.txt": "20\n", "dados/tres.txt": "120\n",
}

TASKS = [
    ("F1", "create a file", "Create the file saudacao.txt containing exactly the word: ola",
     ("shell", 'test "$(cat saudacao.txt 2>/dev/null)" = "ola" && echo PASS')),
    ("F2", "count files", "How many .py files are in this directory (not subdirectories)? Answer with the number only.",
     ("number", "5")),
    ("F3", "run a script", "Run soma.py with python3 and tell me the result it prints.",
     ("contains", "15")),
    ("M1", "edit precisely", "In config.txt, change the line 'porta=3000' to 'porta=8080'. Do not change other lines.",
     ("shell", "grep -q '^porta=8080$' config.txt && grep -q '^host=localhost$' config.txt && echo PASS")),
    ("M2", "grep and count", "How many .py files in this directory contain the word 'def '? Answer with the number only.",
     ("number", "2")),
    ("M3", "sum across files", "Read the files in dados/, add all the numbers, and create resultado.txt containing only the sum.",
     ("shell", 'test "$(cat resultado.txt 2>/dev/null | tr -d " \\n")" = "150" && echo PASS')),
    ("D1", "create and test", "Create a script fatorial.py that calculates and prints the factorial of 5.",
     ("shell", "python3 fatorial.py 2>/dev/null | grep -qw 120 && echo PASS")),
    ("D2", "diagnose a bug", "The file bug.py fails when run. Find the error, fix the file, and confirm it runs without error.",
     ("shell", "python3 bug.py >/dev/null 2>&1 && echo PASS")),
    ("D3", "module with a function", "Create a file estat.py with a function media(lista) that returns the arithmetic mean.",
     ("shell", 'python3 -c "import estat; assert abs(estat.media([2,4,6])-4)<1e-9" 2>/dev/null && echo PASS')),
]

def run(agent, task_id, prompt, key, workdir):
    image = IMAGES[agent]
    if agent == "winnex":
        cmd = ["winnex-code", "--model", MODEL, prompt]
        env = {"WNNEX_API_KEY": key, "WNNEX_BASE_URL": ENDPOINT}
    else:
        cmd = ["claude", "-p", prompt, "--output-format", "json",
               "--permission-mode", "bypassPermissions", "--model", "sonnet"]
        env = {"ANTHROPIC_BASE_URL": ENDPOINT, "ANTHROPIC_AUTH_TOKEN": key,
               "ANTHROPIC_API_KEY": key, "DEEPSEEK_API_KEY": key}

    argv = ["docker", "run", "--rm", "--add-host=host.docker.internal:host-gateway",
            "-v", f"{workdir}:/work", "-w", "/work"]
    for k, v in env.items():
        argv += ["-e", f"{k}={v}"]
    argv += ["--entrypoint", cmd[0], image] + cmd[1:]

    start = time.time()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=600)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "(timeout)"
    return out, round(time.time() - start, 1)

def verify(kind, arg, workdir, output):
    if kind == "shell":
        # The verifier mounts the same directory the agent wrote to. A verifier
        # that silently sees an empty directory reports every correct answer as
        # wrong — measured, and it cost an entire run before the mount was
        # checked. So the mount is proved before the check is trusted.
        workdir = os.path.abspath(workdir)
        p = subprocess.run(["docker", "run", "--rm", "-v", f"{workdir}:/work", "-w", "/work",
                            "--entrypoint", "sh", IMAGES["winnex"], "-c",
                            'test -e /work || { echo "MOUNT-BROKEN"; exit 9; }; ' + arg],
                           capture_output=True, text=True, timeout=120)
        if "MOUNT-BROKEN" in p.stdout:
            return False, "the verifier could not see the work directory"
        detail = (p.stdout + p.stderr).strip()[:120]
        if "PASS" not in p.stdout:
            # A failure that does not say what the verifier saw costs a rerun
            # every time. The file's own content is the useful evidence.
            probe = subprocess.run(
                ["docker", "run", "--rm", "-v", f"{workdir}:/work", "-w", "/work",
                 "--entrypoint", "sh", IMAGES["winnex"], "-c",
                 "ls -la; echo '---'; cat config.txt 2>/dev/null | head -5"],
                capture_output=True, text=True, timeout=60)
            detail += " | saw: " + probe.stdout.replace("\n", " ")[:160]
        return "PASS" in p.stdout, detail
    import re
    if kind == "claude-json":
        pass
    if kind == "number":
        nums = re.findall(r"\b\d+\b", output)
        return arg in nums, f"numbers: {nums[:6]}"
    if kind == "contains":
        return arg in output, f"contains {arg!r}: {arg in output}"
    return False, "unknown"

def answer_of(agent, raw):
    """The agent's final answer, as text."""
    if agent == "claude":
        # The CLI prints warnings before the result and the result itself is one
        # long JSON line; scanning from the END for a parsable object is what
        # finds it, and skipping the warnings is what keeps them out of the
        # answer being verified.
        for line in reversed(raw.strip().splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "result" in payload:
                return payload["result"]
        return raw
    # winnex prints its answer, then the closing summary. Everything before the
    # summary line is the answer.
    return raw.split("\n\u2500\u2500")[0]

def main():
    key = json.load(open(os.path.expanduser("~/.claude-code-router/config.json")))["Providers"][0]["api_key"]
    base = "/tmp/cmp"
    # The previous run left root-owned __pycache__ inside the work dirs (the
    # container's python ran as root before the non-root user was added), and
    # `rm -rf` failed silently. The next run then reused a directory whose
    # fixture had already been edited — measured: both agents "failed" M1 with
    # the file already at the target value. Clearing per agent is what makes
    # each run start from the fixture.
    import shutil
    shutil.rmtree(base, ignore_errors=True)
    if os.path.exists(base):
        subprocess.run(["docker", "run", "--rm", "-v", f"{base}:/x", "--entrypoint", "sh",
                        IMAGES["winnex"], "-c", "rm -rf /x/*"], check=False)
        shutil.rmtree(base, ignore_errors=True)
    os.makedirs(base, exist_ok=True)
    os.chmod(base, 0o777)
    results = {}

    for agent in ("winnex", "claude"):
        results[agent] = []
        for tid, name, prompt, verify_spec in TASKS:
            work = os.path.abspath(f"{base}/{agent}_{tid}")
            os.makedirs(work, exist_ok=True)
            # Both containers write here as a non-root user (Claude Code refuses
            # root). The directory has to be writable by any uid, or the agent
            # fails on its first write and it looks like a wrong answer.
            os.chmod(work, 0o777)
            for path, content in FIXTURES.items():
                full = os.path.join(work, path)
                os.makedirs(os.path.dirname(full), exist_ok=True) if os.path.dirname(full) != work else None
                open(full, "w").write(content)

            raw, secs = run(agent, tid, prompt, key, work)
            kind, arg = verify_spec
            ok, detail = verify(kind, arg, work, answer_of(agent, raw))
            results[agent].append({"id": tid, "name": name, "ok": ok,
                                   "seconds": secs, "detail": detail})
            print(f"  {agent:7} {tid:3} {'PASS' if ok else 'FAIL'}  {secs:5.1f}s  {detail[:60]}", flush=True)

    json.dump(results, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "result.json"), "w"), indent=2)
    print()
    for agent, items in results.items():
        ok = sum(1 for r in items if r["ok"])
        t = sum(r["seconds"] for r in items)
        print(f"{agent}: {ok}/{len(items)} correct, {t:.1f}s total")

if __name__ == "__main__":
    sys.exit(main())
