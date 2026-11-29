#!/usr/bin/env python3
"""MCP bridge: expoe o winnex-men REAL (roda dentro do container, com GPU)."""
import json, sys, warnings
warnings.filterwarnings("ignore")
from winnex_claude_men.store import Store, default_index_dir
from winnex_claude_men.middleware import AuditedSearcher
from winnex_claude_men.aar import ReceiptLedger
import pathlib, os

_ST = {"s": None}
def store():
    if _ST["s"] is None:
        _ST["s"] = Store(default_index_dir()).load()
    return _ST["s"]

def main():
    for line in sys.stdin:
        line=line.strip()
        if not line: continue
        try: req=json.loads(line)
        except: continue
        m=req.get("method"); rid=req.get("id")
        if m=="initialize":
            rsp={"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":"2024-11-05",
                 "capabilities":{"tools":{}},"serverInfo":{"name":"winnex-men","version":"0.1.0"}}}
        elif m=="tools/list":
            rsp={"jsonrpc":"2.0","id":rid,"result":{"tools":[{
                "name":"memory_search",
                "description":"Search past Claude Code sessions. Returns hits + scope certificate.",
                "inputSchema":{"type":"object","properties":{
                    "query":{"type":"string"},"k":{"type":"integer","default":15}},
                    "required":["query"]}}]}}
        elif m=="tools/call":
            a=req.get("params",{}).get("arguments",{})
            try:
                out=store().search(a.get("query",""), k=int(a.get("k",15)), prove=True)
                txt=json.dumps(out,ensure_ascii=False)[:40000]
            except Exception as e:
                txt=f"error: {type(e).__name__}: {e}"
            rsp={"jsonrpc":"2.0","id":rid,"result":{"content":[{"type":"text","text":txt}]}}
        else:
            rsp={"jsonrpc":"2.0","id":rid,"error":{"code":-32601,"message":"nao encontrado"}}
        sys.stdout.write(json.dumps(rsp)+"\n"); sys.stdout.flush()
main()
