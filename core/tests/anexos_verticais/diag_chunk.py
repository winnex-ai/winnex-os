"""O chunking reduz ou AUMENTA o custo do encoder?"""
import json, socket, time
SOCK="/run/user/1000/winnex-embed.sock"
def emb(textos):
    t=time.time()
    s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(300); s.connect(SOCK)
    s.sendall((json.dumps({"textos":textos})+"\n").encode())
    buf=b""
    while not buf.endswith(b"\n"):
        p=s.recv(1<<20)
        if not p: break
        buf+=p
    s.close(); return time.time()-t
def chunks(txt, tam=256, sobreposicao=0):
    if sobreposicao==0: return [txt[i:i+tam] for i in range(0,len(txt),tam)]
    passo=tam-sobreposicao
    return [txt[i:i+tam] for i in range(0,len(txt),passo)]
emb(["aquecer"])
DOC = ("RELATÓRIO TÉCNICO DE VISTORIA ESTRUTURAL. " * 200)[:20000]
print(f"documento de {len(DOC)} caracteres\n")
sem = emb([DOC])
print(f"SEM chunking (1 texto de {len(DOC)}):          {sem:6.2f}s")
for sobrep in [0, 51]:
    cs = chunks(DOC, 256, sobrep)
    total = sum(len(c) for c in cs)
    t = emb(cs)
    print(f"chunk 256, sobreposicao {sobrep:>2}: {len(cs):>4} chunks = {total:>7} chars: {t:6.2f}s")
