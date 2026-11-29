"""O custo é o TAMANHO do documento ou a QUANTIDADE de textos?"""
import json, socket, time
SOCK="/run/user/1000/winnex-embed.sock"
def emb(textos):
    t=time.time()
    s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(180); s.connect(SOCK)
    s.sendall((json.dumps({"textos":textos})+"\n").encode())
    buf=b""
    while not buf.endswith(b"\n"):
        p=s.recv(1<<20)
        if not p: break
        buf+=p
    s.close(); return time.time()-t
emb(["aquecer"])
# mesma quantidade, tamanhos diferentes
curto = "Texto curto sobre nódulo pulmonar."
print("MESMA QUANTIDADE (3 textos), TAMANHOS DIFERENTES:")
for n_chars in [100, 1000, 5000, 20000]:
    t = emb([("x"*n_chars)]*3)
    print(f"  3 textos de {n_chars:>6} chars = {n_chars*3:>7} total: {t:6.2f}s")
print()
print("MESMO TAMANHO TOTAL, QUANTIDADES DIFERENTES (~6000 chars):")
for n in [1, 3, 6, 12]:
    tam = 6000//n
    t = emb([("y"*tam)]*n)
    print(f"  {n:>2} textos de {tam:>5} chars: {t:6.2f}s")
