# SPDX-License-Identifier: GPL-3.0-only
"""Motor de Nemotron-Labs-Cascade-3-30B-A3B (.xeiron con los expertos en enrejado y el resto a 6 bits). 52 capas: 23 Mamba2, 23 MoE y 6 de atencion.

Una sola secuencia. La suma residual y la cache de atencion van en fp32. Lectura por trozos de `trozo` tokens; escritura con un CUDA Graph de un
token. Desarrollo, medidas y pruebas de cada kernel: experimentos/nemotron_cascade3."""
import math
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nucleo.transformer.cascade3 import kernels as K
from nucleo.transformer.cascade3.fichero import PATRON, Fichero

H, HD, G, N_SSM, INTER, CONV = 64, 64, 8, 128, 4096, 6144
EPS = 1e-5


class Interrumpido(Exception):
    """La lectura se paro a peticion del cliente."""


def trozo_para(ctx, libre_mb=None):
    """Tokens por trozo de lectura: mas es mas rapido y gasta mas. libre_mb: VRAM libre segun NVML con el modelo ya cargado y sin la cache de atencion.
    Medido con la A3-S en una RTX 5070 Ti: la lectura pide ~1.370 MiB con 4096 y ~850 con 2048. NVML ya descuenta de lo libre lo que se
    reserva el controlador (~400 MiB); se dejan 150 de margen."""
    if libre_mb is None:
        return 4096 if ctx <= 40960 else 2048 if ctx <= 65536 else 1024
    queda = libre_mb - ctx * 12288 / 2**20 - 150
    return 4096 if queda >= 1370 else 2048 if queda >= 850 else 1024


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


class Mamba:
    def __init__(self, s, resto):
        g = lambda n: {k[len(n) + 1:]: v for k, v in resto.items() if k.startswith(n + ".")}
        self.ent, self.sal = K.Lineal6(g("in_proj"), K.D), K.Lineal6(g("out_proj"), INTER)
        f = lambda n: s[n].float().cuda()
        self.cw, self.cb, self.nw, self.D, self.dtb = f("conv1d.weight"), f("conv1d.bias"), f("norm.weight"), f("D"), f("dt_bias")
        self.A = -torch.exp(f("A_log"))
        self.conv, self.S = torch.zeros(CONV, 3, device="cuda"), torch.zeros(H, HD, N_SSM, device="cuda")

    def reset(self):
        self.conv.zero_(), self.S.zero_()

    def _bloques(self, Adt, xdt, B, C, R=128):
        """La recurrencia entera sin bucle: dentro de cada bloque de R tokens con una matriz R x R, y entre bloques con otra n x n.
        El relleno del ultimo bloque lleva dt = 0 y entrada 0, asi que no cambia el estado."""
        L = Adt.shape[1]
        n = -(-L // R)
        rel = n * R - L
        Adt = F.pad(Adt, (0, rel)).view(H, n, R)
        xdt, B, C = (F.pad(v, (0, 0, 0, rel)).view(v.shape[0], n, R, v.shape[-1]) for v in (xdt, B, C))
        cum = Adt.cumsum(-1)
        fin = cum[..., -1]
        M = (C @ B.transpose(-1, -2))[:, None].expand(G, H // G, n, R, R).reshape(H, n, R, R)
        y = (M * torch.exp(cum[..., :, None] - cum[..., None, :])).tril() @ xdt
        del M
        rep = lambda v: v[:, None].expand(G, H // G, n, R, N_SSM).reshape(H, n, R, N_SSM)
        dS = (xdt * torch.exp(fin[..., None] - cum)[..., None]).transpose(-1, -2) @ rep(B)  # lo que aporta cada bloque a su estado final
        P = F.pad(fin.cumsum(-1), (1, 0))                                                    # [H, n+1]: decaimiento hasta el inicio de cada bloque
        W = torch.exp(P[:, :, None] - P[:, None, 1:]).tril(-1)                               # bloque k (fila) recoge los j < k
        S = (W @ dS.reshape(H, n, -1)).view(H, n + 1, HD, N_SSM) + torch.exp(P)[..., None, None] * self.S[:, None]
        self.S.copy_(S[:, -1])
        y = y + torch.exp(cum)[..., None] * (rep(C) @ S[:, :-1].transpose(-1, -2))
        return y.reshape(H, n * R, HD)[:, :L]

    def __call__(self, x, pos):
        L = len(x)
        puerta, h, dt = self.ent(x).split([INTER, CONV, H], -1)
        puerta, dt, c = F.silu(puerta), dt + self.dtb, torch.cat([self.conv, h.T], 1)
        del h                                                                               # la salida de ent (160 MB con 4096 tokens) ya no hace falta
        self.conv.copy_(c[:, -3:])
        h = F.silu(F.conv1d(c[None], self.cw, self.cb, groups=CONV)[0].T)
        del c
        h, B, C = h.split([INTER, G * N_SSM, G * N_SSM], -1)
        h = h.reshape(L, H, HD).transpose(0, 1)                                             # [H, L, HD]
        B, C = (v.reshape(L, G, N_SSM).transpose(0, 1) for v in (B, C))                     # por grupo; lo comparten H/G cabezas
        dt = F.softplus(dt).T                                                    # [H, L]
        Adt, xdt = self.A[:, None] * dt, h * dt[..., None]
        if L > 1:
            y = self._bloques(Adt, xdt, B, C)
        else:
            B, C = (v.repeat_interleave(H // G, 0, output_size=H) for v in (B, C))
            S = self.S * torch.exp(Adt)[..., None] + xdt.transpose(1, 2) @ B
            self.S.copy_(S)
            y = (S @ C.transpose(1, 2)).transpose(1, 2)
        y = (y + self.D[:, None, None] * h).transpose(0, 1).reshape(L, INTER) * puerta
        del h, puerta
        y = y.view(L, G, -1)
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS)).view(L, INTER) * self.nw
        return self.sal(y)


class Atencion:
    def __init__(self, s, resto, ctx):
        g = lambda n: {k[len(n) + 1:]: v for k, v in resto.items() if k.startswith(n + ".")}
        self.q, self.k, self.v, self.o = (K.Lineal6(g(f"{n}_proj"), 4096 if n == "o" else K.D) for n in "qkvo")
        self.uno = K.Atencion1()
        self.fijar(ctx)

    def fijar(self, ctx):
        self.kv = None
        self.kv = torch.zeros(2, 2, ctx, 128, device="cuda")  # fp32: en bf16 el redondeo cambia de experto y da KL 0,02

    def reset(self):
        self.kv.zero_()

    def __call__(self, x, pos):
        L = len(x)
        q = self.q(x).view(L, 32, 128).transpose(0, 1)
        nuevo = torch.stack([self.k(x), self.v(x)]).view(2, L, 2, 128).transpose(1, 2).to(self.kv.dtype)
        self.kv.index_copy_(2, pos, nuevo)
        kv = self.kv if L == 1 else self.kv[:, :, : self.hasta]
        # 16 cabezas de consulta por cada par clave/valor
        n, q = kv.shape[2], q.reshape(2, 16, L, 128)
        if L == 1:                                                   # escribir: kernel de una pasada, solo hasta pos
            y = self.uno(q, kv, pos)
        else:                                                        # leer: por tandas, para que la mascara [tanda, n] no crezca
            col = torch.arange(n, device="cuda")
            mq, mk, mv = q.abs().max(), kv[0].abs().max(), kv[1].abs().max()       # en fp16 con las escalas aparte; la cache sigue en fp32
            k, v = ((z / e).half()[:, None].expand(2, 16, n, 128) for z, e in zip(kv, (mk, mv)))
            q, esc = (q / mq).half(), float(mq * mk) / math.sqrt(128)
            y = []
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                for a in range(0, L, 512):
                    p = pos[a:a + 512, None]
                    m = torch.zeros(len(p), n, device="cuda", dtype=torch.float16).masked_fill_(col > p, float("-inf"))
                    y.append(F.scaled_dot_product_attention(q[:, :, a:a + 512], k, v, attn_mask=m, scale=esc).float().mul_(mv))
            y = torch.cat(y, 2)
        return self.o(y.reshape(32, L, 128).transpose(0, 1).reshape(L, 4096))


class MoE:
    def __init__(self, s, resto, capa, luts=None, cache=None):
        g = lambda n: {k[len(n) + 1:]: v for k, v in resto.items() if k.startswith(n + ".")}
        self.up, self.dn = K.Lineal6(g("shared_experts.up_proj")), K.Lineal6(g("shared_experts.down_proj"))
        # el sesgo ronda un valor grande comun a todos: sin restarlo, el fp32 de p + sesgo solo distingue saltos de ~4e-6 y hay empates exactos entre el
        # 6.o y el 7.o experto, que leer y escribir resuelven distinto. Restar lo mismo a todos no cambia el orden.
        z = s["gate.e_score_correction_bias"].double()
        self.r, self.sesgo = s["gate.weight"].float().cuda(), (z - z.mean()).float().cuda()
        self.ex = K.Expertos(capa["datos"] if cache else capa["datos"].cuda(), capa["desp"], capa["bits"], luts=luts, **(cache or {}))

    def reset(self):
        pass

    def __call__(self, x, pos):
        p = torch.sigmoid(x @ self.r.T)
        top = torch.topk(p + self.sesgo, 6, dim=-1, sorted=False)[1]
        w = p.gather(1, top)
        return self.ex(x, top, w / (w.sum(-1, keepdim=True) + 1e-20) * 2.5) + self.dn(F.relu(self.up(x)).square())


class Motor:
    def __init__(self, ruta, ctx=1024, vram_expertos=0.0, tope=0.0):
        """ruta: .xeiron de Cascade-3. vram_expertos: GB de la tarjeta para la cache de expertos; todos quedan tambien en la RAM. 0 = todos en la
        tarjeta, sin copia en RAM. Al escribir, la cache crece hasta `tope` GiB reservados en total (0 = hasta el pico de la lectura) y encoge antes de
        volver a leer."""
        t = time.time()
        f = Fichero(ruta)
        try:
            self.ctx, self.trozo, self.capas, self.normas = ctx, trozo_para(ctx), [], []
            self.gb, self.tope, self.extra, self.uso = vram_expertos, tope, None, f.uso()
            luts, cache = f.luts(), self.repartir(vram_expertos) if vram_expertos else {}
            for i, c in enumerate(PATRON):
                pre = f"backbone.layers.{i}."
                s, r = f.sueltos(pre + "mixer."), f.seis_bits(pre + "mixer.")
                self.normas.append(f.tensor(pre + "norm.weight").float().cuda())
                self.capas.append(Mamba(s, r) if c == "M" else Atencion(s, r, ctx) if c == "*" else MoE(s, r, f.expertos(i), luts, cache.get(i)))
            self.nf = f.tensor("backbone.norm_f.weight").float().cuda()
            self.cab = K.Lineal6(f.seis_bits("lm_head", "weight")["weight"], K.D)
            emb = f.seis_bits("backbone.embeddings", "weight")["weight"]
            if vram_expertos:                                                        # una fila seguida por token: packed, centers, gravity, sub
                self.emb = K.FilasRam(torch.cat([emb[k].contiguous().view(-1).view(torch.uint8).view(131072, -1) for k in ("packed", "centers", "gravity", "sub")], 1))
            else:
                self.emb = {k: v.cuda() for k, v in emb.items()}
        finally:
            f.cerrar()
        col = torch.arange(0, K.D, 2, device="cuda")
        self.e_bl, self.e_an = col // 256, col % 256 // 32
        self.grafo, self.n, self.uno = None, 0, K.Paso()
        print(f"[cascade3] cargado en {time.time() - t:.0f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    def fijar_contexto(self, ctx):
        """Reserva la cache de atencion para `ctx` tokens (y olvida lo leido)."""
        self.grafo = self.g_log = None
        for c in self.capas:
            if isinstance(c, Atencion):
                c.fijar(ctx)
        self.ctx, self.trozo = ctx, trozo_para(ctx)
        self.reset()

    def agrandar(self):
        """Da a la cache de expertos la memoria que solo usa la lectura."""
        if self.grafo is None:
            self.capturar()
        K._MESA.clear(), K._RAM.clear()
        torch.cuda.synchronize(), torch.cuda.empty_cache()
        libre = (self.tope * 2**30 or torch.cuda.max_memory_reserved()) - torch.cuda.memory_reserved() - 32 * 2**20
        ex = {i: c.ex for i, c in enumerate(self.capas) if isinstance(c, MoE)}
        if libre > 100 * 2**20:
            h = self.repartir(self.gb + libre / 1e9)
            mas = {i: {b: max(0, h[i]["huecos"][b] - (e.p_fin[b] - e.p_ini[b])) for b in (2, 3, 4)} for i, e in ex.items()}
            pide = sum(n * ex[i].t[b] for i, m in mas.items() for b, n in m.items())
            while pide > libre:                                                      # lo repartido por exceso se quita de donde mas huecos nuevos hay
                i, b = max(((i, b) for i in mas for b in (2, 3, 4)), key=lambda x: mas[x[0]][x[1]])
                mas[i][b] -= 1
                pide -= ex[i].t[b]
            self.extra, d = torch.empty(pide, dtype=torch.uint8, device="cuda"), 0
            for i, e in ex.items():
                d = e.agrandar(self.extra, d, mas[i])
        for e in ex.values():
            e.calentar()

    def encoger(self):
        if self.extra is not None:
            for c in self.capas:
                if isinstance(c, MoE):
                    c.ex.encoger()
            self.extra = None
            torch.cuda.synchronize(), torch.cuda.empty_cache()

    def repartir(self, gb):
        """{capa: huecos por nivel de bits y orden de uso}, con el mismo sitio para cada capa. Los de 4 bits (pocos) caben siempre; el resto se reparte
        entre 2 y 3 bits segun los MB que lee cada nivel en la calibracion (uso.json), exponente 1,4 (simular_cache.py)."""
        sal, total = {}, 0.0
        t = {b: 2 * K.D * K.I * (b + 0.1875) / 8e9 for b in (2, 3, 4)}
        for i, (u, b) in self.uso.items():
            n = {k: b.count(k) for k in t}
            if n[2] + n[3] == 0:                                     # todos a 4 bits: una sola clase de huecos
                h4 = min(n[4], int(gb / len(self.uso) / t[4]))
                assert h4 >= 6, "muy poco sitio para la cache de expertos"
                sal[i] = {"huecos": {2: 0, 3: 0, 4: h4}, "orden": sorted(range(len(u)), key=lambda e: -u[e])}
                total += h4 * t[4]
                continue
            libre = gb / len(self.uso) - n[4] * t[4]
            tr = {k: (sum(v for v, x in zip(u, b) if x == k) * t[k]) ** 1.4 for k in (2, 3)}
            h3 = min(n[3], max(6, int(libre * tr[3] / (tr[2] + tr[3]) / t[3])))
            h2 = min(n[2], int((libre - h3 * t[3]) / t[2]))
            h3 = min(n[3], int((libre - h2 * t[2]) / t[3]))
            assert h2 >= min(6, n[2]) and h3 >= min(6, n[3]), "muy poco sitio para la cache de expertos"
            sal[i] = {"huecos": {2: h2, 3: h3, 4: n[4]}, "orden": sorted(range(len(u)), key=lambda e: -u[e])}
            total += h2 * t[2] + h3 * t[3] + n[4] * t[4]
        if not hasattr(self, "nf"):                                                  # solo al cargar, no en cada lectura
            print(f"cache de expertos: {total:.2f} GB en la tarjeta para {sum(sum(c['huecos'].values()) for c in sal.values())} de {len(self.uso) * 128}", flush=True)
        return sal

    def embeber(self, ids):
        e, L = self.emb, len(ids)
        if isinstance(e, K.FilasRam):
            f = e(ids)
            e = {"packed": f[:, :2016], "centers": f[:, 2016:2038].contiguous().view(torch.float16), "gravity": f[:, 2038:2060].contiguous().view(torch.float16),
                 "sub": f[:, 2060:2104]}
        else:
            e = {k: v.view(131072, -1)[ids] for k, v in e.items()}
        b = e["packed"].reshape(L, -1, 3).int()                                      # 3 bytes = 2 planos de 12 bits
        c = torch.stack([(b[..., 0] << 4) | (b[..., 1] >> 4), ((b[..., 1] & 15) << 8) | b[..., 2]], -1).view(L, -1)
        cen, gra = (e[k][:, self.e_bl].float() for k in ("centers", "gravity"))
        nib = (e["sub"].reshape(L, 11, 4)[:, self.e_bl, self.e_an // 2].int() >> (4 * (self.e_an % 2))) & 15
        r = gra * (nib + 1) / 16 * ((c & 31) + 0.5) / 32
        a = -math.pi + ((c >> 5) + 0.5) * 2 * math.pi / 128
        return torch.stack([cen + r * torch.cos(a), cen + r * torch.sin(a)], -1).view(L, K.D)

    def pasar(self, ids, pos):
        h = self.embeber(ids)
        for n, c in zip(self.normas, self.capas):
            h = h + c(rms(h, n), pos)
        return rms(h, self.nf)

    def pasar1(self, ids, pos):
        """Lo mismo que pasar() para un solo token, con los kernels fundidos."""
        P, h = self.uno, self.embeber(ids)[0].contiguous()
        d = torch.zeros_like(h)
        for n, c in zip(self.normas, self.capas):
            x = P.norma(h, d, n, EPS)[None]
            d = P.mamba(c, x, EPS) if isinstance(c, Mamba) else P.moe(c, x) if isinstance(c, MoE) else c(x, pos)[0]
        return P.norma(h, d, self.nf, EPS)[None]

    def reset(self):
        self.n = 0
        for c in self.capas:
            c.reset()

    def leer(self, ids, parar=None):
        """Lee ids (tensor o lista) a continuacion de lo que ya hay y devuelve los logits del ultimo token. parar(): se mira entre trozos; si da
        True, se lanza Interrumpido con el estado coherente hasta self.n."""
        ids = torch.as_tensor(ids, device="cuda").long()
        assert self.n + len(ids) <= self.ctx, "no cabe en el contexto"
        cache = self.gb and len(ids) >= K.DENSO_DESDE
        if cache:
            self.encoger()
        for t in ids.split(self.trozo):
            if parar is not None and parar():
                raise Interrumpido()
            for c in self.capas:
                c.hasta = self.n + len(t)
            h = self.pasar(t, torch.arange(self.n, self.n + len(t), device="cuda"))
            self.n += len(t)
        r = self.cab(h[-1:])[0]
        if cache:
            del h
            self.agrandar()
        return r

    def capturar(self):
        guardado = [(c.conv.clone(), c.S.clone()) if isinstance(c, Mamba) else None for c in self.capas]
        self.g_id, self.g_pos = torch.zeros(1, dtype=torch.long, device="cuda"), torch.full((1,), self.ctx - 1, device="cuda")
        self.cab(self.pasar1(self.g_id, self.g_pos))
        torch.cuda.synchronize()
        self.grafo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.grafo):
            self.g_log = self.cab(self.pasar1(self.g_id, self.g_pos))
        for c, g in zip(self.capas, guardado):
            if g:
                c.conv.copy_(g[0]), c.S.copy_(g[1])
            elif isinstance(c, Atencion):
                c.kv[:, :, -1].zero_()

    def paso(self, tok):
        """Escribe un token (int o tensor [1]) y devuelve los logits del siguiente."""
        if self.grafo is None:
            self.capturar()
        self.g_id.copy_(tok) if torch.is_tensor(tok) else self.g_id.fill_(tok)
        self.g_pos.fill_(self.n)
        self.grafo.replay()
        self.n += 1
        return self.g_log[0]

    def estado(self):
        """Copia en la RAM de lo que resume el pasado en las capas Mamba (~50 MB). La cache de atencion no hace falta: solo depende de los tokens."""
        return [(c.conv.cpu(), c.S.cpu()) for c in self.capas if isinstance(c, Mamba)]

    def restaurar(self, estado, n):
        for c, (conv, S) in zip([c for c in self.capas if isinstance(c, Mamba)], estado):
            c.conv.copy_(conv), c.S.copy_(S)
        self.n = n
