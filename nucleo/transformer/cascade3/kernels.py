# SPDX-License-Identifier: GPL-3.0-only
"""Lanzadores de gemv_fila.cuh. Todo con formas fijas y sin sincronizar: se puede capturar en un CUDA Graph."""
import ctypes
from pathlib import Path

import torch

from nucleo.transformer.Code_Cpp.nvrtc_engine import compile_cuda_kernel, launch_kernel

_F = Path(__file__).with_name("gemv_fila.cuh")
D, I = 2688, 1856
GRUPO = 8                                          # expertos descomprimidos a la vez en la lectura (10 MB cada mitad)
DENSO_DESDE = 8                                    # con tantos tokens o mas compensa descomprimir la matriz entera
_MESA = {}
FILAS = 16                                         # filas por bloque al descomprimir
ADEL = 0                                           # filas en curso por warp; 0 = lo que diga cada .cuh (para barridos)


def _mesa(n):
    """Memoria de trabajo comun para la matriz descomprimida (fp16)."""
    if _MESA.get("t") is None or _MESA["t"].numel() < n:
        _MESA["t"] = None
        _MESA["t"] = torch.empty(n, dtype=torch.float16, device="cuda")
    return _MESA["t"][:n]


def _a16(x):
    """(x en fp16 dividido por el maximo de su fila, ese maximo): asi ninguna fila se sale del rango del fp16."""
    s = x.abs().amax(-1, keepdim=True).clamp_min_(1e-30)
    return (x / s).half(), s


def _k(nombre, *fs, hilos=256):
    fs = fs or (_F,)
    k = compile_cuda_kernel(f"#define HILOS {hilos}\n" + (f"#define ADEL {ADEL}\n" if ADEL else "") + "\n".join(f.read_text(encoding="utf-8") for f in fs), nombre, fs[-1].name)
    assert k is not None, f"no compila {nombre}"
    return k


def _lanzar(k, grid, args, hilos=256):
    vals = [a if isinstance(a, ctypes.c_float) else ctypes.c_int(a) if isinstance(a, int) else ctypes.c_void_p(a.data_ptr()) for a in args]
    launch_kernel(k, grid, (hilos, 1, 1), [ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])


class Lineal6:
    """Matriz a 6 bits en VRAM. x [N, K] -> [N, M] fp32."""

    def __init__(self, campos, K=None, bloques=0):
        """K: ancho real; hace falta si es multiplo de 256 (la forja lo guarda por bloques, con los mismos bytes seguidos)."""
        self.c = {k: v.cuda() for k, v in campos.items()}
        p = self.c["packed"]
        self.K = K or p.shape[1] * 8 // 6
        self.M = p.numel() * 8 // 6 // self.K
        self.bloques, self.k, self.kd = bloques or 70, _k(f"lineal6_{self.K}"), _k("densa6")

    def __call__(self, x):
        x = x.reshape(-1, self.K).float().contiguous()
        if len(x) >= DENSO_DESDE:
            out, paso, (x, s) = [], 8192, _a16(x)                                              # por filas: la cabecera tiene 131072
            for m in range(0, self.M, paso):
                n = min(paso, self.M - m)
                W = _mesa(n * self.K)
                P = -(-self.K // 256)
                c = [self.c["packed"].reshape(-1)[m * self.K * 6 // 8:], self.c["centers"].reshape(-1)[m * P:],
                     self.c["gravity"].reshape(-1)[m * P:], self.c["sub"].reshape(-1)[m * P * 4:]]
                _lanzar(self.kd, (-(-n // 32), 1, 1), [*c, W, self.K, n, 32])
                out.append(x @ W.view(n, self.K).T)
            return torch.cat(out, 1).float().mul_(s)
        out = torch.empty(len(x), self.M, device="cuda")
        _lanzar(self.k, (self.bloques, len(x), 1), [*(self.c[k] for k in ("packed", "centers", "gravity", "sub")), x, out, self.M])
        return out


TRAER, _RAM = 16, {}


def _fijada(n):
    """RAM fijada del tamano justo (pin_memory de PyTorch redondea a la potencia de dos siguiente). cuMemHostAlloc da la misma direccion en CPU y
    en GPU; con cudaHostRegister pueden ser distintas. No se libera hasta que acaba el proceso."""
    p = ctypes.c_void_p()
    r = ctypes.WinDLL("nvcuda.dll").cuMemHostAlloc(ctypes.byref(p), ctypes.c_size_t(n), 0)
    if r:
        raise RuntimeError(f"no hay {n / 1e9:.2f} GB de RAM que fijar para los expertos (error {r})")
    return torch.frombuffer((ctypes.c_uint8 * n).from_address(p.value), dtype=torch.uint8)


class Expertos:
    """Los expertos de una capa: `datos` (uint8 en VRAM), `desp` [E, 8] desplazamientos (up y down: packed, centers, gravity, sub), `bits` [E]."""

    def __init__(self, datos, desp, bits, bloques=35, luts=None, hilos=256, huecos=None, orden=()):
        """luts: (int32 [256 + 4096 + 4096], escalas [3]) si los expertos van con enrejado y sin centro (gemv_enrejado.cuh).
        huecos {2: n, 3: n, 4: n}: solo caben esos en la tarjeta, como cache de los usados hace menos; `datos` va en CPU y todos quedan ademas en
        RAM fijada. orden: expertos de mas a menos usados, para llenar la cache al arrancar."""
        self.huecos, self.ult = huecos, None
        if huecos:
            assert luts, "la cache solo esta hecha para el enrejado"
            datos, desp = self._cache(datos, desp.long(), bits.tolist(), orden)
        self.datos, self.bits, self.bloques = datos, bits.int().cuda(), bloques
        self.dirs = desp.long().cuda() + (0 if huecos else datos.data_ptr())
        e, fs = ("_e", (_F, _F.with_name("gemv_enrejado.cuh"))) if luts else ("", ())
        self.extra = [t.cuda() for t in luts] if luts else []
        self.up, self.dn = (_k(n + e, *fs, hilos=hilos) for n in ("experto_up", "experto_down"))
        self.hilos = hilos
        self.varios = _k("densa_varios" + e, *fs)
        if huecos:
            self.decidir, self.traer = _k("decidir", *fs), _k("traer", *fs)
        self.relu2, self.sumar, self.b = _k("relu2_16"), _k("sumar_pares"), bits.tolist()

    def _cache(self, datos, desp, bits, orden):
        """Un trozo seguido por experto en RAM fijada (up y luego down, campos alineados a 128) y los huecos de la tarjeta, llenos con los primeros de
        `orden`. Devuelve (huecos en VRAM, direcciones absolutas en la RAM)."""
        P, al = lambda K: -(-K // 256), lambda n: (n + 127) // 128 * 128
        rel, tam, self.mitad, largo = torch.zeros(5, 8, dtype=torch.long), [0] * 5, {}, {}
        for b in (2, 3, 4):
            largo[b] = [I * D * b // 8, 0, I * P(D) * 2, I * P(D) * 4, D * I * b // 8, 0, D * P(I) * 2, D * P(I) * 4]
            for c, n in enumerate(largo[b]):
                if c == 4:
                    self.mitad[b] = tam[b]
                rel[b, c] = tam[b]
                tam[b] += al(n)
        self.ini, o = [], 0
        for b in bits:
            self.ini.append(o)
            o += tam[b]
        self.ram = _fijada(o)
        for e, b in enumerate(bits):
            for c, n in enumerate(largo[b]):
                if n:
                    self.ram[self.ini[e] + int(rel[b, c]):][:n] = datos[int(desp[e, c]):][:n]
        clase, lugar, ini, fin, n = [], [], [0] * 6, [0] * 6, 0
        for b in (2, 3, 4):
            ini[b] = len(clase)
            for _ in range(self.huecos.get(b, 0)):
                clase.append(b), lugar.append(n)
                n += tam[b]
            fin[b] = len(clase)
            mas = bits.count(b) - self.huecos.get(b, 0)                       # sitio en las tablas para los huecos que se anaden al escribir
            clase += [b] * mas
            lugar += [0] * mas
        cpu, donde, quien, edad, libre = torch.zeros(n, dtype=torch.uint8), [-1] * len(bits), [-1] * len(clase), [-10**6] * len(clase), ini[:]
        for k, e in enumerate(orden):
            b = bits[e]
            if libre[b] < fin[b]:
                s = libre[b]
                libre[b] += 1
                donde[e], quien[s], edad[s] = s, e, -k
                cpu[lugar[s]:][:tam[b]] = self.ram[self.ini[e]:][:tam[b]]
        vram, c = cpu.cuda(), lambda v, t=torch.int32: torch.tensor(v, dtype=t, device="cuda")
        self.lugar = [vram.data_ptr() + a for a in lugar]                     # los de mas no valen nada hasta agrandar()
        self.trozo = [(vram, a) for a in lugar]
        self.p_ini, self.p_fin, self.fin0 = ini, fin[:], fin[:]
        base = torch.tensor(self.ini) + self.ram.data_ptr()
        self.t, self.rel, self.rel_g, self.tam = tam, rel, rel.cuda(), c(tam, torch.long)
        self.base, self.hueco, self.lim = base.cuda(), c(self.lugar, torch.long), c(ini + fin)
        self.donde, self.quien, self.edad, self.reloj = c(donde), c(quien), c(edad), c([0])
        return vram, base[:, None] + rel[torch.tensor(bits)]

    def _adelantar(self, usados, lado, donde, k):
        """Lectura por trozos: direcciones de los expertos del grupo; los que no estan en la tarjeta se copian (solo la mitad up o down) por otro flujo,
        al bufer k (0 o 1), mientras la tarjeta calcula el grupo anterior."""
        paso = max(max(self.mitad[b], self.t[b] - self.mitad[b]) for b in (2, 3, 4))
        if "s" not in _RAM or _RAM["paso"] < paso:
            torch.cuda.synchronize()
            _RAM.update(s=torch.cuda.Stream(), paso=paso, z=[torch.empty(GRUPO * paso, dtype=torch.uint8, device="cuda") for _ in range(2)], libre=[None, None])
        paso, z, dirs = _RAM["paso"], _RAM["z"][k], []
        with torch.cuda.stream(_RAM["s"]):
            if _RAM["libre"][k] is not None:
                _RAM["s"].wait_event(_RAM["libre"][k])
            for q, e in enumerate(usados):
                b = self.b[e]
                m = self.mitad[b]
                if donde[e] >= 0:
                    o = self.lugar[donde[e]]
                else:
                    a, n = (self.ini[e] + m, self.t[b] - m) if lado else (self.ini[e], m)
                    z[q * paso:q * paso + n].copy_(self.ram[a:a + n], non_blocking=True)
                    o = z.data_ptr() + q * paso - (m if lado else 0)
                dirs.append(self.rel[b] + o)
            t = torch.stack(dirs).cuda()
            listo = _RAM["s"].record_event()
        return t, listo, k

    def agrandar(self, extra, desde, mas):
        """Anade huecos {bits: n} en el tensor `extra` a partir del byte `desde`. Devuelve el primer byte libre."""
        for b, n in mas.items():
            for s in range(self.p_fin[b], self.p_fin[b] + n):
                self.lugar[s], self.trozo[s] = extra.data_ptr() + desde, (extra, desde)
                desde += self.t[b]
            self.p_fin[b] += n
        self.hueco.copy_(torch.tensor(self.lugar))
        self.lim.copy_(torch.tensor(self.p_ini + self.p_fin, dtype=torch.int32))
        return desde

    def encoger(self):
        """Quita los huecos anadidos; lo que hubiera en ellos sigue en la RAM."""
        quien, donde, edad = self.quien.tolist(), self.donde.tolist(), self.edad.tolist()
        for b in (2, 3, 4):
            for s in range(self.fin0[b], self.p_fin[b]):
                if quien[s] >= 0:
                    donde[quien[s]] = -1
                quien[s], edad[s], self.trozo[s] = -1, -10**6, None
        self.p_fin = self.fin0[:]
        for a, x in ((self.quien, quien), (self.edad, edad), (self.donde, donde), (self.lim, self.p_ini + self.p_fin)):
            a.copy_(torch.tensor(x, dtype=torch.int32))

    def calentar(self):
        """Al acabar una lectura: deja en la cache los expertos usados hace menos, como si se hubiera escrito token a token."""
        if self.ult is None:
            return
        n = len(self.ult)
        v = torch.full((len(self.b),), -1, device="cuda").scatter_reduce_(0, self.ult.reshape(-1), torch.arange(n, device="cuda").repeat_interleave(self.ult.shape[1]), "amax")
        v, quien, edad, r = v.tolist(), self.quien.tolist(), self.edad.tolist(), int(self.reloj)
        donde = self.donde.tolist()
        for b in (2, 3, 4):
            sitio = range(self.p_ini[b], self.p_fin[b])
            viejo = {quien[s]: edad[s] - 10**7 for s in sitio if quien[s] >= 0}                 # lo que ya estaba cuenta como mas antiguo que todo el trozo
            cand = {**viejo, **{e: x for e, x in enumerate(v) if x >= 0 and self.b[e] == b}}
            quedan = sorted(cand, key=lambda e: -cand[e])[:len(sitio)]
            libres = [s for s in sitio if quien[s] not in quedan]
            for e in quedan:
                s = donde[e]
                if s < 0:
                    s = libres.pop()
                    if quien[s] >= 0:
                        donde[quien[s]] = -1
                    quien[s], donde[e] = e, s
                    z, a = self.trozo[s]
                    z[a:a + self.t[b]].copy_(self.ram[self.ini[e]:self.ini[e] + self.t[b]], non_blocking=True)
                edad[s] = r - n + cand[e] if e not in viejo or v[e] >= 0 else edad[s] - n
        for a, x in ((self.quien, quien), (self.edad, edad), (self.donde, donde)):
            a.copy_(torch.tensor(x, dtype=torch.int32))
        self.ult = None

    def _por_trozo(self, x, top, pesos):
        """Ordena los pares (token, experto) por experto y va por grupos de GRUPO expertos, de mas a menos tokens: descomprime el grupo una vez y lo
        multiplica de golpe, con filas de relleno hasta el experto con mas tokens. Todo en fp16 con la escala de cada fila aparte."""
        t, G = top.shape[1], GRUPO
        plano = top.reshape(-1)
        cuantos = torch.bincount(plano, minlength=len(self.b)).tolist()       # sincroniza: solo en lectura
        usados = sorted((e for e, n in enumerate(cuantos) if n), key=lambda e: -cuantos[e])
        rango, desde, base, grupos, o, r = [0] * len(self.b), [], [], [], 0, 0
        for g in range(0, len(usados), G):
            alto = cuantos[usados[g]]
            grupos.append((len(usados[g:g + G]), alto, r))
            for e in usados[g:g + G]:
                rango[e] = len(desde)
                desde.append(o), base.append(r)
                o, r = o + cuantos[e], r + alto
        lista, rango, desde, base, n_de = torch.tensor([usados, [rango[e] for e in usados], desde, base, [cuantos[e] for e in usados]]).cuda()
        orden = torch.zeros(len(self.b), dtype=torch.long, device="cuda").index_copy_(0, lista, rango)[plano].argsort(stable=True)
        inv = orden.argsort()
        q = torch.repeat_interleave(rango, n_de, output_size=len(plano))      # a que experto toca cada par ya ordenado
        sitio = (torch.arange(len(plano), device="cuda") - desde[q] + base[q])[inv]                     # fila de cada par en la salida con relleno
        fila = torch.zeros(r, dtype=torch.long, device="cuda").index_copy_(0, sitio, torch.arange(len(plano), device="cuda") // t)
        donde = self.donde.tolist() if self.huecos else None
        sig = self._adelantar(usados[:G], 0, donde, 0) if self.huecos else None
        self.ult = top if self.huecos else None
        (x, sx), y, s = _a16(x), torch.empty(r, D, dtype=torch.float16, device="cuda"), torch.empty(r, device="cuda")
        for i, (n, alto, r0) in enumerate(grupos):
            f, v = fila[r0:r0 + n * alto], None
            for lado, K, M in ((0, D, I), (1, I, D)):
                dirs, cual = self.dirs, lista[i * G:]
                if donde is not None:
                    d, listo, k = sig
                    sig = self._adelantar(usados[i * G:(i + 1) * G], 1, donde, 1 - k) if not lado else self._adelantar(usados[(i + 1) * G:(i + 2) * G], 0, donde, 1 - k) if i + 1 < len(grupos) else None
                    torch.cuda.current_stream().wait_event(listo)
                    d.record_stream(torch.cuda.current_stream())
                    dirs = self.dirs.index_copy(0, cual[:n], d)
                W = _mesa(G * D * I)[:n * D * I]
                _lanzar(self.varios, (-(-M // FILAS), n, 1), [dirs, self.bits, cual, lado, W, K, M, FILAS, *self.extra])
                if donde is not None:
                    _RAM["libre"][k] = torch.cuda.current_stream().record_event()
                sal = y[r0:r0 + n * alto].view(n, alto, D) if lado else torch.empty(n, alto, I, dtype=torch.float16, device="cuda")
                torch.bmm((v if lado else x[f]).view(n, alto, K), W.view(n, M, K).transpose(1, 2), out=sal)
                if not lado:
                    v = sal
                    _lanzar(self.relu2, (-(-n * alto // 8), 1, 1), [v, sx, f, s[r0:], I, n * alto])
        out = torch.empty(len(top), D, device="cuda")                         # suma siempre en el mismo orden (index_add_ no lo garantiza)
        _lanzar(self.sumar, (-(-len(top) // 8), 1, 1), [y, s, sitio, pesos.float().contiguous(), out, D, t, len(top)])
        return out

    def crudo(self, x, top):
        """Pocos tokens: x [n, D] fp32, top [n, t] -> [n * t, D], la salida de cada experto sin ponderar."""
        n, t = top.shape
        dirs, bits, cual = self.dirs, self.bits, top
        if self.huecos:
            v = lambda n, tipo: torch.empty(n, dtype=tipo, device="cuda")
            dirs, bits, copia, cual = v((t, 8), torch.long), v(t, torch.int32), v((t, 2), torch.long), torch.arange(t, device="cuda")
            _lanzar(self.decidir, (1, 1, 1), [top, t, self.bits, self.base, self.hueco, self.lim, self.rel_g, self.donde, self.quien, self.edad, self.reloj,
                                              dirs, bits, copia], 32)
            _lanzar(self.traer, (TRAER, t, 1), [copia, bits, self.tam])
        a = torch.empty(n * t, I, device="cuda")
        y = torch.empty(n * t, D, device="cuda")
        _lanzar(self.up, (self.bloques, n * t, 1), [dirs, bits, cual, x, a, t, *self.extra], self.hilos)
        _lanzar(self.dn, (self.bloques, n * t, 1), [dirs, bits, cual, a, y, t, *self.extra], self.hilos)
        return y

    def __call__(self, x, top, pesos):
        """x [N, D], top [N, t] int64, pesos [N, t] -> [N, D] fp32."""
        n, t = top.shape
        x, top = x.float().contiguous(), top.contiguous()
        if n >= DENSO_DESDE:
            return self._por_trozo(x, top, pesos)
        if self.huecos and n > 1:
            return torch.cat([self(x[i:i + 1], top[i:i + 1], pesos[i:i + 1]) for i in range(n)])
        return (self.crudo(x, top).view(n, t, D) * pesos.float()[..., None]).sum(1)


class Atencion1:
    """Atencion de un token: q [32, 128], kv [2, 2, n, 128] fp32, pos [1] -> [32, 128]. Solo recorre la cache hasta pos."""

    def __init__(self, bloques=35):
        f = _F.with_name("atencion.cuh")
        self.k1, self.k2, self.B = _k("atencion_1", f), _k("atencion_2", f), bloques

    def __call__(self, q, kv, pos):
        assert kv.dtype == torch.float32 and kv.is_contiguous() and pos.dtype == torch.int64
        q = q.float().contiguous()
        par, y = torch.empty(2 * self.B * 16 * 130, device="cuda"), torch.empty(32, 128, device="cuda")
        _lanzar(self.k1, (self.B, 2, 1), [q, kv[0], kv[1], pos, par, kv.shape[2]])
        _lanzar(self.k2, (16, 2, 1), [par, y, self.B], 128)
        return y


class Paso:
    """Los kernels de paso.cuh (escritura de un token)."""

    def __init__(self):
        f = (_F, _F.with_name("paso.cuh"))
        self.k = {n: _k(n, *f) for n in ("sumar_y_norma", "mamba_conv", "mamba_ssm", "mamba_norma", "router_p", "router_elige", "moe_suma", "lineal6r_3712")}

    def norma(self, h, d, w, eps):
        """h += d en el sitio; devuelve h / rms(h) * w."""
        x = torch.empty_like(h)
        _lanzar(self.k["sumar_y_norma"], (1, 1, 1), [h, d, w, x, h.numel(), ctypes.c_float(eps)])
        return x

    def mamba(self, m, x, eps):
        e = m.ent(x)[0]
        hbc, y = torch.empty(6144, device="cuda"), torch.empty(1, 4096, device="cuda")
        _lanzar(self.k["mamba_conv"], (24, 1, 1), [e[4096:], m.conv, m.cw, m.cb, hbc, 6144])
        _lanzar(self.k["mamba_ssm"], (8, 64, 1), [hbc, e, e[10240:], m.dtb, m.A, m.D, m.S, y])
        _lanzar(self.k["mamba_norma"], (8, 1, 1), [y, m.nw, ctypes.c_float(eps)])
        return m.sal(y)[0]

    def moe(self, m, x):
        p, top, w, out = torch.empty(128, device="cuda"), torch.empty(1, 6, dtype=torch.long, device="cuda"), torch.empty(6, device="cuda"), torch.empty(D, device="cuda")
        _lanzar(self.k["router_p"], (16, 1, 1), [x, m.r, p, D])
        _lanzar(self.k["router_elige"], (1, 1, 1), [p, m.sesgo, top, w, 6, ctypes.c_float(2.5)], 128)
        y, a, com = m.ex.crudo(x, top), m.up(x), torch.empty(D, device="cuda")
        _lanzar(self.k["lineal6r_3712"], (m.dn.bloques, 1, 1), [*(m.dn.c[k] for k in ("packed", "centers", "gravity", "sub")), a, com, D])
        _lanzar(self.k["moe_suma"], (11, 1, 1), [y, w, com, out, 6, D])
        return out


def juntar_luts(tablas):
    """{2: (256, 2), 3: (4096, 2), 4: (4096, 2)} -> (int32 con x e y en bf16, enteros de -127 a 127; escalas)."""
    v, esc = [], []
    for b in (2, 3, 4):
        t = tablas[b].float().cpu()
        e = float(t.abs().max() / 127)
        q = (t / e).round().clamp(-127, 127).to(torch.bfloat16).contiguous()
        v.append(q.flip(1).contiguous().view(torch.int32)[:, 0])                # little endian: la mitad baja va primero (y, x)
        esc.append(e)
    return torch.cat(v), torch.tensor(esc)


class FilasRam:
    """Tabla [N, ancho] uint8 en RAM fijada; tabla(ids) trae esas filas a la tarjeta por PCIe (sirve dentro de un CUDA Graph)."""

    def __init__(self, tabla):
        self.n, a = tabla.shape
        self.ancho = -(-a // 16) * 16
        assert self.ancho <= 4096
        self.ram = _fijada(self.n * self.ancho)
        self.ram.view(self.n, self.ancho)[:, :a] = tabla
        self.base, self.k = torch.tensor([self.ram.data_ptr()], device="cuda"), _k("filas_ram", _F, _F.with_name("gemv_enrejado.cuh"))

    def __call__(self, ids):
        out = torch.empty(len(ids), self.ancho, dtype=torch.uint8, device="cuda")
        _lanzar(self.k, (len(ids), 1, 1), [self.base, ids.contiguous(), out, self.ancho])
        return out


def vaciar():
    """Suelta la memoria de trabajo comun (al descargar el modelo)."""
    _MESA.clear(), _RAM.clear()
