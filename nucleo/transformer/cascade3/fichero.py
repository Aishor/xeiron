# SPDX-License-Identifier: GPL-3.0-only
"""Tensores de Cascade-3 dentro del .xeiron. Los expertos de una capa van seguidos en el fichero: se leen de una vez y se quedan en la tarjeta tal
cual, con las direcciones que da el indice."""
import base64

import torch

from nucleo.common.reader import XeironReader

PATRON = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
MOTOR = "cascade3"                       # arch.motor del indice
N_EXP = 128
FP32 = ".bits_fp32"                      # sufijo de un tensor fp32 guardado como pares bf16 con los mismos bits: [..., 2]


class Fichero:
    def __init__(self, ruta):
        self.r = XeironReader(str(ruta), verify_sha256=False)
        self.ent = self.r._toc["entries"]
        if self.r.arch_metadata.get("motor") != MOTOR:
            self.r.close()
            raise ValueError(f"{ruta} no es un .xeiron de Cascade-3")

    def cerrar(self):
        self.r.close()

    def tensor(self, clave):
        if clave + FP32 in self.ent:
            t = self.r.load_tensor_raw(clave + FP32)
            return t.contiguous().view(torch.float32).view(t.shape[:-1])
        return self.r.load_tensor_raw(clave)

    def sueltos(self, pre):
        """{nombre sin prefijo: tensor} de lo guardado sin cuantizar"""
        c = [k for k, e in self.ent.items() if k.startswith(pre) and e["quant_fmt"] == "passthrough"]
        return {k[len(pre):].removesuffix(FP32): self.tensor(k.removesuffix(FP32)) for k in c}

    def seis_bits(self, pre, solo=None):
        """Capas a 6 bits (menos los expertos). Con `solo`, {solo: campos} de esa entrada; si no, {"capa.campo": tensor} de todas las del prefijo."""
        def campos(k):
            assert self.ent[k]["quant_fmt"] == "clifford_polar_w6_sub8" and self.ent[k]["disposicion"] == "fila", k
            t = self.r.load_clifford_tensors(k, "cpu")
            return {"packed": t["packed_bytes"].view(self.ent[k]["shape"][0], -1), "centers": t["centers"], "gravity": t["gravity"], "sub": t["sub_scales"]}
        if solo:
            return {solo: campos(f"{pre}.{solo}")}
        return {f"{k[len(pre):].removesuffix('.weight')}.{c}": v for k, e in self.ent.items()
                if k.startswith(pre) and e["quant_fmt"] == "clifford_polar_w6_sub8" for c, v in campos(k).items()}

    def expertos(self, i):
        """{"datos": bytes seguidos de la capa, "desp": [128, 8] donde empieza cada campo (up y down: packed, centers, gravity, sub), "bits": [128]}"""
        ent = [[self.ent[f"backbone.layers.{i}.mixer.experts.{e}.{lado}_proj.weight"] for lado in ("up", "down")] for e in range(N_EXP)]
        plano = [x for p in ent for x in p]
        ini, fin = min(x["offset"] for x in plano), max(x["offset"] + x["length"] for x in plano)
        assert fin - ini < sum(x["length"] + 4096 for x in plano), "los expertos de la capa no van seguidos"
        desp = torch.zeros(N_EXP, 8, dtype=torch.long)
        for e, par in enumerate(ent):
            for z, x in enumerate(par):
                assert x["disposicion"] == "fila" and x["len_centers"] == 0 and "_enr" in x["quant_fmt"] and x["bits"] == par[0]["bits"]
                a = x["offset"] - ini                                   # en el fichero: packed | sub | gravity
                desp[e, 4 * z], desp[e, 4 * z + 3], desp[e, 4 * z + 2] = a, a + x["len_packed"], a + x["len_packed"] + x["len_radii"]
        datos = torch.empty(fin - ini, dtype=torch.uint8)
        self.r._file.seek(self.r._data_base_offset + ini)
        assert self.r._file.readinto(memoryview(datos.numpy())) == fin - ini, "fichero cortado"
        return {"datos": datos, "desp": desp, "bits": torch.tensor([p[0]["bits"] for p in ent], dtype=torch.int32)}

    def luts(self):
        """(int32 [256 + 4096 + 4096] con x e y en bf16, escalas [3]) de los niveles de 2, 3 y 4 bits"""
        v, esc = [], []
        for b, L in ((2, 8), (3, 12), (4, 12)):
            t = self.r._toc["enrejado"][str(b)]
            p = torch.frombuffer(bytearray(base64.b64decode(t["puntos_int8_base64"])), dtype=torch.int8).view(-1, 2)
            if t["L"] != L or len(p) != 1 << L:
                raise ValueError(f"tabla del enrejado de {b} bits: se esperaba L={L}")
            v.append(p.to(torch.bfloat16).flip(1).contiguous().view(torch.int32)[:, 0])      # little endian: la mitad baja va primero (y, x)
            esc.append(float(t["escala"]))
        return torch.cat(v), torch.tensor(esc)

    def uso(self):
        """{capa: (tokens que recibio cada experto en la calibracion, bits de cada experto)}"""
        u = self.r.arch_metadata["custom"]["uso_expertos"]
        return {int(i): (t, [self.ent[f"backbone.layers.{i}.mixer.experts.{e}.up_proj.weight"]["bits"] for e in range(N_EXP)]) for i, t in u.items()}
