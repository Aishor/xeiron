# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Parte de XEIRON. Software libre bajo GNU GPL v3, sin ninguna garantía (ver LICENSE).
# Licencia comercial: xeiron.forge@gmail.com

# nucleo/transformer/server/main.py
# -*- coding: utf-8 -*-
"""
XEIRON Server — Punto de entrada principal.

Servidor unificado de inferencia local que expone modelos .xeiron a través de:
  - API compatible OpenAI  (/v1/*)
  - API compatible Ollama  (/api/*)
  - API nativa XEIRON       (/xeiron/*)
  - WebSocket              (/ws/chat)

Uso:
  python -m nucleo.transformer.server.main
  python -m nucleo.transformer.server.main --port 8080 --auto-load qwen3-4b-vbr-4b

Variables de entorno (alternativa a argumentos CLI):
  XEIRON_PORT=8080
  XEIRON_HOST=127.0.0.1                (defecto: solo este equipo; 0.0.0.0 abre el servidor a la red)
  XEIRON_API_KEY=mi-clave-secreta      (obligatoria si lo abres a la red)
  XEIRON_MAX_VRAM_GB=15.0
  XEIRON_AUTO_LOAD=qwen3-4b-vbr-4b
  XEIRON_REGISTRO=logs/servidor        (registro de peticiones; "off" lo apaga)
"""
from __future__ import annotations

import os
import sys
import time
import asyncio
import argparse
import datetime
import hmac
from pathlib import Path
from typing import Optional

# Asegurar que la raíz del proyecto está en sys.path
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nucleo.transformer.server import __version__
# UTF-8 en Windows (ROL §4: UTF-8 en consola)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from nucleo.red import host_admitido, origen_admitido
from nucleo.transformer.server.config import ServerConfig
from nucleo.transformer.server.telemetry import TelemetryMonitor
from nucleo.transformer.server.registro import RegistroPeticiones
from nucleo.transformer.server.model_manager import ModelManager
from nucleo.transformer.server.inference_queue import InferenceQueue
from nucleo.transformer.server.inactividad import vigilar
from nucleo.transformer.server import api_openai, api_ollama, api_xeiron, api_websocket


# ═══════════════════════════════════════════════════════════════════════
# BANNER (Protocolo Anti-Freeze, ROL §4: información al arranque)
# ═══════════════════════════════════════════════════════════════════════

_BANNER = r"""
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║            ██╗  ██╗███████╗██╗██████╗  ██████╗ ███╗   ██╗            ║
║            ╚██╗██╔╝██╔════╝██║██╔══██╗██╔═══██╗████╗  ██║            ║
║             ╚███╔╝ █████╗  ██║██████╔╝██║   ██║██╔██╗ ██║            ║
║             ██╔██╗ ██╔══╝  ██║██╔══██╗██║   ██║██║╚██╗██║            ║
║            ██╔╝ ██╗███████╗██║██║  ██║╚██████╔╝██║ ╚████║            ║
║            ╚═╝  ╚═╝╚══════╝╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝            ║
║                                                                      ║
║          XEIRON SERVER — Motor de Inferencia Local                   ║
║          Síntesis Bajo Demanda · CEQ v11                 ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""


from contextlib import asynccontextmanager

def create_app(config: ServerConfig) -> FastAPI:
    """Construye y configura la aplicación FastAPI."""

    # ── Inicializar componentes del servidor ──
    # Registro en disco (una linea por peticion, sin textos). XEIRON_REGISTRO=<carpeta> lo cambia; =off lo apaga.
    carpeta = os.environ.get("XEIRON_REGISTRO", str(_ROOT / "logs" / "servidor"))
    registro = None if carpeta.lower() in ("", "off", "0", "no") else RegistroPeticiones(carpeta)
    telemetry = TelemetryMonitor(registro=registro)
    manager = ModelManager(config, telemetry)
    queue = InferenceQueue(manager, telemetry)

    # ── Inyectar dependencias en los routers ──
    api_openai.init(manager, queue)
    api_ollama.init(manager, queue)
    api_xeiron.init(manager, queue, telemetry)
    api_websocket.init(manager, queue, telemetry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup
        if config.auto_load_model and config.auto_load_model.lower() != "ninguno":      # «ninguno»: encendido sin modelo
            model_id = config.auto_load_model
            if manager.get_model_info(model_id):
                print(f"\n[*] Auto-cargando modelo: {model_id}")
                try:
                    await manager.load_model(model_id)
                except Exception as e:
                    print(f"[!] Error en auto-carga: {e}")
            else:
                print(f"[!] Modelo para auto-carga no encontrado: {model_id}")
        tarea = None
        if config.descarga_min > 0:
            tarea = asyncio.create_task(vigilar(manager, queue, config.descarga_min))
        yield
        # Shutdown
        print("[*] Apagando servidor XEIRON...")
        if tarea is not None:
            tarea.cancel()
            try:
                await tarea
            except asyncio.CancelledError:
                pass
        for mid in list(manager.loaded.keys()):
            await manager.unload_model(mid)
        telemetry.shutdown()
        print("[OK] Servidor XEIRON detenido.")

    app = FastAPI(
        title="XEIRON Server",
        description="Servidor unificado de inferencia local para modelos .xeiron",
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS restringido a loopback local (127.0.0.1 / localhost) ──
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[],
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    # ── Sin clave: ni dominios ajenos en Host (DNS rebinding) ni órdenes de otra web ──
    # CORS no frena un POST "simple" (sin preflight): la petición llega aunque la web no pueda leer la respuesta.
    if not config.api_key:
        @app.middleware("http")
        async def host_middleware(request: Request, call_next):
            if not host_admitido(request.headers.get("host")):
                return JSONResponse(status_code=403,
                                    content={"detail": "Host no admitido (decláralo en XEIRON_HOSTS o usa XEIRON_API_KEY)"})
            if request.method not in ("GET", "HEAD", "OPTIONS") and not origen_admitido(
                    request.headers.get("origin"), request.headers.get("host")):
                return JSONResponse(status_code=403, content={"detail": "Origin no admitido"})
            return await call_next(request)

    # ── Middleware de autenticación (si XEIRON_API_KEY está definida) ──
    if config.api_key:
        @app.middleware("http")
        async def auth_middleware(request: Request, call_next):
            # Rutas exentas: docs, health, favicon
            path = request.url.path
            if path in ("/docs", "/redoc", "/openapi.json", "/health", "/favicon.ico"):
                return await call_next(request)
            # WebSocket no pasa por este middleware: lo valida api_websocket.clave_valida
            if path.startswith("/ws/"):
                return await call_next(request)

            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not hmac.compare_digest(
                    auth[7:].encode("utf-8"), config.api_key.encode("utf-8")):
                return JSONResponse(status_code=401, content={"detail": "API key inválida"})
            return await call_next(request)

    # ── Registrar routers ──
    app.include_router(api_openai.router)
    app.include_router(api_ollama.router)
    app.include_router(api_xeiron.router)
    app.include_router(api_websocket.router)

    # ── Endpoints de salud ──
    @app.get("/health")
    async def health():
        gpu = telemetry.gpu_info()
        return {
            "status": "ok",
            "server": "xeiron",
            "version": __version__,
            "gpu": gpu.name,
            "vram_free_mb": round(gpu.vram_free_mb, 1),
            "models_loaded": manager.loaded_model_ids(),
            "models_available": len(manager.registry),
        }

    # Guardar referencias para acceso externo
    app.state.manager = manager
    app.state.queue = queue
    app.state.telemetry = telemetry
    app.state.config = config

    return app


def main():
    """Punto de entrada CLI."""
    parser = argparse.ArgumentParser(
        description="XEIRON Server — Motor de Inferencia Local",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python -m nucleo.transformer.server.main
  python -m nucleo.transformer.server.main --port 8080 --auto-load qwen3-4b-vbr-4b
  python -m nucleo.transformer.server.main --api-key mi-clave-secreta
        """,
    )
    parser.add_argument("--host", type=str, default=None, help="Host (default: 127.0.0.1, solo este equipo; 0.0.0.0 lo abre a la red: define también la API key)")
    parser.add_argument("--port", type=int, default=None, help="Puerto (default: 8080)")
    parser.add_argument("--models-dir", type=str, default=None, help="Directorio de modelos .xeiron")
    parser.add_argument("--api-key", type=str, default=None, help="API key (Bearer token)")
    parser.add_argument("--auto-load", type=str, default=None, help="Modelo a cargar al arranque")
    parser.add_argument("--max-vram-gb", type=float, default=None, help="VRAM máxima (GB)")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Longitud máxima de secuencia")
    parser.add_argument("--variant", choices=["normal", "mtp", "kv4", "mtp-kv4", "dflash"], default=None,
                        help="Decodificación: normal | mtp (especulativa) | kv4 (KV a 4 bits, ~4x contexto) | mtp-kv4. "
                             "MTP/KV4 solo Qwen3.8-27B (en otros modelos degrada a normal)")
    parser.add_argument("--ctx", type=int, default=None,
                        help="Contexto total (prompt + generación) reservado en la cache (defecto: 65536 con kv4, si no --max-seq-len)")
    parser.add_argument("--mtp-k", default=None, help="Borradores MTP por ciclo: 0..3 o auto (defecto 2)")
    parser.add_argument("--mtp-bits", default=None, choices=["bf16", "8", "6", "5", "4"], help="Formato de la capa MTP")
    parser.add_argument("--vision", default=None, choices=["off", "demanda", "residente"],
                        help="Entrada de imágenes, si el .xeiron lleva la visión integrada: off | demanda (pesos en RAM, suben a la GPU "
                             "solo para codificar) | residente (siempre en la GPU)")
    parser.add_argument("--vision-max-px", type=int, default=None, help="Área máxima de cada imagen en píxeles (defecto 1048576 = 1024 tokens)")
    parser.add_argument("--no-prefix-cache", action="store_true",
                        help="Desactiva la reutilización del prefijo del prompt entre peticiones (solo kv4)")
    parser.add_argument("--no-gemm-int8", action="store_true",
                        help="Apaga el GEMM int8 del prefill (XEIRON_GEMM_INT8=0): vuelve a la ruta bf16")
    parser.add_argument("--thinking", action="store_true", help="Activa el razonamiento <think> de Qwen3 (apagado por defecto)")
    parser.add_argument("--no-panel", action="store_true", help="No levantar el panel web ni abrir el navegador")
    args = parser.parse_args()

    # Construir configuración (CLI > env > defaults)
    config = ServerConfig.from_env()
    if args.host:
        config.host = args.host
    if args.port:
        config.port = args.port
    if args.models_dir:
        config.models_dir = Path(args.models_dir)
    if args.api_key:
        config.api_key = args.api_key
    if args.auto_load:
        config.auto_load_model = args.auto_load
    if args.max_vram_gb:
        config.max_vram_gb = args.max_vram_gb
    if args.max_seq_len:
        config.max_seq_len = args.max_seq_len
    if args.variant:
        config.variante = args.variant
        os.environ["XEIRON_VARIANT"] = args.variant      # pedido a proposito: "normal" no se confunde con el valor de fabrica
    if args.ctx:
        config.ctx = args.ctx
    if args.mtp_k is not None:
        config.mtp_k = str(args.mtp_k)
    if args.mtp_bits:
        config.mtp_bits = args.mtp_bits
    if args.vision:
        config.vision = args.vision
        os.environ["XEIRON_VISION"] = args.vision
    if args.vision_max_px:
        config.vision_max_px = args.vision_max_px
    if args.thinking:
        config.thinking = True
    if args.no_prefix_cache:
        config.prefix_cache = False
    if args.no_gemm_int8:
        config.gemm_int8 = False
    config.__post_init__()      # revalida la variante y fija XEIRON_GEMM_INT8 tras aplicar el CLI

    # Banner (ROL §4: verbose obligatorio)
    print(_BANNER)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"  Fecha/hora    : {timestamp}")
    print(f"  Host          : {config.host}:{config.port}")
    print(f"  Modelos       : {config.models_dir}")
    print(f"  VRAM máx.     : {config.max_vram_gb:.1f} GB")
    print(f"  Seq. máx.     : {config.max_seq_len}")
    print(f"  Variante      : {config.variante}" + (f" | ctx {config.ctx}" if config.ctx else "") + (f" | MTP K={config.mtp_k}" if config.usa_mtp else ""))
    print(f"  Visión        : {config.vision}" + (f" (hasta {config.vision_max_px} px por imagen)" if config.vision != "off" else ""))
    print(f"  GEMM int8     : {'activo en el prefill (>16 tokens)' if config.gemm_int8 else 'apagado (--no-gemm-int8 / XEIRON_GEMM_INT8=0)'}")
    print(f"  Caché prefijo : {'activa (solo kv4)' if config.prefix_cache else 'desactivada'}")
    print(f"  Razonamiento  : {'activado' if config.thinking else 'apagado (--thinking para activarlo)'}")
    print(f"  Auth          : {'API Key configurada' if config.api_key else 'Sin autenticación (uso local)'}")
    print(f"  Auto-load     : {config.auto_load_model or 'Ninguno'}")
    print()

    # Política de event loop para Windows (ROL: compatibilidad Windows con selectores de subprocesos si aplica)
    if sys.platform == "win32" and sys.version_info < (3, 12):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    # Un segundo servidor cargaria el modelo entero (1-2 min de GPU compartida, ambos lentisimos) y solo fallaria al
    # enlazar el puerto DESPUES: se comprueba antes de cargar nada.
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sonda:
        sonda.settimeout(1.0)
        if sonda.connect_ex(("127.0.0.1" if config.host in ("0.0.0.0", "") else config.host, config.port)) == 0:
            print(f"[ERROR] Ya hay un servidor escuchando en {config.host}:{config.port}. "
                  f"Cierralo antes de arrancar otro (dos cargas del modelo a la vez se bloquean mutuamente).")
            sys.exit(1)

    app = create_app(config)
    # Arrancar con uvicorn
    import uvicorn
    print(f"[*] Arrancando servidor en http://{config.host}:{config.port}")
    print(f"    OpenAI API : http://localhost:{config.port}/v1/chat/completions")
    print(f"    Ollama API : http://localhost:{config.port}/api/chat")
    print(f"    XEIRON API  : http://localhost:{config.port}/xeiron/models")
    print(f"    WebSocket  : ws://localhost:{config.port}/ws/chat")
    print(f"    Docs       : http://localhost:{config.port}/docs")
    print()

    # Log de arranque a disco (ROL §4: doble salida Tee)
    log_path = config.log_dir / f"xeiron_server_{datetime.datetime.now().strftime('%y%m%d_%H%M')}.txt"
    print(f"[*] Log de sesión: {log_path}")

    # Panel web: se levanta con el servidor y abre el navegador (configurable; nunca impide arrancar)
    if not args.no_panel:
        try:
            from mcp_server.panel_auto import levantar_si_procede
            print(f"[*] {levantar_si_procede(config.host, config.port)}")
        except Exception as e:
            print(f"[!] No se pudo levantar el panel: {e}")

    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
