<a href="../README.md">← README</a> · [English](#english) · [Español](#espanol)

<a id="english"></a>

# Installation report

A short text saying how installing or using XEIRON went on your computer: what worked, what failed and what fixed it. It is optional. An AI assistant that follows [AGENTS.md](../AGENTS.md) may offer it once when it finishes; you can also write it yourself:

```bat
.venv\Scripts\python scripts\install-report\install_report.py --task install --result ok
```

If `.venv` was not created, any Python 3.8 or later works. `--help` lists the options.

## What it contains

| Collected by the script | Written by you or your assistant |
|---|---|
| graphics cards, VRAM and driver | task and result |
| operating system and version | model and variant |
| versions of Python, PyTorch, Triton, Transformers and Diffusers in `.venv` | step that failed, error and fix |
| XEIRON version and commit, and whether tracked files were changed | speed and VRAM you measured, notes |

With `--measure http://127.0.0.1:8080` it also asks your local server for one short answer and notes its speed, the time to the first token and the VRAM in use on the card, other programs included. It is only a guide: to compare cards, use the **Benchmark** in the panel.

The script does not read conversations, prompts or images. In what is written by hand it replaces paths, your user and computer names, e-mails, IP addresses and keys. It cannot recognise everything, so **read the report before sharing it**.

## Where it goes

Nowhere, unless you send it. The script saves it in `logs/install-reports/`, which is not in git, and prints a link to a pre-filled GitHub issue. If you open the link, GitHub receives the text; if you submit the issue, it is **public** and carries your GitHub account name.

## Turn it off

Tell your assistant that you do not want reports, or define `XEIRON_AGENT_REPORT=0` (for example, `setx XEIRON_AGENT_REPORT 0`). It is an instruction in AGENTS.md: it depends on the assistant following it.

---

<a id="espanol"></a>

# Informe de instalación

Un texto corto que cuenta cómo ha ido instalar o usar XEIRON en tu ordenador: qué funcionó, qué falló y qué lo arregló. Es opcional. Un asistente de IA que siga [AGENTS.md](../AGENTS.md) puede ofrecértelo una vez al terminar; también puedes escribirlo tú:

```bat
.venv\Scripts\python scripts\install-report\install_report.py --task install --result ok
```

Si no se llegó a crear `.venv`, sirve cualquier Python 3.8 o posterior. `--help` muestra las opciones.

## Qué contiene

| Lo recoge el script | Lo escribís tú o tu asistente |
|---|---|
| tarjetas gráficas, VRAM y controlador | tarea y resultado |
| sistema operativo y versión | modelo y variante |
| versiones de Python, PyTorch, Triton, Transformers y Diffusers en `.venv` | paso que falló, error y arreglo |
| versión y commit de XEIRON, y si hay ficheros del repositorio cambiados | velocidad y VRAM que hayas medido, notas |

Con `--measure http://127.0.0.1:8080` pide además una respuesta corta a tu servidor local y anota su velocidad, el tiempo hasta el primer token y la VRAM en uso en la tarjeta, contando otros programas. Es solo orientativo: para comparar tarjetas, usa el **Benchmark** del panel.

El script no lee conversaciones, prompts ni imágenes. En lo que se escribe a mano sustituye las rutas, tu nombre de usuario y el del equipo, los correos, las direcciones IP y las claves. No puede reconocerlo todo, así que **lee el informe antes de compartirlo**.

## Adónde va

A ningún sitio, salvo que lo envíes tú. El script lo guarda en `logs/install-reports/`, que no está en git, y muestra un enlace a un issue de GitHub ya relleno. Si abres el enlace, GitHub recibe el texto; si envías el issue, es **público** y lleva el nombre de tu cuenta de GitHub.

## Desactivarlo

Dile a tu asistente que no quieres informes o define `XEIRON_AGENT_REPORT=0` (por ejemplo, `setx XEIRON_AGENT_REPORT 0`). Es una instrucción de AGENTS.md: depende de que el asistente la siga.
