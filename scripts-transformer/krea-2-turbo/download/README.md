# download

`DL-Krea-2-Turbo.bat` (Windows) y `DL-Krea-2-Turbo.sh` (Linux) descargan el repositorio completo [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) en `models/Krea-2-Turbo/` (unos 62 GB). Si la descarga se corta, vuelve a ejecutarlos.

Es un repositorio de acceso restringido. Antes, acepta su licencia en https://huggingface.co/krea/Krea-2-Turbo e inicia sesión una vez con `.venv\Scripts\hf.exe auth login` (en Linux, `.venv-linux/bin/hf auth login`).

No descargan los `.xeiron`. Los pesos mantienen la licencia de su repositorio.

De los 62 GB, `turbo.safetensors` (unos 26 GB) es un fichero suelto aparte de la carpeta `transformer/`, que es la que usan estos scripts. Para saltarlo: `DL-Krea-2-Turbo.bat --exclude turbo.safetensors`.
