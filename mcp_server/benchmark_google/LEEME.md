# Hoja de Google para los reportes del benchmark

Solo la monta quien recibe los reportes. Los usuarios no tienen que hacer nada de esto.

1. Con la cuenta de Google de XEIRON, crea una hoja de cálculo nueva. Déjala privada.
2. En la hoja: **Extensiones → Apps Script**. Borra lo que haya y pega `Codigo.gs`. Guarda.
3. **Implementar → Nueva implementación → Aplicación web**. Ejecutar como: **Yo**. Quién tiene acceso: **Cualquier usuario**.
4. Google pedirá permiso para esa hoja: acéptalo. Copia la dirección que termina en `/exec`.
5. Ponla en `mcp_server/config.json`, en `PANEL_BENCHMARK_URL`, y reinicia el panel.

Al abrir la dirección en el navegador debe salir `{"ok":true,"servicio":"xeiron-benchmark"}`.

- Las pestañas «Reportes 2» y «Pruebas 2» se crean solas con el primer envío. «Reportes» y «Pruebas», si existen, son de la primera
  versión de la prueba y ya no reciben nada: sus medidas no se pueden comparar con las nuevas.
- Las dos pestañas empiezan por «recibido», «nombre» e «id», iguales en todas las filas de un mismo envío. Quien no pone nombre sale
  como «(sin nombre)»; en ese caso, guíate por la fecha o el «id».
- Si cambias el script: **Implementar → Gestionar implementaciones → Editar → Nueva versión**. Así se conserva la dirección.
- La dirección es pública y cualquiera puede mandar datos inventados. Revisa los resultados antes de publicarlos.
- Para dejar de recibir, archiva la implementación.
