# Verificar un .xeiron

Comprueba que un `.xeiron` descargado está intacto y firmado con la clave oficial. Descarga este verificador solo desde GitHub (https://github.com/Aishor/xeiron), nunca junto a los modelos.

Solo necesita Python 3.8 o posterior y el paquete `cryptography`. No necesita PyTorch ni GPU, no modifica ningún fichero y no se conecta a la red.

```
python -I verify_xeiron.py <carpeta o fichero .xeiron>
```

En Windows también se puede arrastrar la carpeta sobre `verify_xeiron.bat`. En Linux: `sh verify_xeiron.sh <carpeta>`.

Comprueba la cabecera, el índice, la firma Ed25519, todos los pesos y el nombre del fichero. Muestra la ficha del modelo y guarda `verification_report.txt` (el informe no va firmado).

Clave pública oficial de xeiron:

```
eea050f4701fc3b210aecaa292414d1ae1cb8208c4a21ac0086208cdc120b948
```

Al cargar un modelo, XEIRON muestra además un aviso sobre la firma. Ese aviso solo revisa el índice firmado, no relee los pesos y nunca bloquea la carga. La comprobación completa es la de este verificador.

Una firma válida demuestra origen e integridad; no mide la calidad de imagen.
