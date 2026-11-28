# Control visual de piezas mecanizadas

El sistema captura una vista con iluminación difusa y rasante y segmenta rebaba, chatter y rayadura. La U-Net propia tiene cuatro etapas de encoder y decoder, conexiones skip, convolución transpuesta, cuello de 256 canales con Dropout2d(0,2) e inicialización He. Produce tres logits independientes. Las variantes con ambas luces tienen 1.942.467 parámetros en base 16 y 486.499 en base 8.

## Instalación en Windows

Desde esta carpeta, con Python 3.11 o 3.12:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

La detección de CUDA es dinámica. Para la RTX 4070, usa una distribución CUDA de PyTorch compatible con el controlador instalado y verifica con `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. La distribución CPU también permite ejecutar el pipeline.

## Estación de adquisición

La webcam USB y el Arduino Uno se conectan a la PC por USB. El Arduino controla las entradas del módulo de dos relés y los LED indicadores con sus resistencias. Una fuente externa de 12 V DC dimensionada para las barras alimenta las dos luces a través de los contactos de los relés. Los pines Arduino no alimentan las barras.

| Salida | Pin predeterminado |
|---|---|
| Relé difuso | D5 |
| Relé rasante | D9 |
| LED verde | D6 |
| LED rojo | D7 |

Abre `arduino/control_calidad/control_calidad.ino` desde Arduino IDE. Antes de conectar las barras, confirma la polaridad y el apagado durante arranque y reinicio. Usa contactos normalmente abiertos y una polarización de las entradas de relé compatible con el módulo para mantenerlas inactivas durante el arranque de la placa. Ajusta las definiciones `QC_DIFUSA`, `QC_RASANTE`, `QC_VERDE`, `QC_ROJO`, `QC_RELAY_ON` y `QC_BAUD` en el sketch o con flags de compilación. El valor predeterminado es activo en LOW y 115200 baudios.

```powershell
python -m serial.tools.list_ports
python -m src.gui --root data --baud 115200
python -m src.capture data P01 v01 --port COM_REAL --baud 115200 --camera 0 --settle 0.6
```

Ambos entry points aceptan `--camera-settings RUTA.json`. Configura resolución con `width` y `height`. Para fijar enfoque y exposición, proporciona los valores de `autofocus`, `focus`, `auto_exposure` y `exposure` que acepte el controlador. También se admiten `gain`, `auto_wb` y `white_balance`. Verifica el efecto en cámara y consulta `estacion.log` y `ajustes_no_verificados` en los metadatos si el controlador no acepta un ajuste o no se solicitó un bloqueo.

Mantén fija la pieza y la cámara durante cada par. Python ordena cada iluminación, espera la confirmación y consume cuadros durante la estabilización. Confirma el estado lógico antes de pasar a la siguiente luz. Las luces se apagan antes de guardar los PNG y un JSON con resolución, propiedades, tiempos UTC y huellas SHA-256.

## Contrato de datos

Guarda `data/raw/ID_PIEZA/ID_VISTA_diffuse.png` y `ID_VISTA_raking.png`. La captura añade `ID_VISTA.json`. Guarda las tres máscaras PNG monocanal de 8 bits en `data/masks/ID_PIEZA/`, con sufijos `_rebaba.png`, `_chatter.png` y `_rayadura.png`. Usa fondo 0 y defecto 1 o 255. Las máscaras pueden solaparse y deben coincidir en dimensiones con el par. Una máscara vacía requiere revisión de esa clase.

Inventaría los defectos y congela el archivo real `data/splits.json` con listas `train`, `val` y `test` de piezas disjuntas. La referencia inicial es 6/2/2. Conserva la partición después de evaluar test y busca cobertura de las tres clases y piezas sanas en las particiones.

```powershell
python -m src.dataset data --quality
python -m src.annotations data P01 v01 reports/revision-vista
```

La auditoría informa vistas por clase, píxeles positivos y piezas sin defectos anotados. La nitidez Laplaciana, los porcentajes de sombras y saturación y la correlación de fase son ayudas para revisar las dos fotografías. La diferencia de iluminación puede reducir la confianza de la estimación de traslación. Revisa alineación y exposición antes de aceptar una captura.

## Entrenamiento, evaluación y gráficas

```powershell
python -m src.train data runs/sanity --sanity ID_PIEZA/ID_VISTA
python -m src.train data runs/both --mode both --augment full --dilate-scratch 3 --workers 0
python -m src.eval data runs/both/best.pt runs/both/calibration.json
New-Item -ItemType Directory -Force reports
python -m src.eval data runs/both/best.pt runs/both/calibration.json --test reports/both-test.json --gallery reports/galeria
python -m src.classical_baseline data reports/canny.json --method canny --light raking
python -m src.plot_curves runs/both reports/curvas
.\scripts\run_ablations.ps1 -Data data -Seed 42 -Workers 0
```

Puedes añadir una segunda vista real al sanity check. Revisa pérdida, Dice y superposiciones del ajuste sobre esas mismas vistas. La calibración F2 escoge umbrales y áreas mínimas por clase en validación. Usa test con el protocolo ya congelado. La galería de test guarda TP, FP y FN sobre las dos fotos. La línea base compara bordes con la unión de defectos. Para comparar iluminaciones añade `--comparison` y los tres JSON de test a `src.plot_curves`. El script de ablaciones crea directorios únicos y calibra las tres modalidades antes de que se evalúen en test.

Configuración inicial: AdamW, LR 0,001, weight decay 0,0001, batch 8, hasta 100 épocas, coseno, clipping 1 y paciencia 18 por Dice de validación. En CPU puedes usar `--base 8 --crop 192 --batch 2`. `--norm auto` cambia a GroupNorm cuando el lote es pequeño. `--pos-weight-cap 50` limita el cociente negativos/positivos de entrenamiento. `--smooth 1e-6` estabiliza Soft Dice. La pérdida pondera 0,5 BCEWithLogits y 0,5 Soft Dice.

`--augment {none,photo,full}` controla el aumento de entrenamiento. `full` aplica la misma transformación geométrica a todos los canales y una variación fotométrica moderada por luz. `--dilate-scratch {0,3,5}` dilata únicamente la máscara de rayadura durante entrenamiento, con kernel elíptico en píxeles. El sanity check y los conjuntos val/test usan las máscaras originales y no aplican aumento. `--cache` informa la memoria aproximada antes de cargar el conjunto. Con varios workers Windows puede duplicar la caché. Mide la velocidad y memoria con tu dataset antes de subir `--workers`.

## Inferencia e inspección

```powershell
python -m src.infer runs/both/best.pt runs/both/calibration.json P01 v01 reports/v01 --root data
python -m src.infer runs/both/best.pt runs/both/calibration.json P01 v01 reports/par-nuevo --photos RUTA_DIFUSA.png RUTA_RASANTE.png
```

La CLI guarda tres máscaras, las superposiciones sobre ambas fotos y `resultado.json`. Una ejecución offline no acredita la calidad de una captura para actuar sobre los LED. En la interfaz, pulsá **Conectar**, colocá la pieza y elegí **Capturar y analizar**. El Arduino enciende las luces en secuencia, aplica el tiempo de espera entre tomas y confirma su apagado. La interfaz carga el checkpoint original por defecto y muestra las dos fotos, las predicciones y las superposiciones. Se aplican los perfiles de captura de `configs/perfiles_camara.json` y una espera de 2,5 s por luz. Los ajustes que el controlador no confirma quedan en el registro.

Con el modelo original, cada captura analizada queda en revisión y `AVISO_REVISION` enciende el rojo como aviso. Un rechazo automático también usa el rojo, con estado explícito de rechazo en la interfaz. La aceptación enciende verde solo cuando se inicia con calibración compatible y una lista de vistas de un protocolo de cobertura establecido, por ejemplo con `--calibration RUTA.json --required-views frontal lateral`. El programa guía las vistas y comprueba la calidad de cada par antes de decidir. El watchdog apaga todas las salidas a los cinco segundos sin comunicación.

Se verificó un ciclo real con COM5 y cámara 2, ambos relés en secuencia, dos fotos, inferencia y confirmación serial del aviso rojo. La cámara no confirmó el bloqueo de exposición ni el ajuste de balance de blancos.

Consulta el [registro de decisiones y pruebas](docs/decisiones.md).
