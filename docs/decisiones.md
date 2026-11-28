# Decisiones y verificaciones

Se conservaron la U-Net original y sus conteos. Se aplicaron las instrucciones definitivas sobre el código de `QC_Piezas_mecanizado`. Los PDF académicos citados en AGENTS.md no estaban en la carpeta.

| Subsistema | Estado |
|---|---|
| U-Net, pérdida, geometría y dilatación | IMPLEMENTADO · PROBADO EN ENTORNO con matrices y tensores técnicos |
| Auditoría, lectura de pares, estadísticas, entrenamiento y ablaciones | IMPLEMENTADO · REQUIERE DATOS REALES para validar lectura integral, entrenar y medir rendimiento |
| Inferencia, evaluación, curvas y galerías | IMPLEMENTADO · REQUIERE DATOS REALES, checkpoint principal y calibración para ejecutar y verificar resultados |
| Interfaz de adquisición e inspección | IMPLEMENTADO · PROBADO EN ENTORNO sin pantalla · REQUIERE PRUEBA CON DISPOSITIVO |
| Protocolo serial, señal de calidad y firmware | IMPLEMENTADO · PROBADO EN ENTORNO por contrato y transporte técnico · REQUIERE PRUEBA CON DISPOSITIVO |

## Entrenamiento y separación

La U-Net de referencia conserva los canales, los cuatro niveles, las conexiones skip, ConvTranspose2d, Dropout2d(0,2) e inicialización He. Se confirmaron 1.942.467 y 486.499 parámetros para dos entradas y bases 16 y 8. Cada ablación de una sola luz cambia únicamente el número de canales de entrada de la primera convolución. Se preservó FP32. El peso positivo se calcula sobre las anotaciones originales de train, con tope inicial 50 y valor neutral 1 si falta una clase. El CSV registra métricas y conteos de píxel por clase. La evaluación separa esos conteos de los resultados agregados por vistas y pieza observada.

`full` usa rotación de hasta 5°, zoom 0,9–1,1 y traslación máxima 4 %. Se usa bilineal con borde replicado para fotos y vecino más cercano con relleno exterior cero para máscaras. No hay bordes reflejados, volteos ni giros de 90°. Si una transformación geométrica elimina por completo una clase anotada en el recorte, se conserva su geometría original. Brillo y contraste varían hasta 15 %, con desplazamiento ±0,05 y ruido gaussiano leve. Se omite el desenfoque para preservar detalles. El kernel elíptico de rayadura es de 3 px por defecto. Los aumentos y la dilatación se aplican en memoria durante train. La partición esperada es 6/2/2 por pieza. Una proporción distinta genera advertencia, una pieza repetida detiene la carga y una clase ausente en validación impide calibrar las tres clases.

## Captura e indicadores

La conmutación apaga ambos relés durante 80 ms entre luces. El watchdog actúa tras 5 s sin órdenes válidas. Los pulsos de diagnóstico duran 900 ms y se muestran separados del resultado de inspección. El controlador informa estado lógico y requiere verificación física de contactos y LEDs. La confirmación serial correlaciona órdenes y respuestas. Un error de procesamiento evita la decisión y solicita estado seguro. Si se pierde el enlace, el firmware aplica el watchdog. Tras reinicio las salidas arrancan apagadas.

La GUI habilita decisiones para el modelo de ambas luces y exige dos o más vistas distintas con cobertura declarada por el operario, hash del par y validación visual de cada vista. Los diagnósticos automáticos de exposición y nitidez descartan capturas extremas. El estado posterior a una orden de calidad debe confirmar el indicador esperado con las luces apagadas. Una vista offline produce segmentación para revisión. La validez del resultado depende de las superficies incluidas y del protocolo de captura.

## Verificación ejecutada

- Se amplió `python -m unittest discover -s tests -v` con comprobaciones de BCE + Dice, actualización de pesos, matrices de geometría, dilatación, ficheros corruptos, separación por pieza, calibración, checkpoint de sanity y señalización con transporte doble de prueba. Los tests de lectura e inferencia reales se activan con `QC_REAL_ROOT` y, para inferencia, `QC_CHECKPOINT` y `QC_CALIBRATION`.
- La ejecución final completó 12 pruebas técnicas y saltó las dos que requieren datos y checkpoint reales. Las nueve CLI mostraron su ayuda. Se instanció y cerró PySide6 con el backend offscreen. Se comprobó la sintaxis del script de PowerShell. PyTorch era CPU y CUDA devolvió falso; Matplotlib 3.10.3 cargó con NumPy 2.2.6.
- No se enumeraron puertos seriales. OpenCV no abrió el índice 0 mediante DirectShow. No se cargó el firmware ni se accionaron salidas físicas.
- El firmware actualizado compiló con Arduino CLI para `arduino:avr:uno`, core AVR 1.8.8. Ocupó 3.050 bytes de programa y 384 de memoria global.
- Las fotografías, el entrenamiento, el rendimiento del loader y los resultados académicos siguen pendientes. No se generó dataset sintético ni se publicaron predicciones sin entrenamiento.
