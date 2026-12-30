# Pronóstico de demanda eléctrica

Modelo de series de tiempo que predice la demanda eléctrica de Victoria, Australia, hora por hora y con 24 horas de anticipación. Entrega un valor esperado y un intervalo de predicción.

**Herramientas:** Python, pandas, scikit-learn, LightGBM, skforecast, Optuna y SHAP.

## Resultados

Diciembre de 2014 completo. Cada día a medianoche, hora de Melbourne, se predicen las 24 horas siguientes, y el modelo se vuelve a entrenar a diario:

| Método | Error medio (MAPE) | Error medio (MAE) |
|---|---|---|
| Repetir el valor del día anterior | 7,04% | 313 MW |
| **Modelo LightGBM** | **3,76%** | **167 MW** |

El resultado depende mucho de la fecha:

| Periodo | Error (MAPE) | Cobertura del intervalo de 90% |
|---|---|---|
| 1 al 21 de diciembre | 2,86% | 88,7% |
| 22 al 31 de diciembre | 5,65% | 73,3% |
| Mes completo | 3,76% | 83,7% |

En los tres años de datos, la demanda de los días laborales entre Navidad y Año Nuevo es 12% a 22% menor que la de mediados de diciembre, probablemente por el cierre de empresas. Solo el 25 y el 26 figuran como festivos, así que el modelo predice días normales. El peor caso fue el lunes 29, con 14,5% de error.

![Variables que más influyen en la predicción](imagenes/shap_summary_plot.png)

La demanda de la hora anterior es la variable que más pesa.

## Cómo funciona

1. **Preparación:** 52.608 registros cada media hora, de 2012 a 2014, llevados al promedio de cada hora. Se conservan los peaks de demanda, que corresponden a olas de calor.
2. **Variables:** calendario y horas de luz en hora local, festivos, temperatura, demanda de horas anteriores e interacciones entre ellas.
3. **Selección:** eliminación recursiva con validación cruzada (RFECV).
4. **Ajuste:** búsqueda bayesiana de hiperparámetros con Optuna.
5. **Evaluación:** backtesting en bloques de 24 horas y comparación con un método de referencia.
6. **Intervalos:** predicción conformal adaptativa. El ancho se ajusta cada día con los errores de los 30 días anteriores, por tramos de 6 horas. La configuración se eligió solo con la validación.
7. **Explicación:** valores SHAP.

| Periodo | Uso |
|---|---|
| Enero 2012 a diciembre 2013 | Entrenamiento |
| Enero a noviembre 2014 | Validación |
| Diciembre 2014 | Prueba |

## Cómo ejecutarlo

Con Python 3.12:

```bash
pip install -r requirements.txt
curl -L -o Data/vic_elec.csv https://raw.githubusercontent.com/skforecast/skforecast-datasets/main/data/vic_electricity.csv
python run_training.py
```

En Mac, LightGBM necesita además `brew install libomp`.

Las rutas, fechas y parámetros están en `config.yaml`. Los resultados quedan en `reports/metricas.json`.

## Limitaciones

- **Cierre de fin de año:** falta una variable que lo identifique. Es la mejora más importante que queda.
- **Intervalos:** ajustarlos con los errores recientes no bastó para llegar al 90%, porque el cambio de fin de año es brusco.
- **Temperatura:** usa la temperatura real del periodo de prueba. En la práctica habría que usar un pronóstico del clima, y el error sería mayor.
- **Alcance:** la prueba cubre un solo mes de verano, así que no muestra el rendimiento en otras estaciones.

## Origen y créditos

El conjunto de datos y el enfoque general vienen del artículo [Predicción (forecasting) de la demanda energética con machine learning](https://cienciadedatos.net/documentos/py29-forecasting-demanda-energia-electrica-python), de Joaquín Amat Rodrigo y Javier Escobar Ortiz, publicado con licencia [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es).

A partir de ahí escribí mi propio script. Estos son los principales cambios:

- Código separado en módulos, con parámetros en un archivo de configuración y registro de cada etapa.
- Promedio de cada hora en vez del valor en punto, y variables de calendario en hora local.
- Intervalos que se recalibran cada día con los errores recientes.
- Demanda de 24 horas antes como variable, y su interacción con la hora del día.
- Rezagos fijos de 1 a 24, 48, 72 y 168 horas, y medias y desviaciones móviles de 24 y 168 horas.
- División distinta de los periodos de validación y prueba.

Datos originales: `vic_elec`, del paquete [tsibbledata](https://tsibbledata.tidyverts.org/reference/vic_elec.html) (O'Hara-Wild, Hyndman, Wang y Godahewa). Los modelos de series de tiempo usan [skforecast](https://skforecast.org) (Amat Rodrigo y Escobar Ortiz).

Este repositorio se comparte con la misma licencia, CC BY-NC-SA 4.0.

## Uso de IA

Me apoyé en herramientas de IA para depurar el código. También usé Claude Code para corregir el manejo de la hora local, los peaks y los intervalos, volver a medir los resultados y redactar esta documentación.

## Autor

Carlos Angulo Neuburg · [LinkedIn](https://www.linkedin.com/in/carlosanguloneuburg)
