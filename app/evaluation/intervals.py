# app/evaluation/intervals.py
"""
Intervalos de predicción que se recalibran cada día con los errores más recientes.

El ancho sale de los errores relativos de los últimos días, siempre anteriores al día
que se predice. Si los días previos quedaron fuera del intervalo más de lo esperado,
el intervalo se ensancha (inferencia conformal adaptativa).
"""
import itertools

import numpy as np
import pandas as pd

HORAS = 24


def intervalos_adaptativos(pred: pd.Series, real: pd.Series, historial: pd.DataFrame, cobertura: float,
                           dias: int, por_tramo: bool, gamma: float) -> pd.DataFrame:
    """
    Calcula los límites para cada bloque de 24 horas de `pred`.

    `historial` tiene las columnas 'pred' y 'real' de horas anteriores a `pred`.
    Los valores de `real` de un bloque solo se usan después de predecirlo.
    """
    alfa = 1 - cobertura
    alfa_t = alfa
    base = pd.concat([historial[['pred', 'real']], pd.DataFrame({'pred': pred, 'real': real})])
    error = ((base['real'] - base['pred']).abs() / base['pred']).to_numpy()
    p, y = base['pred'].to_numpy(), base['real'].to_numpy()
    tramo = np.arange(len(base)) % HORAS // 6 if por_tramo else np.zeros(len(base), dtype=int)

    inicio = len(historial)
    margen = np.empty(len(base))
    for i in range(inicio, len(base), HORAS):
        bloque = slice(i, min(i + HORAS, len(base)))
        pasado = slice(max(0, i - dias * HORAS), i)
        for t in np.unique(tramo[bloque]):
            e = error[pasado][tramo[pasado] == t]
            nivel = min(1.0, (1 - alfa_t) * (1 + 1 / len(e)))
            margen[bloque] = np.where(tramo[bloque] == t, np.quantile(e, nivel), margen[bloque])
        fuera = (np.abs(y[bloque] - p[bloque]) > margen[bloque] * p[bloque]).mean()
        alfa_t = float(np.clip(alfa_t + gamma * (alfa - fuera), 0.005, 0.5))

    m = margen[inicio:]
    return pd.DataFrame({'pred': pred, 'lower_bound': pred * (1 - m), 'upper_bound': pred * (1 + m)})


def evaluar_intervalos(intervalos: pd.DataFrame, real: pd.Series, cobertura: float) -> dict:
    """Cobertura, ancho medio y puntaje de intervalo (menor es mejor)."""
    lo, hi = intervalos['lower_bound'], intervalos['upper_bound']
    falta = (lo - real).clip(lower=0) + (real - hi).clip(lower=0)
    return {
        'cobertura': float(((real >= lo) & (real <= hi)).mean()),
        'ancho': float((hi - lo).mean()),
        'puntaje': float((hi - lo + 2 / (1 - cobertura) * falta).mean()),
    }


def elegir_configuracion(validacion: pd.DataFrame, cobertura: float, dias_iniciales: int = 180) -> tuple:
    """
    Elige ventana, tramos y velocidad de ajuste usando solo la validación.
    Los primeros `dias_iniciales` sirven de historial y el resto para comparar.
    """
    corte = dias_iniciales * HORAS
    historial, resto = validacion.iloc[:corte], validacion.iloc[corte:]
    filas = []
    for dias, por_tramo, gamma in itertools.product([30, 60, 90, 180], [False, True], [0.0, 0.02, 0.05]):
        r = intervalos_adaptativos(resto['pred'], resto['real'], historial, cobertura, dias, por_tramo, gamma)
        filas.append({'dias': dias, 'por_tramo': por_tramo, 'gamma': gamma, **evaluar_intervalos(r, resto['real'], cobertura)})
    tabla = pd.DataFrame(filas).sort_values('puntaje').reset_index(drop=True)
    mejor = tabla.loc[0, ['dias', 'por_tramo', 'gamma']].to_dict()
    return {'dias': int(mejor['dias']), 'por_tramo': bool(mejor['por_tramo']), 'gamma': float(mejor['gamma'])}, tabla
