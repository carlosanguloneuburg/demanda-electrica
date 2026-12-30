# app/preprocessing/data_preprocessor.py

import pandas as pd
import numpy as np
import logging

# Obtener el logger para este módulo.
logger = logging.getLogger(__name__)

def preprocess_time_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Realiza el preprocesamiento inicial de la serie temporal:
    - Asegura que el índice sea DatetimeIndex y lo ordena.
    - Resuelve valores duplicados.
    - Conserva los valores extremos de demanda, porque corresponden a peaks reales.
    - Maneja valores perdidos (NaN) en la demanda usando interpolación.
    - Elimina la columna 'Date' si está presente.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame original con los datos de demanda.

    Returns
    -------
    pd.DataFrame
        DataFrame preprocesado.
    """
    logger.info("Iniciando preprocesamiento de la serie temporal...")

    # --- Manejo de columnas requeridas ---
    required_data_cols = ['Demand', 'Temperature', 'Holiday']
    for col in required_data_cols:
        if col not in df.columns:
            logger.error(f"La columna requerida '{col}' no se encontró en el DataFrame de entrada. Abortando preprocesamiento.")
            raise ValueError(f"La columna requerida '{col}' no se encontró en el DataFrame de entrada.")

    if 'Date' in df.columns:
        df = df.drop(columns=['Date'])
        logger.info("Columna 'Date' eliminada del dataset.")

    # Asegurarse de que el índice sea DatetimeIndex.
    if not isinstance(df.index, pd.DatetimeIndex):
        logger.warning("El índice no es DatetimeIndex. Intentando convertirlo al formato real 'YYYY-MM-DDTHH:MM:SSZ'.")
        df.index = pd.to_datetime(df.index, format="%Y-%m-%dT%H:%M:%SZ")

    # Ordenar el índice.
    df = df.sort_index()

    # Resolver valores duplicados (mantener el primero en caso de índices duplicados)
    initial_rows = len(df)
    df = df[~df.index.duplicated(keep='first')]
    if len(df) < initial_rows:
        logger.info(f"Se eliminaron {initial_rows - len(df)} filas duplicadas.")

    # Los peaks de demanda son reales (olas de calor), así que se conservan.
    logger.info(f"Demanda mínima y máxima: {df['Demand'].min():.0f} y {df['Demand'].max():.0f} MW.")

    # Manejo de valores perdidos (NaN) en 'Demand'
    if df['Demand'].isnull().any():
        initial_nan_count = df['Demand'].isnull().sum()
        df['Demand'] = df['Demand'].interpolate(method='linear')
        logger.info(f"Valores perdidos en 'Demand' interpolados ({initial_nan_count} NaNs).")
    else:
        logger.info("No se encontraron valores perdidos en 'Demand'.")

    # Asegurarse de que Holiday y Temperature son numéricos, interpolar si hay NaN.
    if df['Holiday'].isnull().any():
        logger.info("Valores perdidos en 'Holiday' rellenados con 0.")
        df['Holiday'] = df['Holiday'].fillna(0)
    df['Holiday'] = df['Holiday'].astype(int)

    if df['Temperature'].isnull().any():
        logger.info("Valores perdidos en 'Temperature' interpolados.")
        df['Temperature'] = df['Temperature'].interpolate(method='linear')
    df['Temperature'] = df['Temperature'].astype(float)

    logger.info("Preprocesamiento inicial completado.")
    return df

def check_and_resample_time_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Verifica la frecuencia de la serie temporal y la remuestrea a horario (H)
    si es necesario, rellenando los huecos.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con la serie temporal, indexado por fecha.

    Returns
    -------
    pd.DataFrame
        DataFrame con la serie temporal remuestreada a frecuencia horaria.
    """
    logger.info("Verificando y remuestreando la serie temporal a frecuencia horaria...")

    # Cada hora resume sus dos medias horas: promedio de demanda y temperatura.
    df_resampled = df.resample('h').agg({'Demand': 'mean', 'Temperature': 'mean', 'Holiday': 'max'})

    # Para las columnas numéricas (como 'Demand', 'Temperature'), interpolar.
    for col in df_resampled.columns:
        if pd.api.types.is_numeric_dtype(df_resampled[col]):
            if df_resampled[col].isnull().any():
                initial_nan_count = df_resampled[col].isnull().sum()
                df_resampled[col] = df_resampled[col].interpolate(method='linear')
                if initial_nan_count > 0:
                    logger.info(f"Valores perdidos en '{col}' interpolados después de remuestreo ({initial_nan_count} NaNs).")
        elif col == 'Holiday':
            if df_resampled[col].isnull().any():
                initial_nan_count = df_resampled[col].isnull().sum()
                df_resampled[col] = df_resampled[col].fillna(0).astype(int)
                if initial_nan_count > 0:
                    logger.info(f"Valores perdidos en '{col}' rellenados con 0 después de remuestreo ({initial_nan_count} NaNs).")

    # Verificar si quedan NaNs (solo para depuración)
    if df_resampled.isnull().any().any():
        logger.warning("Se encontraron NaNs después del remuestreo e interpolación. Aplicando relleno final.")
        logger.warning(f"NaNs restantes por columna:\n{df_resampled.isnull().sum()[df_resampled.isnull().sum() > 0]}")
        for col in df_resampled.columns:
            if df_resampled[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df_resampled[col]):
                    initial_nan_count = df_resampled[col].isnull().sum()
                    df_resampled[col] = df_resampled[col].bfill().ffill()
                    if initial_nan_count > 0:
                        logger.info(f"Valores perdidos en '{col}' rellenados con bfill/ffill ({initial_nan_count} NaNs).")
                elif col == 'Holiday':
                    initial_nan_count = df_resampled[col].isnull().sum()
                    df_resampled[col] = df_resampled[col].fillna(0)
                    if initial_nan_count > 0:
                        logger.info(f"Valores perdidos en '{col}' rellenados con 0 ({initial_nan_count} NaNs).")

    logger.info("Remuestreo y relleno de huecos completado.")
    return df_resampled

def impute_generated_nans(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputa los valores perdidos (NaNs) generados por operaciones de rolling y shift
    en características como Holiday y Temperature.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con características que pueden contener NaNs al inicio/final
        debido a operaciones de rolling/shift.

    Returns
    -------
    pd.DataFrame
        DataFrame con los NaNs imputados.
    """
    logger.info("Iniciando imputación de valores perdidos generados por shift/rolling...")

    # Columnas esperadas para imputación de Holiday shift
    if 'Holidaydiaanterior' in df.columns:
        initial_nan_count = df['Holidaydiaanterior'].isnull().sum()
        if initial_nan_count > 0:
            df['Holidaydiaanterior'] = df['Holidaydiaanterior'].fillna(df['Holidaydiaanterior'].dropna().iloc[0])
            logger.info(f"Imputados {initial_nan_count} NaNs en 'Holidaydiaanterior'.")
    
    if 'Holidaydiasiguiente' in df.columns:
        initial_nan_count = df['Holidaydiasiguiente'].isnull().sum()
        if initial_nan_count > 0:
            df['Holidaydiasiguiente'] = df['Holidaydiasiguiente'].fillna(df['Holidaydiasiguiente'].dropna().iloc[-1])
            logger.info(f"Imputados {initial_nan_count} NaNs en 'Holidaydiasiguiente'.")

    # Columnas esperadas para imputación de Temperature rolling
    temp_rolling_cols = [
        'Temprollmean_1dia', 'Temprollmean_7dia',
        'Temprollmax_1dia', 'Temprollmax_7dia',
        'Temprollmin_1dia', 'Temprollmin_7dia'
    ]
    
    if 'Temperature' in df.columns:
        temp_head_1day_max = df['Temperature'].head(24).max()
        temp_head_1day_min = df['Temperature'].head(24).min()
        temp_head_1day_mean = df['Temperature'].head(24).mean()

        temp_head_7day_max = df['Temperature'].head(7*24).max()
        temp_head_7day_min = df['Temperature'].head(7*24).min()
        temp_head_7day_mean = df['Temperature'].head(7*24).mean()

        imputation_map = {
            'Temprollmean_1dia': temp_head_1day_mean,
            'Temprollmax_1dia': temp_head_1day_max,
            'Temprollmin_1dia': temp_head_1day_min,
            'Temprollmean_7dia': temp_head_7day_mean,
            'Temprollmax_7dia': temp_head_7day_max,
            'Temprollmin_7dia': temp_head_7day_min
        }

        for col in temp_rolling_cols:
            if col in df.columns:
                initial_nan_count = df[col].isnull().sum()
                if initial_nan_count > 0:
                    fill_value = imputation_map.get(col, np.nan)
                    if not pd.isna(fill_value):
                        df[col] = df[col].fillna(fill_value)
                        logger.info(f"Imputados {initial_nan_count} NaNs en '{col}' con un valor calculado del inicio de 'Temperature'.")
                    else:
                        logger.warning(f"No se pudo encontrar un valor de imputación para '{col}'. Quedan NaNs.")
    else:
        logger.warning("La columna 'Temperature' no está presente para imputar características rolling. Algunos NaNs podrían persistir.")

    # Una pasada final de bfill/ffill para asegurar que no queden NaNs
    for col in df.columns:
        if df[col].isnull().any():
            initial_nan_count = df[col].isnull().sum()
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].bfill().ffill()
                if initial_nan_count > 0:
                    logger.warning(f"Quedaron NaNs en '{col}'. Imputando con bfill/ffill ({initial_nan_count} NaNs).")
            elif col == 'Holiday' or 'Holiday' in col:
                df[col] = df[col].fillna(0).astype(int)
                if initial_nan_count > 0:
                    logger.warning(f"Quedaron NaNs en '{col}'. Imputando con 0 ({initial_nan_count} NaNs).")

    logger.info("Imputación de valores perdidos generados completada.")
    return df

# El bloque if __name__ == '__main__': se mantiene para pruebas internas del módulo
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    from dotenv import load_dotenv
    import os
    from app.utils.data_loader import load_raw_data

    load_dotenv()
    data_path = os.getenv("DATA_PATH")
    if data_path:
        try:
            raw_data = load_raw_data(data_path)
            logger.info(f"Tipo de índice después de load_raw_data: {type(raw_data.index)}")
            df_processed = preprocess_time_series(raw_data.copy())
            df_resampled = check_and_resample_time_series(df_processed.copy())
            logger.info("\nPreprocesamiento completo (sin características de calendario añadidas directamente aquí).")
            logger.info("Encabezado del DataFrame preprocesado:\n%s", repr(df_resampled.head()))
            logger.info("Información del DataFrame preprocesado:\n%s", repr(df_resampled.info(verbose=True)))
            
            logger.info("\n--- Probando función impute_generated_nans con un DataFrame de prueba ---")
            test_df = pd.DataFrame({
                'A': [1, 2, np.nan, 4, 5],
                'B': [np.nan, 20, 30, 40, np.nan],
                'C': [100, np.nan, np.nan, np.nan, 500]
            })
            test_df['A_shift'] = test_df['A'].shift(1)
            test_df['B_rolling_mean'] = test_df['B'].rolling(2, closed='left').mean()
            
            test_df['Holidaydiaanterior'] = test_df['A'].shift(1)
            test_df['Holidaydiasiguiente'] = test_df['A'].shift(-1)
            test_df['Temperature'] = test_df['B']
            test_df['Temprollmean_1dia'] = test_df['Temperature'].rolling(1, closed='left').mean()
            
            logger.info("DataFrame de prueba con NaNs antes de imputar:\n%s", repr(test_df))
            imputed_test_df = impute_generated_nans(test_df.copy())
            logger.info("DataFrame de prueba con NaNs después de imputar:\n%s", repr(imputed_test_df))
            logger.info(f"NaNs restantes después de imputar en prueba:\n{imputed_test_df.isnull().sum()[imputed_test_df.isnull().sum() > 0]}")

        except ValueError as e:
            logger.error(f"Error durante el preprocesamiento: {e}")
        except Exception as e:
            logger.error(f"Un error inesperado ocurrió: {e}")
    else:
        logger.error("La variable de entorno DATA_PATH no está configurada.")
