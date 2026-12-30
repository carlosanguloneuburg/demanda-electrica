# app/preprocessing/features.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import logging
from typing import Optional, Union, Dict, Any
from scipy.sparse import spmatrix
from astral import LocationInfo, sun
from astral.sun import sun as astral_sun

logger = logging.getLogger(__name__)

def indice_local(index: pd.DatetimeIndex, timezone: str) -> pd.DatetimeIndex:
    """Convierte un índice en UTC a la hora local, con su cambio de horario."""
    return index.tz_localize('UTC').tz_convert(timezone)

def create_calendar_features(df: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """
    Crea características de calendario a partir del índice de fecha-hora del DataFrame.
    Simplificado para incluir solo: año, mes, hora, día de la semana y semana del año.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con un DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        DataFrame original con las nuevas columnas de características de calendario añadidas.
    """
    logger.info("Creando características de calendario (simplificadas)...")

    if not isinstance(df.index, pd.DatetimeIndex):
        logger.error("El índice del DataFrame no es un DatetimeIndex. No se pueden crear características de calendario.")
        raise TypeError("El DataFrame debe tener un DatetimeIndex para crear características de calendario.")

    # La demanda sigue el horario de las personas, no el UTC de los datos
    local = indice_local(df.index, timezone)
    df['Year'] = local.year
    df['Mes'] = local.month
    df['Dia'] = local.dayofweek + 1 # Lunes=1, Domingo=7
    df['Hora'] = local.hour + 1 # Hora 1-24
    df['SemanaAnio'] = local.isocalendar().week.to_numpy().astype(int) # Semana del año

    logger.info("Características de calendario simplificadas creadas.")
    return df

def create_advanced_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea características de tiempo avanzadas como festivos con shift, rolling de temperatura
    y la nueva característica de lag de demanda con su interacción.
    Estas características generarán NaNs al inicio de la serie que serán manejados en data_preprocessor.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con un DatetimeIndex y las columnas 'Demand', 'Temperature', 'Holiday' y 'Hora'.

    Returns
    -------
    pd.DataFrame
        DataFrame con las nuevas columnas de características avanzadas añadidas.
    """
    logger.info("Creando características de tiempo avanzadas (festivos shift, rolling de temperatura, y lag de demanda)...")

    # Características de festivos shifted
    if 'Holiday' in df.columns:
        df['Holiday'] = df['Holiday'].astype(int)
        df['Holidaydiaanterior'] = df['Holiday'].shift(24)
        df['Holidaydiasiguiente'] = df['Holiday'].shift(-24)
    else:
        logger.warning("La columna 'Holiday' no se encontró. No se pueden crear características de festivos shifted.")

    # Características rolling de temperatura
    if 'Temperature' in df.columns:
        df['Temprollmean_1dia'] = df['Temperature'].rolling(24, closed='left').mean()
        df['Temprollmean_7dia'] = df['Temperature'].rolling(24*7, closed='left').mean()
        df['Temprollmax_1dia'] = df['Temperature'].rolling(24, closed='left').max()
        df['Temprollmin_1dia'] = df['Temperature'].rolling(24, closed='left').min()
        df['Temprollmax_7dia'] = df['Temperature'].rolling(24*7, closed='left').max()
        df['Temprollmin_7dia'] = df['Temperature'].rolling(24*7, closed='left').min()
    else:
        logger.warning("La columna 'Temperature' no se encontró. No se pueden crear características rolling de temperatura.")

    if 'Demand' in df.columns and 'Hora' in df.columns:
        # Crea una característica con la demanda de hace 24 horas.
        df['Demand_lag_24'] = df['Demand'].shift(24)
        # Crea la característica de interacción.
        df['Demand_lag_24_x_Hora'] = df['Demand_lag_24'] * df['Hora']
        logger.info("Características de lag de demanda e interacción lag-hora creadas.")
    else:
        logger.warning("Faltan las columnas 'Demand' o 'Hora'. No se pueden crear las características de lag de demanda.")

    logger.info("Características de tiempo avanzadas creadas.")
    return df

def create_solar_features(df: pd.DataFrame, location_config: Dict[str, Any]) -> pd.DataFrame:
    """
    Crea características relacionadas con la luz solar (amanecer, anochecer, horas de luz, es día).
    Requiere la librería 'astral'.
    La información de ubicación se obtiene de un diccionario de configuración.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con un DatetimeIndex.
    location_config : Dict[str, Any]
        Diccionario con la configuración de la ubicación (name, region, latitude, longitude, timezone).

    Returns
    -------
    pd.DataFrame
        DataFrame con las nuevas columnas de características solares añadidas.
    """
    logger.info("Creando características de luz diurna usando Astral...")

    if not isinstance(df.index, pd.DatetimeIndex):
        logger.error("El índice del DataFrame no es un DatetimeIndex. No se pueden crear características solares.")
        raise TypeError("El DataFrame debe tener un DatetimeIndex para crear características solares.")

    LOCATION_INFO = LocationInfo(
        location_config['name'],
        location_config['region'],
        latitude=location_config['latitude'],
        longitude=location_config['longitude'],
        timezone=location_config['timezone']
    )

    local = indice_local(df.index, location_config['timezone'])
    fechas = pd.Series(local.date, index=df.index)

    amanecer, anochecer = {}, {}
    for fecha in fechas.unique():
        try:
            s = astral_sun(LOCATION_INFO.observer, date=fecha, tzinfo=LOCATION_INFO.timezone)
            amanecer[fecha] = s['sunrise'].hour + s['sunrise'].minute / 60
            anochecer[fecha] = s['sunset'].hour + s['sunset'].minute / 60
        except Exception as e:
            logger.warning(f"Error calculando amanecer/anochecer para la fecha {fecha}: {e}. Usando valores por defecto (ej. 6 y 18).")
            amanecer[fecha], anochecer[fecha] = 6.0, 18.0

    df['Horaamanecer'] = fechas.map(amanecer)
    df['Horaanochecer'] = fechas.map(anochecer)
    df['Horasluz'] = (df['Horaanochecer'] - df['Horaamanecer'])
    df['Horasluz'] = np.where(df['Horasluz'] < 0, df['Horasluz'] + 24, df['Horasluz'])

    df['Esdia'] = np.where(
        (local.hour >= df['Horaamanecer']) & \
        (local.hour < df['Horaanochecer']),
        1,
        0
    )
    logger.info("Características de luz diurna creadas.")
    return df

def cyclical_encoding(data: pd.Series, cycle_length: Union[int, float]) -> pd.DataFrame:
    """
    Codifica una variable cíclica con dos nuevas variables: seno y coseno.
      
    Parameters
    ----------
    data : pd.Series
        Serie con la variable a codificar.
    cycle_length : Union[int, float]
        La longitud del ciclo. Por ejemplo, 12 para meses, 24 para horas, 365.25 para días del año.

    Returns
    -------
    result : pd.DataFrame
        DataFrame con las dos nuevas características: seno y coseno.
    """
    sin_val = np.sin(2 * np.pi * data / cycle_length)
    cos_val = np.cos(2 * np.pi * data / cycle_length)
    result = pd.DataFrame({
        f"{data.name}_sin": sin_val,
        f"{data.name}_cos": cos_val
    }, index=data.index)
    return result

def create_exogenous_features(df: pd.DataFrame, poly_transformer: Optional[PolynomialFeatures] = None) -> pd.DataFrame:
    """
    Crea un conjunto de variables exógenas a partir de las características existentes,
    incluyendo transformaciones cíclicas e interacciones polinómicas.
    
    Este paso asume que el DataFrame de entrada ya no contiene NaNs
    generados por características de rolling o shift.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con las características base (incluyendo calendario, Temperature, Holiday, etc.).
        Debe contener 'Demand' si se espera que sea parte del dataset, pero se eliminará
        de las características exógenas devueltas.
    poly_transformer : sklearn.preprocessing.PolynomialFeatures, optional
        Un objeto PolynomialFeatures pre-ajustado. Si se proporciona, se usará para transformar
        las características polinómicas. Si es None, NO se aplicarán transformaciones polinómicas.

    Returns
    -------
    pd.DataFrame
        DataFrame que contiene solo las variables exógenas creadas/transformadas.
    """
    logger.info("Creando variables exógenas avanzadas...")
    
    # Hacer una copia para trabajar y evitar SettingWithCopyWarning
    exog_df_processed = df.copy()

    # Eliminar 'Demand' desde el inicio para asegurar que no se incluya en las exógenas.
    if 'Demand' in exog_df_processed.columns:
        exog_df_processed = exog_df_processed.drop(columns=['Demand'])
        logger.info("Columna 'Demand' eliminada del DataFrame de características exógenas.")

    # 1. Características cíclicas (Seno y Coseno)
    # Se concatenan las 12 columnas cíclicas al DataFrame.
    exog_df_processed = pd.concat([
        exog_df_processed,
        cyclical_encoding(exog_df_processed['Mes'], cycle_length=12),
        cyclical_encoding(exog_df_processed['SemanaAnio'], cycle_length=52),
        cyclical_encoding(exog_df_processed['Dia'], cycle_length=7),
        cyclical_encoding(exog_df_processed['Hora'], cycle_length=24),
        cyclical_encoding(exog_df_processed['Horaamanecer'], cycle_length=24),
        cyclical_encoding(exog_df_processed['Horaanochecer'], cycle_length=24)
    ], axis=1)
    logger.info("Características cíclicas creadas.")

    # Definir las 26 columnas que serán la base para las interacciones polinómicas (24 originales + 2 nuevas).
    cols_for_poly_transform = [
        'Temperature', 'Holiday', 'Horasluz', 'Esdia',
        'Holidaydiaanterior', 'Holidaydiasiguiente',
        'Temprollmean_1dia', 'Temprollmean_7dia', 'Temprollmax_1dia',
        'Temprollmin_1dia', 'Temprollmax_7dia', 'Temprollmin_7dia',
        'Mes_sin', 'Mes_cos', 'SemanaAnio_sin', 'SemanaAnio_cos',
        'Dia_sin', 'Dia_cos', 'Hora_sin', 'Hora_cos',
        'Horaamanecer_sin', 'Horaamanecer_cos', 'Horaanochecer_sin', 'Horaanochecer_cos',
        # Ahora estas columnas ya existen en exog_df_processed, ya que se crearon en create_advanced_time_features
        'Demand_lag_24',
        'Demand_lag_24_x_Hora'
    ]
    
    # Crear un DataFrame TEMPORAL solo con las columnas que irán al PolynomialFeatures.
    poly_input_df = exog_df_processed[[col for col in cols_for_poly_transform if col in exog_df_processed.columns]].copy()

    # DataFrame para almacenar solo las interacciones polinómicas.
    poly_interactions_df = pd.DataFrame(index=exog_df_processed.index)

    if poly_transformer is not None:
        logger.info("Usando transformador PolynomialFeatures pre-ajustado.")
        
        if not poly_input_df.empty:
            try:
                poly_output = poly_transformer.transform(poly_input_df)
                
                if isinstance(poly_output, spmatrix):
                    poly_data = poly_output.toarray().astype(np.float32)
                else:
                    poly_data = poly_output.astype(np.float32)
                        
                poly_names = poly_transformer.get_feature_names_out(poly_input_df.columns)
                
                interaction_only_names = [name for name in poly_names if name not in poly_input_df.columns]
                
                temp_poly_df_all_outputs = pd.DataFrame(poly_data, columns=poly_names, index=exog_df_processed.index)
                
                if not interaction_only_names:
                    logger.warning("PolynomialFeatures no generó interacciones (o todas las salidas son las columnas de entrada). Esto es inesperado para degree=2, interaction_only=True.")
                else:
                    poly_interactions_df = temp_poly_df_all_outputs[interaction_only_names].copy()
                    poly_interactions_df.columns = [f"poly_{col.replace(' ', '__')}" for col in poly_interactions_df.columns]
                    logger.info(f"Características polinómicas (solo interacciones) añadidas. Generadas: {len(poly_interactions_df.columns)} columnas.")
                    
            except ValueError as e:
                logger.error(f"Error al transformar características polinómicas con transformador pre-ajustado: {e}. "
                             f"Columnas de entrada: {poly_input_df.columns.tolist()}", exc_info=True)
                raise
        else:
            logger.info("No se proporcionó un transformador PolynomialFeatures. No se crearán interacciones polinómicas.")

    final_exog_parts = []

    non_poly_features_to_keep = [
        'Year', 'Mes', 'Dia', 'Hora', 'SemanaAnio', 
        'Horaamanecer', 'Horaanochecer'
    ]
    existing_non_poly_features = [col for col in non_poly_features_to_keep if col in exog_df_processed.columns]
    if existing_non_poly_features:
        final_exog_parts.append(exog_df_processed[existing_non_poly_features])
    else:
        logger.warning("Ninguna de las 7 columnas 'no-poly' se encontró en el DataFrame. Esto podría resultar en un conteo final incorrecto.")

    existing_cols_for_poly_transform = [col for col in cols_for_poly_transform if col in exog_df_processed.columns]
    if existing_cols_for_poly_transform:
        final_exog_parts.append(exog_df_processed[existing_cols_for_poly_transform])
    else:
        logger.warning("Ninguna de las 26 columnas de entrada para PolyFeatures se encontró. Esto podría resultar en un conteo final incorrecto.")

    if not poly_interactions_df.empty:
        final_exog_parts.append(poly_interactions_df)
    elif poly_transformer is not None:
        logger.warning("No se generaron características polinómicas de interacción, aunque se proporcionó un transformador. Verifique la lógica de filtrado.")

    final_exog_df = pd.concat(final_exog_parts, axis=1)
    final_exog_df = final_exog_df.loc[:, ~final_exog_df.columns.duplicated()]
    final_exog_df = final_exog_df.reindex(sorted(final_exog_df.columns), axis=1)

    logger.info(f"Creación de variables exógenas avanzadas completada. Total de columnas exógenas: {len(final_exog_df.columns)}")
    
    for col in final_exog_df.columns:
        if not pd.api.types.is_numeric_dtype(final_exog_df[col]):
            logger.warning(f"La columna '{col}' no es numérica después de la creación de exógenas. Intentando convertir a float.")
            final_exog_df[col] = pd.to_numeric(final_exog_df[col], errors='coerce')
    
    return final_exog_df.astype('float32')

# El bloque if __name__ == '__main__': se mantiene para pruebas internas del módulo
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    from dotenv import load_dotenv
    import os
    import yaml
    from app.utils.data_loader import load_raw_data
    from app.preprocessing.data_preprocessor import preprocess_time_series, check_and_resample_time_series, impute_generated_nans

    load_dotenv()
    data_path = os.getenv("DATA_PATH")
    
    config_path = "config.yaml"
    if not os.path.exists(config_path):
        logger.error(f"El archivo de configuración '{config_path}' no se encontró.")
        exit()

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    location_config_from_yaml = config.get('location_info')
    if not location_config_from_yaml:
        logger.error("La sección 'location_info' no se encontró en config.yaml.")
        exit()

    if data_path:
        try:
            raw_data = load_raw_data(data_path)
            df_processed = preprocess_time_series(raw_data.copy())
            df_resampled = check_and_resample_time_series(df_processed.copy())
            
            # Flujo de creación de features corregido
            df_with_calendar = create_calendar_features(df_resampled.copy(), location_config_from_yaml['timezone'])
            df_with_advanced_time_features = create_advanced_time_features(df_with_calendar.copy())
            df_with_solar = create_solar_features(df_with_advanced_time_features.copy(), location_config_from_yaml)
            df_imputed = impute_generated_nans(df_with_solar.copy())
            
            logger.info("\n--- Probando create_exogenous_features SIN transformador pre-ajustado ---")
            exogenous_features_base_df = create_exogenous_features(df_imputed.copy(), poly_transformer=None)
            logger.info(repr(exogenous_features_base_df.head()))
            logger.info(repr(exogenous_features_base_df.info(verbose=True)))
            logger.info(f"Columnas finales de exógenas base (sin poly): {exogenous_features_base_df.columns.tolist()}")
            logger.info(f"Número final de columnas (sin poly): {len(exogenous_features_base_df.columns)}")

            logger.info("\n--- Simulación de entrenamiento: Ajustando PolynomialFeatures ---")
            poly_test_transformer = PolynomialFeatures(
                degree=2,
                interaction_only=True,
                include_bias=False
            )
            
            temp_df_for_poly_fit = exogenous_features_base_df.copy()

            cols_to_fit_poly = [
                'Temperature', 'Holiday', 'Horasluz', 'Esdia',
                'Holidaydiaanterior', 'Holidaydiasiguiente',
                'Temprollmean_1dia', 'Temprollmean_7dia', 'Temprollmax_1dia',
                'Temprollmin_1dia', 'Temprollmax_7dia', 'Temprollmin_7dia',
                'Mes_sin', 'Mes_cos', 'SemanaAnio_sin', 'SemanaAnio_cos',
                'Dia_sin', 'Dia_cos', 'Hora_sin', 'Hora_cos',
                'Horaamanecer_sin', 'Horaamanecer_cos', 'Horaanochecer_sin', 'Horaanochecer_cos',
                'Demand_lag_24', 'Demand_lag_24_x_Hora'
            ]
            
            actual_cols_for_fit = [col for col in cols_to_fit_poly if col in temp_df_for_poly_fit.columns and pd.api.types.is_numeric_dtype(temp_df_for_poly_fit[col])]
            
            if actual_cols_for_fit:
                poly_test_transformer.fit(temp_df_for_poly_fit[actual_cols_for_fit])
                logger.info(f"Transformador PolynomialFeatures de prueba ajustado con columnas: {actual_cols_for_fit}")
                
                logger.info("\n--- Probando create_exogenous_features CON transformador pre-ajustado ---")
                exogenous_features_full_df = create_exogenous_features(df_imputed.copy(), poly_transformer=poly_test_transformer)
                logger.info(repr(exogenous_features_full_df.head()))
                logger.info(repr(exogenous_features_full_df.info(verbose=True)))
                logger.info(f"Columnas finales de exógenas completas: {exogenous_features_full_df.columns.tolist()}")
                logger.info(f"Número final de columnas: {len(exogenous_features_full_df.columns)}")
            else:
                logger.warning("No hay suficientes columnas para probar el transformador PolynomialFeatures.")

        except Exception as e:
            logger.error(f"Error al ejecutar el ejemplo en features.py: {e}", exc_info=True)
    else:
        logger.error("La variable de entorno DATA_PATH no está configurada.")
