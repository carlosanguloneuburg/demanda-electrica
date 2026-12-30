# scripts/train_model.py
import pandas as pd
import numpy as np
import warnings
import joblib
import os
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import shap
import logging
import json

from sklearn.preprocessing import PolynomialFeatures
from sklearn.feature_selection import RFECV
from lightgbm import LGBMRegressor

# Importaciones de tu aplicación
from app.utils.data_loader import load_raw_data
from app.preprocessing.data_preprocessor import preprocess_time_series, check_and_resample_time_series, impute_generated_nans
from app.evaluation.intervals import elegir_configuracion, evaluar_intervalos, intervalos_adaptativos
from app.preprocessing.features import create_exogenous_features, create_calendar_features, create_advanced_time_features, create_solar_features

# Importaciones de skforecast y LightGBM
from skforecast.plot import calculate_lag_autocorrelation, plot_residuals
from skforecast.recursive import ForecasterEquivalentDate, ForecasterRecursive
from skforecast.model_selection import TimeSeriesFold, backtesting_forecaster, bayesian_search_forecaster
from sklearn.metrics import mean_absolute_error
from skforecast.preprocessing import RollingFeatures

# Suprimir warnings específicos (mantener para evitar ruido en la consola)
warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMRegressor was fitted with feature names")
warnings.filterwarnings('ignore', category=UserWarning, module='skforecast')
warnings.filterwarnings('ignore', category=UserWarning, module='optuna')
warnings.filterwarnings("ignore", category=DeprecationWarning, module='joblib')
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')
warnings.filterwarnings("ignore", category=UserWarning, module='lightgbm')


def run_training_pipeline(config: dict):
    """
    Ejecuta el pipeline completo de entrenamiento del modelo de pronóstico.

    Args:
        config (dict): Diccionario de configuración con todos los parámetros necesarios.
    """

    # --- Configuración de Logging ---
    logging.basicConfig(
        level=getattr(logging, config['logging']['level'].upper()),
        format=config['logging']['format']
    )
    logger = logging.getLogger(__name__)
    logger.info("Configuración de logging inicializada.")

    # --- Cargar Configuraciones ---
    paths = config['paths']
    data_split_config = config['data_split']
    model_params_config = config['model_params']
    prediction_intervals_config = config['prediction_intervals']
    location_config = config.get('location_info')

    data_path = paths['data_path']
    MODEL_SAVE_PATH = paths['model_save_path']
    POLY_TRANSFORMER_SAVE_PATH = paths['poly_transformer_save_path']
    PLOTS_DIR = paths.get('plots_dir', 'plots')
    os.makedirs(PLOTS_DIR, exist_ok=True)


    lgbm_base_params = {
        'random_state': model_params_config['random_state'],
        'verbose': model_params_config['lightgbm_verbose'],
        'n_jobs': model_params_config['n_jobs']
    }

    if not location_config:
        logger.critical("La sección 'location_info' no se encontró en config.yaml. Es necesaria para características solares. Saliendo.")
        raise ValueError("Configuración de ubicación faltante.")

    # Los datos se mantienen en UTC, que no repite ni salta horas con el cambio de horario.
    # Las fechas de config.yaml están en hora local, así que cada pronóstico parte a medianoche.
    zona = location_config['timezone']
    inicio, fin_train, fin_val, fin = [
        pd.Timestamp(data_split_config[k], tz=zona).tz_convert('UTC').tz_localize(None)
        for k in ('inicio', 'fin_train', 'fin_val', 'fin')
    ]

    # --- 1. Carga y Preprocesamiento de Datos ---
    logger.info("\n--- 1. Carga y Preprocesamiento de Datos ---")
    try:
        raw_data = load_raw_data(data_path)
        df_time_processed = preprocess_time_series(raw_data.copy())

        if 'Holiday' not in df_time_processed.columns:
            logger.warning("Columna 'Holiday' no encontrada. Creando datos de festivos de ejemplo.")
            df_time_processed['Holiday'] = np.random.choice([0, 1], size=len(df_time_processed), p=[0.95, 0.05])
        if 'Temperature' not in df_time_processed.columns:
            logger.warning("Columna 'Temperature' no encontrada. Creando datos de temperatura de ejemplo.")
            df_time_processed['Temperature'] = np.random.rand(len(df_time_processed)) * 25 + 10
        if 'Demand' not in df_time_processed.columns:
            logger.warning("Columna 'Demand' no encontrada. Creando datos de demanda de ejemplo.")
            df_time_processed['Demand'] = np.random.rand(len(df_time_processed)) * 100 + 500

        data_for_feature_generation = check_and_resample_time_series(df_time_processed.copy())
        logger.info("Datos remuestreados y listos para la creación de características.")

        data_for_feature_generation = data_for_feature_generation.loc[inicio:fin].copy()
        logger.info(f"Dataset filtrado al rango: {inicio} a {fin} (UTC).")
        logger.info(f"Dimensiones del dataset después del filtro: {data_for_feature_generation.shape}")

        data_for_feature_generation = create_calendar_features(data_for_feature_generation.copy(), zona)
        logger.info("Características de calendario creadas.")

        data_for_feature_generation = create_advanced_time_features(data_for_feature_generation.copy())
        logger.info("Características de tiempo avanzadas (rolling, shifted) creadas.")

        data_for_feature_generation = impute_generated_nans(data_for_feature_generation.copy())
        logger.info("NaNs generados por features avanzadas imputados.")

        data_for_feature_generation = create_solar_features(data_for_feature_generation.copy(), location_config)
        logger.info("Características solares (amanecer, anochecer, horas de luz, es día) creadas.")

        data = data_for_feature_generation[['Demand']].copy().astype('float32')

        temp_df_for_poly_fit = create_exogenous_features(data_for_feature_generation.copy(), poly_transformer=None)
        logger.info("Características exógenas cíclicas y base para PolynomialFeatures generadas.")

        logger.info("Instanciando y ajustando PolynomialFeatures para interacciones exógenas (una única vez aquí)...")
        poly_transformer = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)

        poly_features_base_expected = [
            'Temperature', 'Holiday', 'Horasluz', 'Esdia',
            'Holidaydiaanterior', 'Holidaydiasiguiente',
            'Temprollmean_1dia', 'Temprollmean_7dia', 'Temprollmax_1dia',
            'Temprollmin_1dia', 'Temprollmax_7dia', 'Temprollmin_7dia',
            'Mes_sin', 'Mes_cos', 'SemanaAnio_sin', 'SemanaAnio_cos',
            'Dia_sin', 'Dia_cos', 'Hora_sin', 'Hora_cos',
            'Horaamanecer_sin', 'Horaamanecer_cos', 'Horaanochecer_sin', 'Horaanochecer_cos',
            'Demand_lag_24', 'Demand_lag_24_x_Hora'
        ]

        cols_to_fit_poly = [
            col for col in poly_features_base_expected
            if col in temp_df_for_poly_fit.columns and pd.api.types.is_numeric_dtype(temp_df_for_poly_fit[col])
        ]

        if cols_to_fit_poly:
            poly_transformer.fit(temp_df_for_poly_fit[cols_to_fit_poly])
            logger.info(f"PolynomialFeatures ajustado con las columnas: {cols_to_fit_poly}")
        else:
            logger.warning("No se encontraron columnas adecuadas y numéricas en el DataFrame temporal para ajustar PolynomialFeatures. No se crearán interacciones polinómicas.")
            poly_transformer = None

        full_exog_features_df_raw = create_exogenous_features(data_for_feature_generation.copy(), poly_transformer=poly_transformer)
        logger.info("DataFrame `full_exog_features_df_raw` (exógenas crudas con interacciones) listo.")
        logger.info(f"Dimensiones de full_exog_features_df_raw: {full_exog_features_df_raw.shape}")
        logger.info(f"Primeras columnas de full_exog_features_df_raw: {full_exog_features_df_raw.columns.tolist()[:5]}...")

    except Exception as e:
        logger.critical(f"Error en la carga o preprocesamiento inicial de los datos o en la creación de características: {e}", exc_info=True)
        logger.critical("Saliendo del script ya que los datos no se pudieron preparar.")
        raise

    # --- 2. Análisis de Autocorrelación ---
    logger.info("\n--- 2. Análisis de Autocorrelación ---")
    top_lags_pacf = calculate_lag_autocorrelation(
        data=data['Demand'],
        n_lags=60,
        sort_by="partial_autocorrelation_abs"
    ).head(10)
    logger.info("Top 10 lags con mayor autocorrelación parcial absoluta:\n%s", top_lags_pacf)

    # --- 3. División del Dataset en Entrenamiento, Validación y Prueba ---
    logger.info("\n--- 3. División del Dataset ---")
    data_train = data.loc[: fin_train, :].copy()
    data_val   = data.loc[fin_train:fin_val, :].copy()
    data_test  = data.loc[fin_val:, :].copy()

    # --- 4. Selección de Variables Exógenas Iniciales para el Modelo ---
    logger.info("\n--- 4. Selección de Variables Exógenas Iniciales para el Modelo ---")

    variables_exogenas = full_exog_features_df_raw.drop(columns=['Year'], errors='ignore').copy()

    # para que RFECV las evalúe.
    selected_exog_cols = variables_exogenas.columns.tolist()

    exog_final = full_exog_features_df_raw[selected_exog_cols].copy()
    exog_train = exog_final.loc[:fin_train, :].copy()
    exog_val = exog_final.loc[fin_train:fin_val, :].copy()
    exog_test = exog_final.loc[fin_val:, :].copy()

    logger.info(f"Fechas train      : {data_train.index.min()} --- {data_train.index.max()}  (n={len(data_train)})")
    logger.info(f"Fechas validacion : {data_val.index.min()} --- {data_val.index.max()}  (n={len(data_val)})")
    logger.info(f"Fechas test       : {data_test.index.min()} --- {data_test.index.max()}  (n={len(data_test)})")
    logger.info(f"Número de columnas exógenas seleccionadas inicialmente (antes de RFECV): {exog_final.shape[1]}")

    initial_train_size = len(data_train)
    steps = model_params_config['lags']

    # --- 4.1. Poda de Variables Exógenas con RFECV ---
    logger.info("\n--- 4.1. Poda de Variables Exógenas con RFECV ---")
    logger.info("Iniciando la selección recursiva de características con validación cruzada (RFECV)...")

    y_rfecv = data.loc[:fin_val, 'Demand']
    exog_rfecv = exog_final.loc[:fin_val, selected_exog_cols]

    rfecv_regressor = LGBMRegressor(**{**lgbm_base_params, 'n_jobs': 2})
    rfecv_step = config['rfecv_params']['step']
    rfecv_cv_folds = config['rfecv_params']['cv']
    rfecv_scoring = config['rfecv_params']['scoring']

    selector = RFECV(
        estimator=rfecv_regressor,
        step=rfecv_step,
        cv=rfecv_cv_folds,
        scoring=rfecv_scoring,
        verbose=0,
        n_jobs=-1
    )

    try:
        selector.fit(exog_rfecv, y_rfecv)
        selected_exog_cols_rfecv = exog_rfecv.columns[selector.support_].tolist()

        logger.info("RFECV completado.")
        logger.info(f"Número de columnas exógenas seleccionadas por RFECV: {len(selected_exog_cols_rfecv)}")
        logger.info(f"Columnas exógenas finales después de RFECV: {selected_exog_cols_rfecv}")
        selected_exog_cols = selected_exog_cols_rfecv

    except Exception as e:
        logger.error(f"Error durante la ejecución de RFECV: {e}")
        logger.error(f"Se continuará con el conjunto inicial de {len(selected_exog_cols)} exógenas seleccionadas (antes de RFECV).")
        raise

    exog_final = full_exog_features_df_raw[selected_exog_cols].copy()


    # --- 5. Creación y Evaluación del Modelo Baseline ---
    logger.info("\n--- 5. Creación y Evaluación del Modelo Baseline ---")
    def evaluate_baseline_forecaster(y_series: pd.Series, end_train_val_date: pd.Timestamp):
        logger.info("Creando y entrenando el forecaster baseline...")
        forecaster = ForecasterEquivalentDate(offset=pd.DateOffset(days=1), n_offsets=1)
        forecaster.fit(y=y_series.loc[:end_train_val_date])
        logger.info("Forecaster baseline entrenado.")
        logger.info("Realizando backtesting del forecaster baseline...")
        cv = TimeSeriesFold(steps=model_params_config['lags'], initial_train_size=len(y_series.loc[:end_train_val_date]), refit=False)
        metric_result, predictions_df = backtesting_forecaster(
                                          forecaster=forecaster,
                                          y=y_series,
                                          cv=cv,
                                          metric='mean_absolute_error',
                                          verbose=False,
                                          show_progress=False
                                       )
        logger.info("Backtesting completado.")
        logger.info(f"Métrica MAE del modelo baseline: {metric_result.iloc[0, 0]:.4f}")
        return metric_result, predictions_df

    baseline_mae, baseline_predictions = evaluate_baseline_forecaster(
        y_series=data['Demand'],
        end_train_val_date=fin_val
    )
    logger.info("\nMétrica del modelo Baseline:\n%s", baseline_mae)

    # --- 6.1. Creación y Evaluación del Modelo LightGBM Base (SIN Exógenas) ---
    logger.info("\n--- 6.1. Creación y Evaluación del Modelo LightGBM Base (SIN Exógenas) ---")
    def train_and_evaluate_lgbm_base_forecaster_no_exog(
        y_train_full: pd.Series,
        y_full_for_backtesting: pd.Series,
        initial_train_size_for_cv: int,
        lags: int
    ):
        logger.info("Configurando el forecaster LightGBM base (SIN exógenas)...")
        forecaster = ForecasterRecursive(
                         regressor=LGBMRegressor(**lgbm_base_params),
                         lags=lags
                     )

        logger.info("Entrenando el forecaster LightGBM base (SIN exógenas)...")
        forecaster.fit(y=y_train_full)
        logger.info("Forecaster LightGBM base (SIN exógenas) entrenado.")

        cv_lgbm_base = TimeSeriesFold(
            steps=lags,
            initial_train_size=initial_train_size_for_cv,
            refit=True
        )

        logger.info("Realizando backtesting del forecaster LightGBM base (SIN exógenas)...")
        metric_lgbm_base, predictions_lgbm_base = backtesting_forecaster(
                                            forecaster=forecaster,
                                            y=y_full_for_backtesting,
                                            cv=cv_lgbm_base,
                                            metric='mean_absolute_error',
                                            verbose=False,
                                            show_progress=False
                                        )
        logger.info("Backtesting LightGBM base (SIN exógenas) completado.")
        logger.info(f"Métrica MAE del modelo LightGBM base (SIN exógenas): {metric_lgbm_base.iloc[0, 0]:.4f}")

        return metric_lgbm_base, predictions_lgbm_base

    lgbm_base_no_exog_mae, lgbm_base_no_exog_predictions = train_and_evaluate_lgbm_base_forecaster_no_exog(
        y_train_full=data.loc[:fin_val, 'Demand'],
        y_full_for_backtesting=data['Demand'],
        initial_train_size_for_cv=len(data.loc[:fin_val]),
        lags=model_params_config['lags']
    )

    logger.info("\nMétrica del modelo LightGBM (Configuración Base SIN Exógenas):\n%s", lgbm_base_no_exog_mae)
    logger.info("\nPrimeras 5 predicciones del Backtesting de LightGBM (Configuración Base SIN Exógenas):\n%s", lgbm_base_no_exog_predictions.head())

    # --- 7. Optimización y Evaluación del Modelo LightGBM (CON Exógenas Podadas, con `window_features`) ---
    def optimize_lgbm_with_exog_and_window_features(
        y_series: pd.Series,
        exog_df: pd.DataFrame,
        fin_train: pd.Timestamp,
        fin_val: pd.Timestamp,
        n_windows_to_test: int,
        n_trials_optuna: int,
        lgbm_base_params: dict
    ):
        logger.info("\n--- 7. Iniciando Optimización del Modelo LightGBM (CON Exógenas Podadas) ---")

        y_train_opt = y_series.loc[:fin_train]
        y_train_val_opt = y_series.loc[:fin_val]
        exog_train_val_opt = exog_df.loc[:fin_val, :]

        # Lista de lags a utilizar como predictores en el modelo.
        lags_a_utilizar = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 48, 72, 168]

        def search_space(trial):
            params  = {
                'n_estimators'  : trial.suggest_int('n_estimators', 100, 1200, step = 100),
                'max_depth'     : trial.suggest_int('max_depth', 3, 10, step = 1),
                'learning_rate' : trial.suggest_float('learning_rate', 0.01, 0.5),
                'reg_alpha'     : trial.suggest_float('reg_alpha', 0, 1, step = 0.1),
                'reg_lambda'    : trial.suggest_float('reg_lambda', 0, 1, step = 0.1),
                'num_leaves'    : trial.suggest_int('num_leaves', 5, 50, step = 5),
            }
            return params

        logger.info("\n--- Paso 1: Usando características de ventana fijas (CON Exógenas Podadas) ---")
        
        # Definir explícitamente las características de ventana solicitadas.
        # Se calculan sobre la serie temporal 'y' a medida que el forecaster avanza.
        fixed_window_features_for_optuna = [
            RollingFeatures(stats=['mean', 'std'], window_sizes=24),
            RollingFeatures(stats=['mean', 'std'], window_sizes=168)
        ]
        logger.info(f"\nCaracterísticas de ventana fijadas para Optuna: media y std para 24 y 168 horas.")

        logger.info("\n--- Paso 2: Optimización de Hiperparámetros de LightGBM (CON Exógenas Podadas) ---")

        forecaster_optuna_args = {
            'regressor': LGBMRegressor(**lgbm_base_params),
            'lags': lags_a_utilizar,
            # Ahora pasamos directamente la lista de características de ventana fijas
            'window_features': fixed_window_features_for_optuna
        }

        forecaster_optuna = ForecasterRecursive(**forecaster_optuna_args)

        cv_search = TimeSeriesFold(
                        steps=model_params_config['lags'],
                        initial_train_size=len(y_train_opt),
                        refit=False,
                    )

        resultados_busqueda, frozen_trial = bayesian_search_forecaster(
                                                forecaster   = forecaster_optuna,
                                                y            = y_train_val_opt,
                                                exog         = exog_train_val_opt,
                                                cv           = cv_search,
                                                metric       = 'mean_absolute_error',
                                                search_space = search_space,
                                                n_trials     = n_trials_optuna,
                                                return_best  = True,
                                                verbose      = False,
                                                show_progress = True
                                            )

        logger.info("\nResultados de la búsqueda Bayesiana (CON exógenas podadas):\n%s", resultados_busqueda)

        best_params_regressor = resultados_busqueda.at[0, 'params']
        best_params_regressor = best_params_regressor | lgbm_base_params
        best_lags_found   = lags_a_utilizar

        logger.info(f"\nMejores hiperparámetros del regresor (CON exógenas podadas): {best_params_regressor}")
        logger.info(f"Lags utilizados (fijos): {best_lags_found}")
        logger.info(f"Mejor MAE de la búsqueda (CON exógenas podadas): {resultados_busqueda.at[0, 'mean_absolute_error']:.4f}")

        forecaster_for_final_model_setup_args = {
            'regressor': LGBMRegressor(**best_params_regressor),
            'lags': best_lags_found,
        }
        if fixed_window_features_for_optuna:
            forecaster_for_final_model_setup_args['window_features'] = fixed_window_features_for_optuna

        forecaster_for_final_model_setup = ForecasterRecursive(**forecaster_for_final_model_setup_args)

        return forecaster_for_final_model_setup, best_params_regressor, best_lags_found, fixed_window_features_for_optuna, resultados_busqueda.at[0, 'mean_absolute_error']


    (forecaster_dummy_for_params, best_params_regressor, best_lags_found,
     fixed_window_features_for_optuna, best_lgbm_mae_from_optuna_with_exog) = optimize_lgbm_with_exog_and_window_features(
        y_series=data['Demand'],
        exog_df=exog_final,
        fin_train=fin_train,
        fin_val=fin_val,
        n_windows_to_test=model_params_config['n_windows_to_test'],
        n_trials_optuna=model_params_config['n_trials_optuna'],
        lgbm_base_params=lgbm_base_params
    )

    # --- 8. Re-entrenando el modelo FINAL con Hiperparámetros Optimizados + TODAS las Exógenas Podadas ---
    logger.info("\n--- 8. Re-entrenando el modelo FINAL con Hiperparámetros Optimizados y TODAS las Exógenas Podadas ---")

    forecaster_final_args = {
        'regressor': LGBMRegressor(**best_params_regressor),
        'lags': best_lags_found,
    }

    if fixed_window_features_for_optuna:
        forecaster_final_args['window_features'] = fixed_window_features_for_optuna

    forecaster_final = ForecasterRecursive(**forecaster_final_args)

    logger.info("Entrenando el forecaster final (con exógenas y parámetros optimizados) en TRAIN+VAL...")

    try:
        final_exog_for_fit = exog_final.loc[:fin_val, selected_exog_cols]
        logger.info(f"Se usarán {len(selected_exog_cols)} variables exógenas, las mismas que fueron seleccionadas en la Sección 4.1.")

        forecaster_final.fit(y=data.loc[:fin_val, 'Demand'], exog=final_exog_for_fit)
        logger.info("Forecaster final (con exógenas y parámetros optimizados) entrenado.")

    except KeyError as e:
        logger.critical(f"ERROR: {e}")
        logger.critical("\nParece que una columna seleccionada para `exog` no se encuentra en el DataFrame `exog_final`.")
        logger.critical(f"Columnas seleccionadas para `selected_exog_cols`: {selected_exog_cols}")
        logger.critical(f"Columnas disponibles en `exog_final`: {exog_final.columns.tolist()}")
        logger.critical("Por favor, revisa la función `create_exogenous_features` y la lógica de selección inicial de exógenas para asegurar que la característica que falla esté presente en `full_exog_features_df_raw` si debe ser tratada como exógena.")
        raise

    # --- 9. Evaluación del modelo FINAL en el conjunto de Test ---
    cv_test_final = TimeSeriesFold(
        steps=model_params_config['lags'],
        initial_train_size=len(data.loc[:fin_val]),
        refit=True
    )

    logger.info("\n--- 9. Evaluando el modelo FINAL con Hiperparámetros Optimizados y TODAS las Exógenas Podadas en el conjunto de Test ---")
    try:
        missing_cols_backtest = [col for col in selected_exog_cols if col not in exog_final.columns]
        if missing_cols_backtest:
            raise KeyError(f"Las siguientes columnas seleccionadas para `exog` no se encuentran en `exog_final` para backtesting: {missing_cols_backtest}")

        final_exog_for_backtest = exog_final[selected_exog_cols]
        metric_final_model, predictions_final_model = backtesting_forecaster(
                                                                    forecaster  = forecaster_final,
                                                                    y           = data['Demand'],
                                                                    exog        = final_exog_for_backtest,
                                                                    cv           = cv_test_final,
                                                                    metric      = 'mean_absolute_error',
                                                                    verbose     = False,
                                                                    show_progress= True
                                                                )
        final_mae_model = metric_final_model.iloc[0, 0]
        logger.info(f"MAE final del modelo (backtesting en Test, con exógenas y parámetros optimizados): {final_mae_model:.4f}")
    except KeyError as e:
        logger.critical(f"ERROR en backtesting: {e}")
        logger.critical("\nParece que una columna seleccionada para `exog` no se encuentra en el DataFrame `exog_final` durante el backtesting.")
        logger.critical(f"Columnas seleccionadas para `selected_exog_cols`: {selected_exog_cols}")
        logger.critical(f"Columnas disponibles en `exog_final`: {exog_final.columns.tolist()}")
        logger.critical("Asegúrate de que las columnas exógenas necesarias estén presentes en `exog_final` para todo el período de backtesting.")
        raise

    # --- Guardar el modelo FINAL y el transformador polinómico ---
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(forecaster_final, MODEL_SAVE_PATH)
    logger.info(f"Modelo optimizado (con exógenas y parámetros optimizados) guardado en: {MODEL_SAVE_PATH}")

    if poly_transformer is not None:
        os.makedirs(os.path.dirname(POLY_TRANSFORMER_SAVE_PATH), exist_ok=True)
        joblib.dump(poly_transformer, POLY_TRANSFORMER_SAVE_PATH)
        logger.info(f"Transformador PolynomialFeatures guardado en: {POLY_TRANSFORMER_SAVE_PATH}")
    else:
        logger.warning("No se guardó el transformador PolynomialFeatures porque no fue instanciado o ajustado.")

    logger.info(f"\nMAE del modelo optimizado CON exógenas podadas (de Optuna): {best_lgbm_mae_from_optuna_with_exog:.4f}")
    logger.info(f"MAE del modelo optimizado CON exógenas (en Test): {final_mae_model:.4f}")


    # --- 10. Intervalos de Predicción ---
    logger.info("\n--- 10. Calculando y Evaluando Intervalos de Predicción ---")

    logger.info("Entrenando el forecaster final con residuos en muestra para intervalos de predicción...")
    try:
        missing_cols_residuals_fit = [col for col in selected_exog_cols if col not in exog_final.columns]
        if missing_cols_residuals_fit:
            raise KeyError(f"Las siguientes columnas seleccionadas para `exog` no se encuentran en `exog_final` para el entrenamiento de residuos: {missing_cols_residuals_fit}")

        forecaster_final.fit(
                    y = data.loc[:fin_val, 'Demand'],
                    exog = exog_final.loc[:fin_val, selected_exog_cols],
                    store_in_sample_residuals = True
                    )
        logger.info("Entrenamiento completado y residuos en muestra almacenados.")
    except KeyError as e:
        logger.critical(f"ERROR en entrenamiento para residuos: {e}")
        logger.critical("\nError al entrenar el forecaster final para calcular los residuos en muestra. Revisa las columnas exógenas.")
        raise

    logger.info("\nRealizando backtesting en el conjunto de VALIDACIÓN para obtener residuos out-sample...")
    cv_val_for_residuals = TimeSeriesFold(
        steps=model_params_config['lags'],
        initial_train_size=len(data.loc[:fin_train]),
        refit=False
    )

    try:
        missing_cols_residuals_backtest = [col for col in selected_exog_cols if col not in exog_final.columns]
        if missing_cols_residuals_backtest:
            raise KeyError(f"Las siguientes columnas seleccionadas para `exog` no se encuentran en `exog_final` para el backtesting de residuos: {missing_cols_residuals_backtest}")

        _, predicciones_val_for_residuals = backtesting_forecaster(
                                 forecaster = forecaster_final,
                                 y           = data.loc[:fin_val, 'Demand'],
                                 exog       = exog_final.loc[:fin_val, selected_exog_cols],
                                 cv         = cv_val_for_residuals,
                                 metric      = 'mean_absolute_error',
                                 verbose     = False,
                                 show_progress=True
        )
        logger.info("Backtesting en validación completado.")
    except KeyError as e:
        logger.critical(f"ERROR en backtesting para residuos: {e}")
        logger.critical("\nError al realizar backtesting en validación para obtener residuos out-sample. Revisa las columnas exógenas.")
        raise

    residuos = data.loc[predicciones_val_for_residuals.index, 'Demand'] - predicciones_val_for_residuals['pred']
    logger.info("\nDistribución de residuos out-sample:\n%s", pd.Series(np.where(residuos < 0, 'negative', 'positive')).value_counts())

    plt.rcParams.update({'font.size': 8})
    _ = plot_residuals(residuals=residuos, figsize=(10, 5))
    plt.title('Distribución de Residuos Out-sample')
    plt.savefig(os.path.join(PLOTS_DIR, 'residuals_distribution_plot.png'))
    logger.info(f"El gráfico de distribución de residuos se ha guardado en '{os.path.join(PLOTS_DIR, 'residuals_distribution_plot.png')}'.")
    plt.close()

    # La configuración de los intervalos se elige solo con la validación
    cobertura_objetivo = prediction_intervals_config['cobertura']
    validacion = pd.DataFrame({
        'pred': predicciones_val_for_residuals['pred'],
        'real': data.loc[predicciones_val_for_residuals.index, 'Demand']
    })
    config_intervalos, tabla_intervalos = elegir_configuracion(validacion, cobertura_objetivo)
    logger.info("\nConfiguraciones de intervalo comparadas en validación:\n%s", tabla_intervalos.round(3).to_string())
    logger.info(f"Configuración elegida: {config_intervalos}")

    real_test = data.loc[predictions_final_model.index, 'Demand']
    predictions_with_intervals = intervalos_adaptativos(
        predictions_final_model['pred'], real_test, validacion, cobertura_objetivo, **config_intervalos
    )
    resultado_intervalos = evaluar_intervalos(predictions_with_intervals, real_test, cobertura_objetivo)
    logger.info(f"Cobertura del intervalo de {cobertura_objetivo:.0%} en Test: {resultado_intervalos['cobertura']:.1%}")

    nominal_interval_level = round(100 * cobertura_objetivo)
    lower_bound_col_name = 'lower_bound'
    upper_bound_col_name = 'upper_bound'

    # Resumen de resultados en Test
    def errores(pred):
        e = (real_test - pred.loc[real_test.index]).abs()
        return {'MAE': float(e.mean()), 'MAPE': float((e / real_test).mean() * 100)}

    metricas = {
        'periodo_test_utc': [str(real_test.index.min()), str(real_test.index.max())],
        'horas': len(real_test),
        'repetir_dia_anterior': errores(baseline_predictions['pred']),
        'modelo': errores(predictions_final_model['pred']),
        'intervalo': {'objetivo': cobertura_objetivo, **resultado_intervalos, **config_intervalos},
        'variables': len(selected_exog_cols),
        'hiperparametros': {k: v for k, v in best_params_regressor.items() if k not in ('verbose', 'n_jobs')},
    }
    with open(os.path.join(PLOTS_DIR, '..', 'metricas.json'), 'w', encoding='utf-8') as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    predictions_with_intervals.assign(real=real_test).to_csv(os.path.join(PLOTS_DIR, '..', 'predicciones_test.csv'))
    validacion.to_csv(os.path.join(PLOTS_DIR, '..', 'predicciones_validacion.csv'))
    logger.info("\nResultados en Test:\n%s", json.dumps(metricas, indent=2, ensure_ascii=False))

    logger.info("\nVisualizando las predicciones con intervalos (primeros días del conjunto de test)...")
    start_plot_date = data_test.index.min()
    end_plot_date = data_test.index.min() + pd.Timedelta(days=7)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data.loc[start_plot_date:end_plot_date].index,
        y=data.loc[start_plot_date:end_plot_date, 'Demand'],
        mode='lines', name='Demanda Real', line=dict(color='blue')
    ))
    fig.add_trace(go.Scatter(
        x=predictions_with_intervals.loc[start_plot_date:end_plot_date].index,
        y=predictions_with_intervals.loc[start_plot_date:end_plot_date, 'pred'],
        mode='lines', name='Predicción', line=dict(color='red', dash='dot')
    ))
    if lower_bound_col_name in predictions_with_intervals.columns and upper_bound_col_name in predictions_with_intervals.columns:
        fig.add_trace(go.Scatter(
            x=predictions_with_intervals.loc[start_plot_date:end_plot_date].index,
            y=predictions_with_intervals.loc[start_plot_date:end_plot_date, lower_bound_col_name],
            mode='lines', name='Límite Inferior (5%)', line=dict(width=0), showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=predictions_with_intervals.loc[start_plot_date:end_plot_date].index,
            y=predictions_with_intervals.loc[start_plot_date:end_plot_date, upper_bound_col_name],
            mode='lines', name=f'Intervalo de Predicción ({nominal_interval_level}%)',
            fill='tonexty', fillcolor='rgba(255,165,0,0.2)', line=dict(width=0)
        ))
    else:
        logger.warning("No se pudieron añadir los límites de intervalo al gráfico Plotly debido a columnas faltantes.")

    fig.update_layout(
        title='Predicciones de Demanda con Intervalos (Conjunto de Test - 1 Semana)',
        xaxis_title='Fecha', yaxis_title='Demanda', hovermode='x unified'
    )
    plot_intervals_filename = os.path.join(PLOTS_DIR, 'prediction_intervals_plot.html')
    fig.write_html(plot_intervals_filename)
    logger.info(f"El gráfico interactivo de predicciones con intervalos se ha guardado en '{plot_intervals_filename}'.")


    # --- 11. Explicabilidad del Modelo ---
    logger.info("\n--- 11. Iniciando el análisis de Explicabilidad del Modelo ---")

    logger.info("\nCalculando la Importancia de las Características (Feature Importances)...")
    feature_importances = forecaster_final.get_feature_importances()

    logger.info("\nImportancia de las Características:\n%s", feature_importances.head(10))

    plt.figure(figsize=(10, 6))
    feature_importances.head(15).plot(kind='barh')
    plt.title('Top 15 Importancia de las Características')
    plt.xlabel('Importancia')
    plt.ylabel('Característica')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt_feature_importance_filename = os.path.join(PLOTS_DIR, 'feature_importances_plot.png')
    plt.savefig(plt_feature_importance_filename)
    logger.info(f"El gráfico de importancia de características se ha guardado en '{plt_feature_importance_filename}'.")
    plt.close()

    # SHAP Values
    logger.info("\nPreparando datos para el cálculo de SHAP Values...")
    X_train_shap, y_train_shap = forecaster_final.create_train_X_y(
                           y    = data.loc[:fin_val, 'Demand'],
                           exog = exog_final.loc[:fin_val, selected_exog_cols]
                       )
    X_train_shap = X_train_shap.dropna()


    explainer = shap.TreeExplainer(forecaster_final.regressor)

    rng = np.random.default_rng(seed=model_params_config['random_state'])
    sample_size = int(len(X_train_shap) * 0.1)
    if sample_size == 0 and len(X_train_shap) > 0:
        sample_size = 1

    if len(X_train_shap) > 0:
        sample = rng.choice(X_train_shap.index, size=min(sample_size, len(X_train_shap)), replace=False)
        X_train_sample = X_train_shap.loc[sample, :]

        logger.info(f"Calculando SHAP values en una muestra de {len(X_train_sample)} observaciones...")
        shap_values = explainer.shap_values(X_train_sample)

        if isinstance(shap_values, list):
            shap.summary_plot(shap_values[0], X_train_sample, max_display=10, show=False)
        else:
            shap.summary_plot(shap_values, X_train_sample, max_display=10, show=False)

        fig, ax = plt.gcf(), plt.gca()
        ax.set_title('SHAP Summary Plot (Top 10 Predictores)')
        ax.tick_params(labelsize=8)
        fig.set_size_inches(8, 4.5)
        plt.tight_layout()
        plt_shap_summary_filename = os.path.join(PLOTS_DIR, 'shap_summary_plot.png')
        plt.savefig(plt_shap_summary_filename)
        logger.info(f"El gráfico SHAP Summary Plot se ha guardado en '{plt_shap_summary_filename}'.")
        plt.close()

        logger.info("\nAnálisis de explicabilidad completado.")
    else:
        logger.warning("Advertencia: No hay datos de entrenamiento suficientes para calcular SHAP values.")

    logger.info("\n--- Proceso de modelado y evaluación finalizado ---")
