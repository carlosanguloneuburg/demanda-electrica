# app/utils/data_loader.py

import pandas as pd
import os
import logging # Importar logging

logger = logging.getLogger(__name__) # __name__ hace que el logger se llame 'app.utils.data_loader'

def load_raw_data(path: str) -> pd.DataFrame:
    """
    Carga los datos brutos desde un archivo CSV.
    Asume que la primera columna es la fecha/hora y es el índice,
    y que está en formato 'YYYY-MM-DT HH:MM:SSZ'.

    Parameters
    ----------
    path : str
        Ruta al archivo CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame con los datos cargados y el índice configurado como datetime.
    """
    try:
        data = pd.read_csv(
            path,
            index_col=0,
            parse_dates=True,
            date_format="%Y-%m-%dT%H:%M:%SZ"
        )
        logger.info(f"Datos cargados exitosamente desde {path}")
        return data
    except FileNotFoundError:
        logger.error(f"Error: El archivo no se encontró en la ruta {path}")
        raise
    except Exception as e:
        logger.error(f"Error al cargar los datos: {e}")
        raise

if __name__ == '__main__':
    # Ejemplo de uso (solo para prueba)
    from dotenv import load_dotenv
    import os

    load_dotenv()
    data_path = os.getenv("DATA_PATH")

    # Configurar logging para el script de prueba (normalmente esto lo haría el 'main' o el orquestador)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    if data_path:
        try:
            df = load_raw_data(data_path)
            logger.info("\nDatos cargados correctamente (ejemplo):")
            logger.info(df.head())
            logger.info(f"\nTipo de índice: {type(df.index)}")
            logger.info(f"Primer valor del índice: {df.index[0]}")
        except Exception as e:
            logger.error(f"\nFalló la carga de ejemplo: {e}")
    else:
        logger.warning("La variable de entorno DATA_PATH no está configurada para la prueba del data_loader.")
