# run_training.py
import yaml
import os
import logging
from dotenv import load_dotenv

# Importa la función principal de tu script de entrenamiento modularizado
from scripts.train_model import run_training_pipeline

def setup_logging(level: str, log_format: str):
    """Configura el logging para el script de ejecución."""
    logging.basicConfig(level=getattr(logging, level.upper()), format=log_format)
    return logging.getLogger("run_training_script")

def main():
    """
    Función principal para cargar configuraciones y ejecutar el pipeline de entrenamiento.
    """
    # Cargar variables de entorno
    load_dotenv()

    # Cargar configuraciones desde config.yaml
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print("ERROR CRÍTICO: No se encontró el archivo 'config.yaml'. Asegúrate de que esté en la raíz del proyecto.")
        exit(1)
    except yaml.YAMLError as e:
        print(f"ERROR CRÍTICO: Error al parsear 'config.yaml': {e}")
        exit(1)

    # Configurar logging utilizando la configuración del archivo
    log_level = config.get('logging', {}).get('level', 'INFO')
    log_format = config.get('logging', {}).get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = setup_logging(log_level, log_format)

    logger.info("Configuraciones cargadas exitosamente.")
    
    # Sobrescribir paths desde variables de entorno si existen (opcional, pero buena práctica)
    if os.getenv("DATA_PATH"):
        config['paths']['data_path'] = os.getenv("DATA_PATH")
        logger.info(f"Ruta de datos sobrescrita por variable de entorno: {config['paths']['data_path']}")
    
    # Validar que DATA_PATH esté configurado
    if not config['paths']['data_path']:
        logger.critical("La ruta de datos (data_path) no está configurada en config.yaml ni en la variable de entorno DATA_PATH.")
        exit(1)

    try:
        # Ejecutar el pipeline de entrenamiento con las configuraciones
        run_training_pipeline(config)
        logger.info("Pipeline de entrenamiento completado con éxito.")
    except Exception as e:
        logger.critical(f"El pipeline de entrenamiento falló: {e}", exc_info=True)
        exit(1)

if __name__ == "__main__":
    # Asegúrate de instalar pyyaml: pip install pyyaml
    main()
