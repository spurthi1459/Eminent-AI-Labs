import logging


def setup_logging():
    """
    Call once at app startup to configure the root logger.
    basicConfig is a no-op if called again — centralizing it
    here ensures it only runs once.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )


def get_logger(name: str = "transaction_processor") -> logging.Logger:
    return logging.getLogger(name)