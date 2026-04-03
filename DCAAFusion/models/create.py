import logging
logger = logging.getLogger('base')

def create_fusion_model(config):
    from .Fusion_model import DFFM as M
    m = M(config)
    logger.info('Fusion Model [{:s}] is created.'.format(m.__class__.__name__))
    return m
