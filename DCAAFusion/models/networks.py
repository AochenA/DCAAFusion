import functools
import logging
import torch
import torch.nn as nn
from torch.nn import init
logger = logging.getLogger('base')
from models.fs_modules.fs_head import Fusion_Head
####################
# initialize
####################
def weights_init_normal(m, std=0.02):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0.0, std)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.normal_(m.weight.data, 1.0, std)  # BN also uses norm
        init.constant_(m.bias.data, 0.0)


def weights_init_kaiming(m, scale=1):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.weight.data *= scale
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('Linear') != -1:
        init.orthogonal_(m.weight.data, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm2d') != -1:
        init.constant_(m.weight.data, 1.0)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type='kaiming', scale=1, std=0.02):
    # scale for 'kaiming', std for 'normal'.
    logger.info('Initialization method [{:s}]'.format(init_type))
    if init_type == 'normal':
        weights_init_normal_ = functools.partial(weights_init_normal, std=std)
        net.apply(weights_init_normal_)
    elif init_type == 'kaiming':
        weights_init_kaiming_ = functools.partial(
            weights_init_kaiming, scale=scale)
        net.apply(weights_init_kaiming_)
    elif init_type == 'orthogonal':
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError(
            'initialization method [{:s}] not implemented'.format(init_type))


####################
# define network
####################
# Generator
def define_G(opt):
    model_opt = opt['model']
    if model_opt['which_model_G'] == 'sr3':
        from .sr3_modules import diffusion, unet
    if ('norm_groups' not in model_opt['unet']) or model_opt['unet']['norm_groups'] is None:
        model_opt['unet']['norm_groups'] = 32
    model = unet.UNet(
        dim=model_opt['unet']['dim'],
        input_channels=model_opt['unet']['input_channels'],
        out_channels=model_opt['unet_denoising']['out_channels'],
        dim_mults=model_opt['unet_denoising']['dim_mults'],
        resnet_block_groups=model_opt['unet_denoising']['resnet_block_groups'],
        learned_sinusoidal_dim=model_opt['unet_denoising']['learned_sinusoidal_dim'],
    )

    netG = diffusion.GaussianDiffusion(
        model,
        image_size_w=model_opt['diffusion']['image_size_w'],
        image_size_h=model_opt['diffusion']['image_size_h'],
        channels=model_opt['diffusion']['channels'],
        loss_type=model_opt['diffusion']['loss'],    # L1 or L2
        conditional=model_opt['diffusion']['conditional'],
        schedule_opt=model_opt['beta_schedule']['train'],
        is_concat=model_opt['diffusion']['is_concat']
    )
    if opt['phase'] == 'train':
        # init_weights(netG, init_type='kaiming', scale=0.1)
        init_weights(netG, init_type='orthogonal')
    if opt['gpu_ids'] and opt['distributed']:
        assert torch.cuda.is_available()
        print("Distributed training")
        netG = nn.DataParallel(netG)
    return netG


# Fusion  Network
def define_DFFM(config):
    # df_model_opt = opt['model_df']
    # diffusion_model_opt = opt['model']
    # Define change detection network head
    netDF = Fusion_Head(feat_scales=config.model_df.feat_scales,
                       out_channels=config.model_df.out_channels,
                       inner_channel=config.model_vi.ch,
                       channel_multiplier=config.model_vi.ch_mult,
                       # channel_multiplier=config.model_df.ch_mult,
                       time_steps=config.model_df.t,
                       img_size=config.model_df.output_cm_size)

    # Initialize the change detection head if it is 'train' phase
    if config.phase == 'train':
        # Try different initialization methods
        # init_weights(netG, init_type='kaiming', scale=0.1)
        init_weights(netDF, init_type='orthogonal')
    if config.gpu_ids:
        assert torch.cuda.is_available()
        netDF = nn.DataParallel(netDF)

    return netDF

