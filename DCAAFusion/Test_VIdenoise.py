import argparse
import os
import yaml
import torch
import torch.utils.data
import numpy as np
import datasets
from models import DenoisingDiffusion


def parse_args_and_config():
    parser = argparse.ArgumentParser(description='Training Patch-Based Denoising Diffusion Models')
    parser.add_argument("--config", type=str, default='Test_vi.yml', help="Path to the config file")
    parser.add_argument("--phase", type=str, default='train', help="val(generation)")
    parser.add_argument('--resume', default='experiments/VIS_Denoise/best_VIS.pth', type=str,help='Path for the diffusion model checkpoint to load for evaluation')
    parser.add_argument("--data_dir", type=str, default='data/LLVIP/val', help="root data path")  
    parser.add_argument("--sampling_timesteps", type=int, default=5, help="Number of implicit sampling steps for validation image patches")
    parser.add_argument('--seed', default=61, type=int, metavar='N', help='Seed for initializing training (default: 61)')    
    parser.add_argument('-gpu', '--gpu_ids', type=str, default="0")
    # parser.add_argument('--name', type=str, default='Fusion_DPCM', help='folder name to save outputs')
    parser.add_argument('--image_folder', type=str, default='VIS_test', help='Path to the folder where images are stored')
    args = parser.parse_args()

    with open(os.path.join("configs", args.config), "r") as f:
        config = yaml.safe_load(f)
    new_config = dict2namespace(config)
    return args, new_config


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def main():
    args, config = parse_args_and_config()
    # setup device to run
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print("Using device: {}".format(device))
    config.device = device
    
    if config.data.type == 'Denoise':
        from models import DenoisingDiffusion as DenoisingDiffusion_Fusion
    # set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    # data loading
    print("=> using dataset '{}'".format(config.data.dataset))
    DATASET = datasets.__dict__[config.data.dataset](config)
    # train_loader, val_loader= DATASET.get_loaders()
    val_loader = DATASET.get_test_loaders(parse_patches=False, phase='test', data_dir=args.data_dir)

    # create model
    print("=> creating denoising-diffusion model...")
    diffusion = DenoisingDiffusion_Fusion(args, config)
    diffusion.sample_validation(val_loader)
    # fe, fd=diffusion.get_feats(val_loader)
    # # 打印 fe 和 fd 的类型和形状
    # print("Type of fe:", type(fe))
    # for idx, item in enumerate(fe):
    #     print(f"Element {idx}: Type={type(item)}")
    #     if hasattr(item, 'shape'):
    #         print(f"Element {idx}: Shape={item.shape}")
    #     else:
    #         print(f"Element {idx}: No shape attribute")

    # print("Type of fd:", type(fd))
    # for idx, item in enumerate(fd):
    #     print(f"Element {idx}: Type={type(item)}")
    #     if hasattr(item, 'shape'):
    #         print(f"Element {idx}: Shape={item.shape}")
    #     else:
    #         print(f"Element {idx}: No shape attribute")



if __name__ == "__main__":
    main()
