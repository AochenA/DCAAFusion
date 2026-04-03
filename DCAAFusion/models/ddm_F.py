import os
import time
import glob
import numpy as np
import tqdm
import math
import torch
import torch.nn as nn
import torch.utils.data as data
import torch.backends.cudnn as cudnn
import utils
from models import create
import core.logger as Logger
import core.metrics as Metrics
from models.unet import DiffusionUNet_ir
from models.unet import DiffusionUNet_vi
# from models.unet import DiffusionUNet_F
from utils import FeatureFusionPerPair
from utils import fuse_features

# from models.unet import DiffusionUNet1

import cv2

# This script is adapted from the following repositories
# https://github.com/ermongroup/ddim
# https://github.com/bahjat-kawar/ddrm


def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class EMAHelper(object):
    def __init__(self, mu=0.9999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (1. - self.mu) * param.data + self.mu * self.shadow[name].data

    def ema(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
            module_copy = type(inner_module)(inner_module.config).to(inner_module.config.device)
            module_copy.load_state_dict(inner_module.state_dict())
            module_copy = nn.DataParallel(module_copy)
        else:
            module_copy = type(module)(module.config).to(module.config.device)
            module_copy.load_state_dict(module.state_dict())
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = state_dict


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas

# def save_feature_map_cv2(feature_map, idx, save_dir, sublist_idx):
#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)  # 确保目录存在

#     # 假设 feature_map 是一个四维张量 [1, C, H, W] 或三维张量 [C, H, W]
#     if feature_map.dim() == 4 and feature_map.size(0) == 1:
#         feature_map = feature_map.squeeze(0)  # 如果有批量维度，去除之

#     # 计算通道的平均值作为可视化的依据
#     if feature_map.shape[0] > 1:
#         feature_map_np = feature_map.mean(dim=0).detach().cpu().numpy()  # 在通道上取平均并安全转换为numpy数组
#     else:
#         feature_map_np = feature_map.squeeze(0).detach().cpu().numpy()  # 如果只有一个通道，直接使用

#     # 归一化处理
#     feature_map_np = (feature_map_np - feature_map_np.min()) / (feature_map_np.max() - feature_map_np.min()) * 255
#     feature_map_np = feature_map_np.astype(np.uint8)

#     # 使用 OpenCV 保存图像
#     cv2.imwrite(os.path.join(save_dir, f'feature_map_{sublist_idx+1}_{idx+1}.png'), feature_map_np)

def save_feature_map_cv2(feature_map, idx, save_dir, sublist_idx):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)  # 确保目录存在

    # 假设 feature_map 是一个四维张量 [1, C, H, W] 或三维张量 [C, H, W]
    if feature_map.dim() == 4 and feature_map.size(0) == 1:
        feature_map = feature_map.squeeze(0)  # 如果有批量维度，去除之

    # 对于超过一个通道的特征图，可以选择如何转换为RGB
    if feature_map.shape[0] > 1:
        # 使用3个最重要的通道作为RGB，例如可以使用方差最大的三个通道
        variances = feature_map.var(dim=(1, 2))  # 计算每个通道的方差
        important_channels = variances.topk(3).indices  # 获取方差最大的三个通道的索引
        feature_map_rgb = feature_map[important_channels, :, :]  # 使用这三个通道作为RGB通道
        feature_map_np = feature_map_rgb.permute(1, 2, 0).detach().cpu().numpy()  # 重排顺序为 [H, W, C]
    else:
        # 如果只有一个通道，复制这个通道三次形成RGB
        feature_map_np = feature_map.squeeze(0).detach().cpu().numpy()  # 如果只有一个通道，直接使用
        feature_map_np = np.stack([feature_map_np]*3, axis=-1)  # 复制三次

    # 归一化处理并转换为uint8
    feature_map_np = (feature_map_np - feature_map_np.min()) / (feature_map_np.max() - feature_map_np.min()) * 255
    feature_map_np = feature_map_np.astype(np.uint8)

    # 使用 OpenCV 保存图像
    cv2.imwrite(os.path.join(save_dir, f'feature_map_{sublist_idx+1}_{idx+1}.png'), feature_map_np)



def save_feature_maps(feature_maps, folder_path="/root/lanyun-tmp/DRMF/F_M/feature_map"):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    
    for idx, fm in enumerate(feature_maps):
        # 选择第一个通道的特征图进行可视化，确保有内容
        if fm.size(1) > 0:
            feature_map = fm[0, 0].detach().cpu().numpy()
            
            # 将特征图从[-1, 1]调整到[0, 1]
            normalized_fm = (feature_map + 1) / 2
            
            # 将特征图的值规范到0-255范围内
            normalized_fm = cv2.normalize(normalized_fm, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
            normalized_fm = np.uint8(normalized_fm)
            
            # 使用OpenCV保存图像
            cv2.imwrite(os.path.join(folder_path, f'feature_map_{idx+1}.png'), normalized_fm)

class Fusion_DenoisingDiffusion(object):
    def __init__(self, args, config):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device

        # self.model_F = DiffusionUNet_F(config)
        # self.model_F.to(self.device)
        
        # self.model = Fusion_Head(config)
        self.model_vi = DiffusionUNet_vi(config)
        # self.model_vi = torch.nn.DataParallel(self.model_vi)
        self.model_vi.to(self.device)
        self.model_ir = DiffusionUNet_ir(config)
        # self.model_ir = torch.nn.DataParallel(self.model_ir) 
        self.model_ir.to(self.device)

        self.ema_helper = EMAHelper()
        # self.ema_helper.register(self.model)

        # self.optimizer = utils.optimize.get_optimizer(self.config, self.model.parameters())
        self.start_epoch, self.step = 0, 0
        self.step_ir, step_vi = 0, 0
        

        betas = get_beta_schedule(
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )

        betas = self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = betas.shape[0]

    def load_ddm_ckpt(self, load_path, ema=False):
        # print('checkpoint path:', load_path)
        def remove_module_prefix(state_dict):
            # 如果有 'module.' 前缀，去掉它
            return {k.replace('module.', ''): v for k, v in state_dict.items()}
        checkpoint_ir = utils.logging.load_checkpoint(load_path, None)   
        self.model_F.load_state_dict(remove_module_prefix(checkpoint_ir['state_dict']), strict=True)
        self.step_ir = checkpoint_ir['step']
        
    def load_ddm_irckpt(self, load_path, ema=False):
        # print('checkpoint path:', load_path)
        def remove_module_prefix(state_dict):
            # 如果有 'module.' 前缀，去掉它
            return {k.replace('module.', ''): v for k, v in state_dict.items()}
        checkpoint_ir = utils.logging.load_checkpoint(load_path, None)   
        self.model_ir.load_state_dict(remove_module_prefix(checkpoint_ir['state_dict']), strict=True)
        self.step_ir = checkpoint_ir['step']
        # print("=> loaded checkpoint '{}' (epoch {}, step {})".format(load_path, checkpoint_ir['epoch'], self.step_ir))
        
    def load_ddm_vickpt(self, load_path, ema=False):
        # print('checkpoint path:', load_path)
        def remove_module_prefix(state_dict):
            # 如果有 'module.' 前缀，去掉它
            return {k.replace('module.', ''): v for k, v in state_dict.items()}
        checkpoint_vi = utils.logging.load_checkpoint(load_path, None)         
        self.model_vi.load_state_dict(remove_module_prefix(checkpoint_vi['state_dict']), strict=True)
        self.step_vi = checkpoint_vi['step']
        # print("=> loaded checkpoint '{}' (epoch {}, step {})".format(load_path, checkpoint_vi['epoch'], self.step_vi))
        

    def train(self, DATASET,config):
        cudnn.benchmark = True
        # Logger.setup_logger(None, config.path.log,'train', level=logging.INFO, screen=True)
        # Logger.setup_logger('test', config.path.log, 'test', level=logging.INFO)
        # logger = logging.getLogger('base')
        # logger.info(Logger.dict2str(self.sconfig))
        fussion_net = create.create_fusion_model(self.config)
        n_epoch = config.training.n_epoch
        best_mF1 = 0.0
        best_l_all = float('inf')  # 初始化最优的l_all值为正无穷
        start_epoch = 0
        if config.phase == 'train':
            for current_epoch in range(start_epoch, n_epoch):
                train_result_path = '{}/train/{}'.format(config.path.results, current_epoch)
                os.makedirs(train_result_path, exist_ok=True)

                # train_irloader, train_viloader, val_irloader, val_viloader = DATASET.get_loaders()
                #  train_irloader中第一个批次的数据为列表, 列表内第一个元素是torch张量:Element 0: Type: <class 'torch.Tensor'>, Shape: torch.Size([1, 1, 2, 128, 128])
                #  第二个原始是一个列表，列表内含有一个元素,是一个字符串类型
                
                # irloader, viloader = DATASET.get_trainloaders()
                #  irloader中第一个批次的数据为列表, 列表内第一个元素是字典: Key: ir, Type: <class 'torch.Tensor'>, Shape: torch.Size([1, 1, 1, 128, 128])
                #  第二个元素是一个列表，列表内含有一个元素,是一个字符串类型  Content: 00003N.png
                # train_loader, train_Floader, val_loader = DATASET.get_loaders()
                train_loader, val_loader = DATASET.get_loaders()

                # batch_data = next(iter(train_Floader))
                # for key, value in batch_data[0].items():
                #     print(f"Key: {key}, Type: {type(value)}, Content: {value.shape if isinstance(value, torch.Tensor) else value}")
                # list_data = batch_data[1]
                # print(f"Number of items in the list: {len(list_data)}")
                # for index, item in enumerate(list_data):
                #     print(f"Index {index}: Type={type(item)}, Content={item}")
                # data_tensor = first_batch[0]
                # data_list = first_batch[1]
                # print("Shape of data tensor:", data_tensor.shape)
                # print("Number of items in the list:", len(data_list))
                # print("Content of the list:")
                # for index, item in enumerate(data_list):
                #     print(f"Index {index}: Type={type(item)}")
                #     if hasattr(item, 'shape'):
                #         print(f"  - Shape: {item.shape}")
                #     else:
                #         print(f"  - Content: {item}")

                message = 'lr: %0.7f\n \n' % fussion_net.optDF.param_groups[0]['lr']
                print(message)

                epoch_l_all_values = []
                
                # for current_step, ((denoise_data, _), (train_data, _)) in enumerate(zip(train_loader, train_Floader)):
                for current_step, (denoise_data, _) in enumerate(train_loader):
                    denoise_data = denoise_data.flatten(start_dim=0, end_dim=1) if denoise_data.ndim == 5 else denoise_data
                    # fds = Fusion_DenoisingDiffusion.get_feats(self, denoise_data)
                    fds = []
                # for current_step, ((train_ir_data, _), (train_vi_data, _)) in enumerate(zip(train_irloader, train_viloader)):
                    # print("denoise_data type:", type(denoise_data))
                    # print("denoise_data shape:", denoise_data.shape)
                    fd_ir = Fusion_DenoisingDiffusion.get_irfeats(self, denoise_data)
                    # print("fd_ir typeeee", type(fd_ir))
                    # print("fd_ir len", len(fd_ir))
                    # save_feature_maps(fd_ir[4], "/root/lanyun-tmp/DRMF/F_M/ir_map")
                    
                    fd_vi = Fusion_DenoisingDiffusion.get_vifeats(self, denoise_data)
                    
                    # print("fd_vi typeeee", type(fd_vi))
                    # print("fd_vi len", len(fd_vi))
                    # save_feature_maps(fd_vi[4], "/root/lanyun-tmp/DRMF/F_M/vi_map")
                    # fusion_module = FeatureFusionPerPair()
                    # fused_feat = fusion_module(fd_ir, fd_vi)
                    
                    fds = fuse_features(fd_ir, fd_vi)
                    
                    # for idx, elem in enumerate(fd_ir):
                    #     print(f"Type of element {idx+1}: {type(elem)}")
                    #     print(f"Number of tensors in element {idx+1}: {len(elem)}")
                    #     for tensor_idx, tensor in enumerate(elem):
                    #         print(f"Shape of tensor {tensor_idx+1} in element {idx+1}: {tensor.shape}")
                    # for idx, elem in enumerate(fd_vi):
                    #     print(f"Type of element {idx+1}: {type(elem)}")
                    #     print(f"Number of tensors in element {idx+1}: {len(elem)}")
                    #     for tensor_idx, tensor in enumerate(elem):
                    #         print(f"Shape of tensor {tensor_idx+1} in element {idx+1}: {tensor.shape}")
                    # for idx, elem in enumerate(fds):
                    #     print(f"Type of element {idx+1}: {type(elem)}")
                    #     print(f"Number of tensors in element {idx+1}: {len(elem)}")
                    #     for tensor_idx, tensor in enumerate(elem):
                    #         print(f"Shape of tensor {tensor_idx+1} in element {idx+1}: {tensor.shape}")
                    # for i in range(len(fd_ir)):  # 遍历 fd_ir 和 fd_vi 中的每个元素
                    #     ir_list = fd_ir[i]  # 获取 fd_ir 中的第 i 个元素，类型为 list
                    #     vi_list = fd_vi[i]  # 获取 fd_vi 中的第 i 个元素，类型为 list
                    #     combined_list = []
                    #     for ir_tensor, vi_tensor in zip(ir_list, vi_list):
                    #     # 拼接两个张量
                    #         combined_tensor = torch.cat([ir_tensor, vi_tensor], dim=1)  # 沿通道维度拼接
                    #         combined_list.append(combined_tensor)
                    #     fds.append(combined_list)
                    
                    # fds = []
                    # for t in config.model_df.t:
                    #     fd_ir = Fusion_DenoisingDiffusion.get_irfeats(self, denoise_data)
                    #     fd_vi = Fusion_DenoisingDiffusion.get_vifeats(self, denoise_data)
                    #     fusion_module = FeatureFusionPerPair()
                    #     fused_feat = fusion_module(fd_ir, fd_vi)
                    #     fds.append(fused_feat)
                    #     fds.append(fd_vi)
                    
                    #     print("Number of elements in 'fds':", len(fds))
                    #     for idx, item in enumerate(fds):
                    #         print(f"Element {idx}: Type={type(item)}")
                    #         if hasattr(item, 'shape'):
                    #             print(f"Element {idx}: Shape={item.shape}")
                    #         else:
                    #             print(f"Element {idx}: No shape attribute")
                    # print("Type of fds:", type(fds))
                    # print("Number of lists in fds:", len(fds))
                    # for idx, sublist in enumerate(fds):
                    #     print(f"List {idx}:")
                    #     print("  Number of elements:", len(sublist))
                    #     for element in sublist:
                    #         if isinstance(element, torch.Tensor):
                    #             print(f"    Element type: {type(element)}, Shape: {element.shape}")
                    #         else:
                    #             print(f"    Element type: {type(element)}")

                    #假设 fds 包含了你需要的特征图
                    # for sublist_idx, sublist in enumerate(fds):
                    #     for idx, feature in enumerate(sublist):
                    #         if isinstance(feature, torch.Tensor):
                    #             print(f"Saving Feature Map {idx+1}/{len(sublist)} with shape {feature.shape[1:]} from list {sublist_idx+1}")
                    #             save_feature_map_cv2(feature, idx, "/root/lanyun-tmp/DRMF/feature_map", sublist_idx)
                    #         else:
                    #             print(f"Skipping non-Tensor item at index {idx}, which is a {type(feature)} in list {sublist_idx+1}")
                    # print("fds type:", type(fds))
                    # print("Number of elements in fds:", len(fds))
                    # for i, sublist in enumerate(fds):
                    #     print(f"Element {i}: Type={type(sublist)}")
                    #     print(f"Number of sub-elements in Element {i}: {len(sublist)}")
                    #     for j, tensor in enumerate(sublist):
                    #         if isinstance(tensor, torch.Tensor):
                    #             print(f"Sub-element {j} in Element {i}: Shape={tensor.shape}")
                    #         else:
                    #             print(f"Sub-element {j} in Element {i}: Type={type(tensor)} (not a tensor)") 
                    # print(f"train_data 类型: {type(train_data)}")
                    # print(f"train_data 长度: {len(train_data)}")
                    # for key, value in train_data.items():
                    #     if isinstance(value, torch.Tensor):
                    #         print(f"键: {key}, 张量形状: {value.shape}")
                    #     else:
                    #         print(f"键: {key}, 值: {value}")

                    # save_feature_maps(fused_feat[4], "/root/lanyun-tmp/DRMF/F_M/fusion_map")
                    # break
                
                    # for sublist_idx, sublist in enumerate(fd_ir):
                    #     for idx, feature in enumerate(sublist):
                    #         if isinstance(feature, torch.Tensor):
                    #             print(f"Saving Feature Map {idx+1}/{len(sublist)} with shape {feature.shape[1:]} from list {sublist_idx+1}")
                    #             save_feature_map_cv2(feature, idx, "/root/lanyun-tmp/DRMF_new/feature/ir", sublist_idx)
                    #         else:
                    #             print(f"Skipping non-Tensor item at index {idx}, which is a {type(feature)} in list {sublist_idx+1}")
                    # for sublist_idx, sublist in enumerate(fd_vi):
                    #     for idx, feature in enumerate(sublist):
                    #         if isinstance(feature, torch.Tensor):
                    #             print(f"Saving Feature Map {idx+1}/{len(sublist)} with shape {feature.shape[1:]} from list {sublist_idx+1}")
                    #             save_feature_map_cv2(feature, idx, "/root/lanyun-tmp/DRMF_new/feature/vi", sublist_idx)
                    #         else:
                    #             print(f"Skipping non-Tensor item at index {idx}, which is a {type(feature)} in list {sublist_idx+1}")
                    # for sublist_idx, sublist in enumerate(fds):
                    #     for idx, feature in enumerate(sublist):
                    #         if isinstance(feature, torch.Tensor):
                    #             print(f"Saving Feature Map {idx+1}/{len(sublist)} with shape {feature.shape[1:]} from list {sublist_idx+1}")
                    #             save_feature_map_cv2(feature, idx, "/root/lanyun-tmp/DRMF_new/feature/fusion", sublist_idx)
                    #         else:
                    #             print(f"Skipping non-Tensor item at index {idx}, which is a {type(feature)} in list {sublist_idx+1}")
    
                    
                    # save_feature_maps(fd_vi[4], "/root/lanyun-tmp/DRMF_Denoise/vi_feature")
                    # print("fused_feat typeeeee", type(fused_feat))
                    # print("fused_feat lennnnn", len(fused_feat))
                    denoise_data = data_transform(denoise_data)
                    fussion_net.feed_data(fds, denoise_data)
                    fussion_net.optimize_parameters()    
                    if current_step % config.training.train_print_freq == 0:
                        fussion_net.update_loss()         
                        logs = fussion_net.get_current_log()
                        epoch_l_all_values.append(logs['l_all'])
                        message = '[Training FS]. epoch: [%d/%d]. Itter: [%d/%d], ' \
                                  'All_loss: %.5f,Intensity_loss: %.5f, Grad_loss: %.5f, color_loss: %.5f' % \
                                  (current_epoch, n_epoch - 1, current_step, len(train_loader), logs['l_all'],
                                  logs['l_in'], logs['l_grad'], logs['l_color'])
                        print(message)
                        
                visuals = fussion_net.get_current_visuals()
                # print("Shape of pred_rgb:", visuals['pred_rgb'].shape)
                # print("Shape of gt_vis:", visuals['gt_vis'].shape)
                # print("Shape of gt_ir before repeat:", visuals['gt_ir'].shape)
                grid_img = torch.cat((visuals['pred_rgb'].detach(),
                                      visuals['gt_vis'],
                                      visuals['gt_ir'].repeat(1, 3, 1, 1)), dim=0)
                grid_img = Metrics.tensor2img(grid_img)
                Metrics.save_img(grid_img, '{}/img_fused_e{}_b{}.png'.format(train_result_path,
                                                                             current_epoch,
                                                                             current_step))

                if (current_epoch > 1) & ((current_epoch+1) % 10 == 0):
                    fussion_net.save_network(current_epoch)
                    # fussion_net.save_network(current_epoch,is_best_model=True)
                min_l_all_in_epoch = min(epoch_l_all_values)
                if min_l_all_in_epoch < best_l_all:
                    best_l_all = min_l_all_in_epoch
                    print(f"New best l_all: {best_l_all} at epoch {current_epoch}")
                    fussion_net.save_network(current_epoch, is_best_model=True)
                    

            fussion_net._update_lr_schedulers()
            # logger.info('End of fusion training.')
            print("End of fusion training.")
            fussion_net.save_network(current_epoch)


    def get_feats(self, train_data):
        self.load_ddm_ckpt(self.args.resume_F)
        self.model_F.eval()
        # fd_s = []
        with torch.no_grad():
            # for i, (x, y) in enumerate(train_ir_data):
            #     x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            x = train_data.flatten(start_dim=0, end_dim=1) if train_data.ndim == 5 else train_data
            n = x.size(0)
            x0 = x[:, :4, :, :].to(self.device)
            x0 = data_transform(x0)
            x_cond = x[:, 4:, :, :].to(self.device)
            x_cond = data_transform(x_cond)
            x = torch.randn(n, 4, self.config.data.image_size, self.config.data.image_size, device=self.device)
            fds = self.feats(x0, x_cond, x, feat_need=True)
        return fds
        
    def feats(self, x0, x_cond, x, last=True, patch_locs=None, patch_size=None, feat_need=False):
        skip = (self.config.diffusion.num_diffusion_timesteps // 40) // self.args.sampling_timesteps
        seq = range(0, (self.config.diffusion.num_diffusion_timesteps // 40), skip)
        fds = utils.sampling.generalized_steps(x, x_cond, x, seq, self.model_F, self.betas, eta=0.,feat_need=True)
        return fds
    
    def get_irfeats(self, train_ir_data):
        self.load_ddm_irckpt(self.args.resume_ir)
        self.model_ir.eval()
        # fd_s = []
        with torch.no_grad():
            # for i, (x, y) in enumerate(train_ir_data):
            #     x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            x = train_ir_data.flatten(start_dim=0, end_dim=1) if train_ir_data.ndim == 5 else train_ir_data
            n = x.size(0)
            x0 = x[:, 3:4, :, :].to(self.device)
            x0 = data_transform(x0)
            x_cond = x[:, 7:8, :, :].to(self.device)
            x_cond = data_transform(x_cond)
            x = torch.randn(n, 1, self.config.data.image_size, self.config.data.image_size, device=self.device)
            # x = torch.randn(n, 1, self.config.data.image_width, self.config.data.image_height, device=self.device)
            fds_ir = self.feats_ir(x0, x_cond, x, feat_need=True)
        return fds_ir

            
    def feats_ir(self, x0, x_cond, x, last=True, patch_locs=None, patch_size=None, feat_need=False):
        # skip = (self.config.diffusion.num_diffusion_timesteps // 40) // self.args.sampling_timesteps
        # seq = range(0, (self.config.diffusion.num_diffusion_timesteps // 40), skip)
        skip = self.config.diffusion.num_diffusion_timesteps // self.args.sampling_timesteps
        seq = range(0, self.config.diffusion.num_diffusion_timesteps, skip)
        fds = utils.sampling.generalized_steps(x, x_cond, x, seq, self.model_ir, self.betas, eta=0.,feat_need=True)
        # fds, feats = utils.sampling.generalized_steps(x, x_cond, x, seq, self.model_ir, self.betas, eta=0.,feat_need=True)
        return fds
    # def feats_ir(self, x_cond, x, t, last=True, patch_locs=None, patch_size=None, feat_need=False):
    #     fd = utils.sampling.generalized_steps(x, x_cond, t, self.model_ir, self.betas, feat_need=True)
    #     return fd
        
    def get_vifeats(self, train_vi_data):
        self.load_ddm_vickpt(self.args.resume_vi)
        self.model_vi.eval()
        # fd_s = []
        with torch.no_grad():
            # for i, (x, y) in enumerate(train_vi_data):
            #     x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            x = train_vi_data.flatten(start_dim=0, end_dim=1) if train_vi_data.ndim == 5 else train_vi_data
            n = x.size(0)
            x0 = x[:, :3, :, :].to(self.device)
            x0 = data_transform(x0)
            x_cond = x[:, 4:7, :, :].to(self.device)
            x_cond = data_transform(x_cond)
            x = torch.randn(n, 3, self.config.data.image_size, self.config.data.image_size, device=self.device)
            # x = torch.randn(n, 3, self.config.data.image_width, self.config.data.image_height, device=self.device)
            fds_vi = self.feats_vi(x0, x_cond, x, feat_need=True)
        return fds_vi
        
    def feats_vi(self, x0, x_cond, x, last=True, patch_locs=None, patch_size=None, feat_need=False):
        # skip = (self.config.diffusion.num_diffusion_timesteps // 40) // self.args.sampling_timesteps
        # seq = range(0, (self.config.diffusion.num_diffusion_timesteps // 40), skip)
        skip = self.config.diffusion.num_diffusion_timesteps // self.args.sampling_timesteps
        seq = range(0, self.config.diffusion.num_diffusion_timesteps, skip)
        fds = utils.sampling.generalized_steps(x0, x_cond, x, seq, self.model_vi, self.betas, eta=0.,feat_need=True)
        return fds
        # return et_l, x_pred_l, fds
    # def feats_vi(self, x_cond, x, t, last=True, patch_locs=None, patch_size=None, feat_need=False):
    #     fd = utils.sampling.generalized_steps(x, x_cond, t, self.model_vi, self.betas, feat_need=True)
    #     return fd


    def test(self, DATASET,config):
        # cudnn.benchmark = True
        # Logger.setup_logger(None, config.path.log,'train', level=logging.INFO, screen=True)
        # Logger.setup_logger('test', config.path.log, 'test', level=logging.INFO)
        # logger = logging.getLogger('base')
        # logger.info(Logger.dict2str(self.sconfig))
        test_result_path = '{}/test/'.format(config.path.results)
        os.makedirs(test_result_path, exist_ok=True)
        fussion_net = create.create_fusion_model(self.config)
        time_list = []
        train_loader, val_loader = DATASET.get_loaders()
        for current_step, (test_data, file_names) in enumerate(val_loader):
            print("test_data", test_data.shape)
            start = time.time() 
            fd_ir = Fusion_DenoisingDiffusion.get_irfeats(self, test_data)
            fd_vi = Fusion_DenoisingDiffusion.get_vifeats(self, test_data)
            fds = fuse_features(fd_ir, fd_vi)
            # fds = Fusion_DenoisingDiffusion.get_testfeats(self, test_data)
            # Feeding features
            # print("Number of elements in 'fdssssssssssssss':", len(fds))
            # for idx, elem in enumerate(fds):
            #     print(f"Type of element {idx+1}: {type(elem)}")
            #     print(f"Number of tensors in element {idx+1}: {len(elem)}")
            #     for tensor_idx, tensor in enumerate(elem):
            #         print(f"Shape of tensor {tensor_idx+1} in element {idx+1}: {tensor.shape}")
            fussion_net.feed_data(fds, test_data)
            fussion_net.test()
            visuals = fussion_net.get_current_visuals()
            grid_img = visuals['pred_rgb'].detach()
            grid_img = Metrics.tensor2img(grid_img)
            save_path = '{}/{}'.format(test_result_path, file_names[0])
            Metrics.save_img(grid_img, save_path)
            print(f"Image saved at: {save_path}")
            # Metrics.save_img(grid_img, '{}/{}'.format(test_result_path, file_names[0]))
        print('End of Testing.')

    def get_testfeats(self, train_data):
        self.load_ddm_ckpt(self.args.resume_F)
        self.model_F.eval()
        # fd_s = []
        with torch.no_grad():
            # for i, (x, y) in enumerate(train_ir_data):
            #     x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            x = train_data.flatten(start_dim=0, end_dim=1) if train_data.ndim == 5 else train_data
            n = x.size(0)
            x0 = x[:, :4, :, :].to(self.device)
            x0 = data_transform(x0)
            x_cond = x[:, 4:, :, :].to(self.device)
            x_cond = data_transform(x_cond)
            # x = torch.randn(n, 4, self.config.data.image_size, self.config.data.image_size, device=self.device)
            x = torch.randn(n, 4, self.config.data.image_width, self.config.data.image_height, device=self.device)
            fds = self.feats(x0, x_cond, x, feat_need=True)
        return fds

                    


   