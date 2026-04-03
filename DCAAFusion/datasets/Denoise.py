import os
from os import listdir
from os.path import isfile
import torch
import numpy as np
import torchvision
import torch.utils.data
import PIL
from PIL import Image 
import re
import cv2
import random
from natsort import natsorted
from datasets.util import *
from torchvision.transforms import functional as F

class Denoise:
    def __init__(self, config, args=None):
        self.config = config
        self.args = args
        self.transforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

    def get_loaders(self, parse_patches=True):
    # def get_loaders(self, is_crop=True):
    #     print("=> Utilizing the RestorationDataset_IR() for data loading...")
    #     train_dataset = FusionDataset(dir=os.path.join(self.config.data.data_dir, 'train'),
    #                                     crop_size=self.config.data.image_size,
    #                                     transforms=self.transforms,
    #                                     is_crop=is_crop,
    #                                     phase='train')
    #     val_dataset = FusionDataset(dir=os.path.join(self.config.data.data_dir, 'val'),
    #                                   crop_size=self.config.data.image_size,
    #                                   transforms=self.transforms,
    #                                   is_crop=False,
    #                                   phase='val')
        train_dataset = RestorationDataset(dir=os.path.join(self.config.data.data_dir, 'train'),
                                        n=self.config.training.patch_n,
                                        patch_size=self.config.data.image_size,
                                        transforms=self.transforms,
                                        parse_patches=parse_patches,
                                        phase='train')
        val_dataset = RestorationDataset(dir=os.path.join(self.config.data.data_dir, 'val'),
                                      n=self.config.training.patch_n,
                                      patch_size=self.config.data.image_size,
                                      transforms=self.transforms,
                                      parse_patches=parse_patches,
                                      phase='val')
        

        # if not is_crop:
        #     self.config.training.batch_size = 1
        #     self.config.sampling.batch_size = 1
        if not parse_patches:
            self.config.training.batch_size = 1
            self.config.sampling.batch_size = 1

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.config.training.batch_size,
                                                   shuffle=True, num_workers=self.config.data.num_workers,
                                                   pin_memory=True)
        # train_Floader = torch.utils.data.DataLoader(train_Fdataset, batch_size=self.config.training.batch_size,
        #                                            shuffle=True, num_workers=self.config.data.num_workers,
        #                                            pin_memory=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.config.sampling.batch_size,
                                                 shuffle=False, num_workers=self.config.data.num_workers,
                                                 pin_memory=True)

        return train_loader, val_loader 

# class Denoise:
#     def __init__(self, config, args=None):
#         self.config = config
#         self.args = args
#         self.transforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

#     def get_loaders(self, parse_patches=True, validation='Restoration'):
#         # print("=> Utilizing the RestorationDataset_IR() for data loading...")
#         train_dataset = RestorationDataset(dir=os.path.join(self.config.data.data_dir, 'train'),
#                                         n=self.config.training.patch_n,
#                                         patch_size=self.config.data.image_size,
#                                         transforms=self.transforms,
#                                         parse_patches=parse_patches,
#                                         phase='train')
#         val_dataset = RestorationDataset(dir=os.path.join(self.config.data.data_dir, 'val'),
#                                       n=self.config.training.patch_n,
#                                       patch_size=self.config.data.image_size,
#                                       transforms=self.transforms,
#                                       parse_patches=parse_patches,
#                                       phase='val')

#         if not parse_patches:
#             self.config.training.batch_size = 1
#             self.config.sampling.batch_size = 1

#         train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.config.training.batch_size,
#                                                    shuffle=True, num_workers=self.config.data.num_workers,
#                                                    pin_memory=True)
#         val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.config.training.batch_size,
#                                                    shuffle=True, num_workers=self.config.data.num_workers,
#                                                    pin_memory=True)

#         return train_loader, val_loader
        
# class Denoise:
#     def __init__(self, config, args=None):
#         self.config = config
#         self.args = args
#         self.transforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

#     def get_loaders(self, parse_patches=True, validation='Restoration'):
#         # print("=> Utilizing the RestorationDataset_IR() for data loading...")
#         train_irdataset = RestorationDataset_IR(dir=os.path.join(self.config.data.data_dir, 'train'),
#                                         n=self.config.training.patch_n,
#                                         patch_size=self.config.data.image_size,
#                                         transforms=self.transforms,
#                                         parse_patches=parse_patches,
#                                         phase='train',
#                                         use = False)
#         train_vidataset = RestorationDataset_VIS(dir=os.path.join(self.config.data.data_dir, 'train'),
#                                         n=self.config.training.patch_n,
#                                         patch_size=self.config.data.image_size,
#                                         transforms=self.transforms,
#                                         parse_patches=parse_patches,
#                                         phase='train',
#                                         use = False)
#         val_irdataset = RestorationDataset_IR(dir=os.path.join(self.config.data.data_dir, 'val'),
#                                       n=self.config.training.patch_n,
#                                       patch_size=self.config.data.image_size,
#                                       transforms=self.transforms,
#                                       parse_patches=parse_patches,
#                                       phase='val')
#         val_vidataset = RestorationDataset_VIS(dir=os.path.join(self.config.data.data_dir, 'val'),
#                                       n=self.config.training.patch_n,
#                                       patch_size=self.config.data.image_size,
#                                       transforms=self.transforms,
#                                       parse_patches=parse_patches,
#                                       phase='val')

#         if not parse_patches:
#             self.config.training.batch_size = 1
#             self.config.sampling.batch_size = 1

#         train_irloader = torch.utils.data.DataLoader(train_irdataset, batch_size=self.config.training.batch_size,
#                                                    shuffle=True, num_workers=self.config.data.num_workers,
#                                                    pin_memory=True)
#         train_viloader = torch.utils.data.DataLoader(train_vidataset, batch_size=self.config.training.batch_size,
#                                                    shuffle=True, num_workers=self.config.data.num_workers,
#                                                    pin_memory=True)
#         val_irloader = torch.utils.data.DataLoader(val_irdataset, batch_size=self.config.sampling.batch_size,
#                                                  shuffle=False, num_workers=self.config.data.num_workers,
#                                                  pin_memory=True)
#         val_viloader = torch.utils.data.DataLoader(val_vidataset, batch_size=self.config.sampling.batch_size,
#                                                  shuffle=False, num_workers=self.config.data.num_workers,
#                                                  pin_memory=True)

#         return train_irloader, train_viloader, val_irloader, val_viloader 

    def get_trainloaders(self, parse_patches=True, validation='Restoration'):
        # print("=> Utilizing the RestorationDataset_IR() for data loading...")
        train_irdataset = RestorationDataset_IR(dir=os.path.join(self.config.data.data_dir, 'train'),
                                        n=self.config.training.patch_n,
                                        patch_size=self.config.data.image_size,
                                        transforms=self.transforms,
                                        parse_patches=parse_patches,
                                        phase='train',
                                        use = True)
        train_vidataset = RestorationDataset_VIS(dir=os.path.join(self.config.data.data_dir, 'train'),
                                        n=self.config.training.patch_n,
                                        patch_size=self.config.data.image_size,
                                        transforms=self.transforms,
                                        parse_patches=parse_patches,
                                        phase='train',
                                        use = True)
    
        
        if not parse_patches:
            self.config.training.batch_size = 1
            self.config.sampling.batch_size = 1

        train_irloader = torch.utils.data.DataLoader(train_irdataset, batch_size=self.config.training.batch_size,
                                                   shuffle=True, num_workers=self.config.data.num_workers,
                                                   pin_memory=True)
        train_viloader = torch.utils.data.DataLoader(train_vidataset, batch_size=self.config.training.batch_size,
                                                   shuffle=True, num_workers=self.config.data.num_workers,
                                                   pin_memory=True)
        return train_irloader, train_viloader
    
    
    def get_val_loaders(self, parse_patches=False, phase='test', data_dir=None, data_type=None):    
        if phase == 'fusion':
            print("=> Utilizing the FusionDataset() for data loading...")  
            if data_dir is None:
                data_dir = os.path.join(self.config.data.data_dir, 'val')
            else:
                data_dir = os.path.join(data_dir, 'val')
            val_dataset = FusionDataset(dir=data_dir,
                                    n=self.config.training.patch_n,
                                    patch_size=self.config.data.image_size,
                                    transforms=self.transforms,
                                    parse_patches=parse_patches,
                                    phase='val',
                                    mask=False, 
                                    fusion_type=self.args.fusion_type)
        else:
            print("=> Utilizing the RestorationDataset() for data loading...")   
            if data_dir is None:
                data_dir = os.path.join(self.args.data_dir, phase)
            else:
                data_dir = os.path.join(data_dir, phase)
            val_dataset = RestorationDataset_IR(dir=data_dir,
                                        n=self.config.training.patch_n,
                                        patch_size=self.config.data.image_size,  
                                        transforms=self.transforms,
                                        parse_patches=parse_patches,
                                        phase=phase, 
                                        fusion_type=self.args.fusion_type)

        if not parse_patches:
            self.config.training.batch_size = 1
            self.config.sampling.batch_size = 1
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.config.sampling.batch_size,
                                                 shuffle=False, num_workers=self.config.data.num_workers,
                                                 pin_memory=True)

        return val_loader
    
    def get_test_loaders(self, parse_patches=True, phase='test', data_dir=None, data_type=None):
        if phase == 'fusion':            
            print("=> Utilizing the FusionDataset() for data loading...")        
            if data_dir is None:
                data_dir = os.path.join(self.config.data.data_dir)
            else:
                data_dir = os.path.join(data_dir)
            test_dataset = FusionDataset(dir=data_dir,
                                    n=self.config.training.patch_n,
                                    patch_size=self.config.data.image_size,
                                    transforms=self.transforms,
                                    parse_patches=parse_patches,
                                    phase='val',
                                    mask=False, 
                                    fusion_type=self.args.fusion_type)
        else:            
            print("=> Utilizing the RestorationDataset() for data loading...")        
            if data_dir is None:
                data_dir = os.path.join(self.args.data_dir, phase)
            else:
                data_dir = os.path.join(data_dir, phase)
            # test_dataset = RestorationDataset(dir=data_dir,
            #                             n=self.config.training.patch_n,
            #                             patch_size=self.config.data.image_size,
            #                             transforms=self.transforms,
            #                             parse_patches=parse_patches,
            #                             phase=phase, 
            #                             data_type=self.args.data_type)
            test_dataset = RestorationDataset_VIS(dir=data_dir,
                                        n=self.config.training.patch_n,
                                        patch_size=self.config.data.image_size,
                                        transforms=self.transforms,
                                        parse_patches=parse_patches,
                                        phase='test')


        if not parse_patches:
            self.config.training.batch_size = 1
            self.config.sampling.batch_size = 1
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.config.sampling.batch_size,
                                                 shuffle=False, num_workers=self.config.data.num_workers,
                                                 pin_memory=True)

        return test_loader

class FusionDataset(torch.utils.data.Dataset):
    def __init__(self, dir, transforms, crop_size=128, min_max=(-1, 1), is_crop=True, phase='train'):
        super().__init__()
        self.phase = phase
        # print('source dir: ', dir)
        source_dir = dir
        videg_names, vigt_names, irgt_names = [], [], []

        # Raindrop train filelist  
        # VIS
        dir_videg = os.path.join(source_dir, 'vi')
        dir_vigt = os.path.join(source_dir, 'vi_en')
        #IR
        dir_irgt = os.path.join(source_dir, 'ir')  
        
        file_list = natsorted(os.listdir(dir_vigt))
        for item in file_list:
            if item.endswith('.jpg') or item.endswith('.png') or item.endswith('.bmp'):
                videg_names.append(os.path.join(dir_videg, item))
                vigt_names.append(os.path.join(dir_vigt, item))
                irgt_names.append(os.path.join(dir_irgt, item))
    
        self.dir = None
        self.videg_names = videg_names
        self.vigt_names = vigt_names
        self.irgt_names = irgt_names
        # self.patch_size = patch_size
        self.transforms = transforms
        self.is_crop = is_crop
        crop_size = calculate_valid_crop_size(crop_size, upscale_factor=1)
        self.hr_transform = train_hr_transform(crop_size)
        self.min_max = min_max
        self.hflip = torchvision.transforms.RandomHorizontalFlip(p=1.1)
        self.vflip = torchvision.transforms.RandomVerticalFlip(p=1.1)

    def get_images(self, index):
        videg_name = self.videg_names[index]
        vigt_name = self.vigt_names[index]
        # irdeg_name = self.irdeg_names[index]
        irgt_name = self.irgt_names[index]
        img_id = re.split('/', videg_name)[-1]

        #VIS
        videg_img = PIL.Image.open(videg_name).convert('RGB')
        vigt_img = PIL.Image.open(vigt_name).convert('RGB')
        #IR
        irgt_img = PIL.Image.open(irgt_name).convert('L')
            
        if self.phase == 'train':
            visible_image = videg_img
            gtvisible_image = vigt_img
            gtinfrared_image = irgt_img
            if self.is_crop:
                crop_size = self.hr_transform(visible_image)
                visible_image, gtvisible_image, gtinfrared_image = F.crop(visible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
                                                F.crop(gtvisible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
                                                F.crop(gtinfrared_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3])
            # Random horizontal flipping
            if random.random() > 0.5:
                visible_image = self.hflip(visible_image)
                gtvisible_image = self.hflip(gtvisible_image)
                gtinfrared_image = self.hflip(gtinfrared_image)
            # Random vertical flipping
            if random.random() > 0.5:
                visible_image = self.vflip(visible_image)
                gtvisible_image = self.vflip(gtvisible_image)
                gtinfrared_image = self.vflip(gtinfrared_image)

            visible_image = ToTensor()(visible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
            gtvisible_image = ToTensor()(gtvisible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
            gtinfrared_image = ToTensor()(gtinfrared_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]

            cat_img = torch.cat([visible_image, gtinfrared_image, gtvisible_image, gtinfrared_image], dim=0)
            return cat_img, img_id
            # if self.use:
            #     return {'vis': gtvisible_image, 'ir': infrared_image}, img_id
            # else:
            #     return cat_img, img_id
        else:
            visible_image = videg_img
            gtvisible_image = vigt_img
            gtinfrared_image = irgt_img
            if self.is_crop:
                crop_size = self.hr_transform(visible_image)
                visible_image, gtvisible_image, gtinfrared_image = F.crop(visible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
                                                F.crop(gtvisible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
                                                F.crop(gtinfrared_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3])

            visible_image = ToTensor()(visible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
            gtvisible_image = ToTensor()(gtvisible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
            gtinfrared_image = ToTensor()(gtinfrared_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]

            cat_img = torch.cat([visible_image, gtinfrared_image, gtvisible_image, gtinfrared_image], dim=0)
            return cat_img, img_id
            # if self.use:
            #     return {'vis': gtvisible_image, 'ir': infrared_image}, img_id
            # else:
            #     return torch.stack(cat_img, dim=0), img_id

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.vigt_names)


# class FusionDataset(torch.utils.data.Dataset):
#     def __init__(self, dir, transforms, crop_size=128, min_max=(-1, 1), is_crop=True, phase='train'):
#         super().__init__()
#         self.phase = phase
#         # print('source dir: ', dir)
#         source_dir = dir
#         videg_names, vigt_names, irdeg_names, irgt_names = [], [], [], []

#         # Raindrop train filelist  
#         # VIS
#         dir_videg = os.path.join(source_dir, 'vi')
#         dir_vigt = os.path.join(source_dir, 'vi_en')
#         #IR
#         dir_irdeg = os.path.join(source_dir, 'ir')
#         dir_irgt = os.path.join(source_dir, 'ir_en')  
        
#         file_list = natsorted(os.listdir(dir_vigt))
#         for item in file_list:
#             if item.endswith('.jpg') or item.endswith('.png') or item.endswith('.bmp'):
#                 videg_names.append(os.path.join(dir_videg, item))
#                 vigt_names.append(os.path.join(dir_vigt, item))
#                 irdeg_names.append(os.path.join(dir_irdeg, item))
#                 irgt_names.append(os.path.join(dir_irgt, item))
    
#         self.dir = None
#         self.videg_names = videg_names
#         self.vigt_names = vigt_names
#         self.irdeg_names = irdeg_names
#         self.irgt_names = irgt_names
#         # self.patch_size = patch_size
#         self.transforms = transforms
#         self.is_crop = is_crop
#         crop_size = calculate_valid_crop_size(crop_size, upscale_factor=1)
#         self.hr_transform = train_hr_transform(crop_size)
#         self.min_max = min_max
#         self.hflip = torchvision.transforms.RandomHorizontalFlip(p=1.1)
#         self.vflip = torchvision.transforms.RandomVerticalFlip(p=1.1)

#     def get_images(self, index):
#         videg_name = self.videg_names[index]
#         vigt_name = self.vigt_names[index]
#         irdeg_name = self.irdeg_names[index]
#         irgt_name = self.irgt_names[index]
#         img_id = re.split('/', videg_name)[-1]

#         #VIS
#         videg_img = PIL.Image.open(videg_name).convert('RGB')
#         vigt_img = PIL.Image.open(vigt_name).convert('RGB')
#         #IR
#         irdeg_img = PIL.Image.open(irdeg_name).convert('L')
#         irgt_img = PIL.Image.open(irgt_name).convert('L')
            
#         if self.phase == 'train':
#             visible_image = videg_img
#             gtvisible_image = vigt_img
#             infrared_image = irdeg_img
#             gtinfrared_image = irgt_img
#             if self.is_crop:
#                 crop_size = self.hr_transform(visible_image)
#                 visible_image, infrared_image, gtvisible_image, gtinfrared_image = F.crop(visible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
#                                                 F.crop(infrared_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
#                                                 F.crop(gtvisible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
#                                                 F.crop(gtinfrared_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3])
#             # Random horizontal flipping
#             if random.random() > 0.5:
#                 visible_image = self.hflip(visible_image)
#                 infrared_image = self.hflip(infrared_image)
#                 gtvisible_image = self.hflip(gtvisible_image)
#                 gtinfrared_image = self.hflip(gtinfrared_image)
#             # Random vertical flipping
#             if random.random() > 0.5:
#                 visible_image = self.vflip(visible_image)
#                 infrared_image = self.vflip(infrared_image)
#                 gtvisible_image = self.vflip(gtvisible_image)
#                 gtinfrared_image = self.vflip(gtinfrared_image)

#             visible_image = ToTensor()(visible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
#             infrared_image = ToTensor()(infrared_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
#             gtvisible_image = ToTensor()(gtvisible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
#             gtinfrared_image = ToTensor()(gtinfrared_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]

#             cat_img = torch.cat([visible_image, gtvisible_image, infrared_image, gtinfrared_image], dim=0)
#             return cat_img, img_id
#             # if self.use:
#             #     return {'vis': gtvisible_image, 'ir': infrared_image}, img_id
#             # else:
#             #     return cat_img, img_id
#         else:
#             visible_image = videg_img
#             gtvisible_image = vigt_img
#             infrared_image = irdeg_img
#             gtinfrared_image = irgt_img
#             if self.is_crop:
#                 crop_size = self.hr_transform(visible_image)
#                 visible_image, infrared_image, gtvisible_image, gtinfrared_image = F.crop(visible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
#                                                 F.crop(infrared_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
#                                                 F.crop(gtvisible_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3]), \
#                                                 F.crop(gtinfrared_image, crop_size[0], crop_size[1], crop_size[2], crop_size[3])

#             visible_image = ToTensor()(visible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
#             infrared_image = ToTensor()(infrared_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
#             gtvisible_image = ToTensor()(gtvisible_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]
#             gtinfrared_image = ToTensor()(gtinfrared_image)*(self.min_max[1] - self.min_max[0]) + self.min_max[0]

#             cat_img = torch.cat([visible_image, gtvisible_image, infrared_image, gtinfrared_image], dim=0)
#             return cat_img, img_id
#             # if self.use:
#             #     return {'vis': gtvisible_image, 'ir': infrared_image}, img_id
#             # else:
#             #     return torch.stack(cat_img, dim=0), img_id

#     def __getitem__(self, index):
#         res = self.get_images(index)
#         return res

#     def __len__(self):
#         return len(self.vigt_names)


class RestorationDataset(torch.utils.data.Dataset):
    def __init__(self, dir, patch_size, n, transforms, parse_patches=True, phase='train'):
        super().__init__()
        self.phase = phase
        # print('source dir: ', dir)
        source_dir = dir
        # deg_names, gt_names = [], []
        videg_names, vigt_names, irdeg_names, irgt_names = [], [], [], []
        # Raindrop train filelist
        # VIS
        dir_videg = os.path.join(source_dir, 'vi')
        dir_vigt = os.path.join(source_dir, 'vi_en')
        #IR
        dir_irdeg = os.path.join(source_dir, 'ir')
        dir_irgt = os.path.join(source_dir, 'ir_en')  
        
        file_list = natsorted(os.listdir(dir_vigt))
        for item in file_list:
            if item.endswith('.jpg') or item.endswith('.png') or item.endswith('.bmp'):
                # deg_names.append(os.path.join(dir_deg, item))
                # gt_names.append(os.path.join(dir_gt, item))
                videg_names.append(os.path.join(dir_videg, item))
                vigt_names.append(os.path.join(dir_vigt, item))
                irdeg_names.append(os.path.join(dir_irdeg, item))
                irgt_names.append(os.path.join(dir_irgt, item))
                
        x = list(enumerate(videg_names))
        if self.phase == 'train' or self.phase == 'val':
            x = list(enumerate(videg_names))
            random.shuffle(x)
            indices, videg_names = zip(*x)
            vigt_names = [vigt_names[idx] for idx in indices]
            irdeg_names = [irdeg_names[idx] for idx in indices]
            irgt_names = [irgt_names[idx] for idx in indices]
            
        self.dir = None
        # self.deg_names = deg_names
        # self.gt_names = gt_names
        self.videg_names = videg_names
        self.vigt_names = vigt_names
        self.irdeg_names = irdeg_names
        self.irgt_names = irgt_names
        self.patch_size = patch_size
        self.transforms = transforms
        self.n = n
        self.parse_patches = parse_patches

    @staticmethod
    def get_params(img, output_size, n):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i_list = [random.randint(0, h - th) for _ in range(n)] 
        j_list = [random.randint(0, w - tw) for _ in range(n)]
        return i_list, j_list, th, tw

    @staticmethod
    def n_random_crops(img, x, y, h, w):
        crops = []
        for i in range(len(x)):
            new_crop = img.crop((y[i], x[i], y[i] + w, x[i] + h))
            crops.append(new_crop)
        return tuple(crops)

    def get_images(self, index):
        # deg_name = self.deg_names[index]
        # gt_name = self.gt_names[index]
        # img_id = re.split('/', deg_name)[-1]
        # #IR
        # deg_img = PIL.Image.open(deg_name).convert('RGB')
        # gt_img = PIL.Image.open(gt_name).convert('RGB')
        #VIS
        # deg_img = PIL.Image.open(deg_name).convert('RGB')
        # gt_img = PIL.Image.open(gt_name).convert('RGB')       
        # deg_img = cv2.cvtColor(cv2.imread(deg_name), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        # deg_img = Image.fromarray(deg_img)
        # gt_img = cv2.cvtColor(cv2.imread(gt_name), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        # gt_img = Image.fromarray(gt_img)
        videg_name = self.videg_names[index]
        vigt_name = self.vigt_names[index]
        irdeg_name = self.irdeg_names[index]
        irgt_name = self.irgt_names[index]
        img_id = re.split('/', videg_name)[-1]

        #VIS
        videg_img = PIL.Image.open(videg_name).convert('RGB')
        vigt_img = PIL.Image.open(vigt_name).convert('RGB')
        #IR
        irdeg_img = PIL.Image.open(irdeg_name).convert('L')
        irgt_img = PIL.Image.open(irgt_name).convert('L')
        if self.phase == 'train':
            if self.parse_patches:
                i, j, h, w = self.get_params(videg_img, (self.patch_size, self.patch_size), self.n)
                videg_img = self.n_random_crops(videg_img, i, j, h, w)
                vigt_img = self.n_random_crops(vigt_img, i, j, h, w)
                irdeg_img = self.n_random_crops(irdeg_img, i, j, h, w)
                irgt_img = self.n_random_crops(irgt_img, i, j, h, w)
                outputs = [torch.cat([self.transforms(videg_img[i]), self.transforms(irdeg_img[i]), self.transforms(vigt_img[i]), self.transforms(irgt_img[i])], dim=0) for i in range(self.n)]
                return torch.stack(outputs, dim=0), img_id
                # return outputs, img_id
            else:
                # Resizing images to multiples of 16 for whole-image restoration
                wd_new, ht_new = videg_img.size
                if ht_new > wd_new and ht_new > 1024:
                    wd_new = int(np.ceil(wd_new * 1024 / ht_new))
                    ht_new = 1024
                elif ht_new <= wd_new and wd_new > 1024:
                    ht_new = int(np.ceil(ht_new * 1024 / wd_new))
                    wd_new = 1024
                wd_new = int(16 * np.ceil(wd_new / 16.0))
                ht_new = int(16 * np.ceil(ht_new / 16.0))  
                videg_img = videg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
                vigt_img = vigt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
                irdeg_img = irdeg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
                irgt_img = irgt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
                return torch.cat([self.transforms(videg_img[i]), self.transforms(irdeg_img[i]), self.transforms(vigt_img[i]), self.transforms(irgt_img[i])], dim=0), img_id
        else:
            wd_new, ht_new = videg_img.size
            wd_new = int(16 * np.ceil(wd_new / 16.0))
            ht_new = int(16 * np.ceil(ht_new / 16.0))  
            videg_img = videg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
            vigt_img = vigt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
            irdeg_img = irdeg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
            irgt_img = irgt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
            return torch.cat([self.transforms(videg_img[i]), self.transforms(irdeg_img[i]), self.transforms(vigt_img[i]), self.transforms(irgt_img[i])], dim=0), img_id

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.vigt_names)


class RestorationDataset_VIS(torch.utils.data.Dataset):
    def __init__(self, dir, patch_size, n, transforms, parse_patches=True, phase='train', use=False):
        super().__init__()
        self.phase = phase
        self.use = use
        # print('source dir: ', dir)
        source_dir = dir
        deg_names, gt_names = [], []

        # Raindrop train filelist
        #IR
        # dir_deg = os.path.join(source_dir, 'ir1')
        # dir_gt = os.path.join(source_dir, 'ir1_en')        
        # VIS
        dir_deg = os.path.join(source_dir, 'vi')
        dir_gt = os.path.join(source_dir, 'vi_en')
        
        file_list = natsorted(os.listdir(dir_gt))
        for item in file_list:
            if item.endswith('.jpg') or item.endswith('.png') or item.endswith('.bmp'):
                deg_names.append(os.path.join(dir_deg, item))
                gt_names.append(os.path.join(dir_gt, item))
                
        x = list(enumerate(deg_names))
        if self.phase == 'train' or self.phase == 'val':
            x = list(enumerate(deg_names))
            random.shuffle(x)
            indices, deg_names = zip(*x)
            gt_names = [gt_names[idx] for idx in indices]
        self.dir = None
        self.deg_names = deg_names
        self.gt_names = gt_names
        self.patch_size = patch_size
        self.transforms = transforms
        self.n = n
        self.parse_patches = parse_patches

    @staticmethod
    def get_params(img, output_size, n):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i_list = [random.randint(0, h - th) for _ in range(n)] 
        j_list = [random.randint(0, w - tw) for _ in range(n)]
        return i_list, j_list, th, tw

    @staticmethod
    def n_random_crops(img, x, y, h, w):
        crops = []
        for i in range(len(x)):
            new_crop = img.crop((y[i], x[i], y[i] + w, x[i] + h))
            crops.append(new_crop)
        return tuple(crops)

    def get_images(self, index):
        deg_name = self.deg_names[index]
        gt_name = self.gt_names[index]
        img_id = re.split('/', deg_name)[-1]
        #IR
        deg_img = PIL.Image.open(deg_name).convert('RGB')
        gt_img = PIL.Image.open(gt_name).convert('RGB')
        #VIS
        # deg_img = PIL.Image.open(deg_name).convert('RGB')
        # gt_img = PIL.Image.open(gt_name).convert('RGB')
        
        # deg_img = cv2.cvtColor(cv2.imread(deg_name), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        # deg_img = Image.fromarray(deg_img)
        # gt_img = cv2.cvtColor(cv2.imread(gt_name), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        # gt_img = Image.fromarray(gt_img)
        if self.phase == 'train':
            if self.parse_patches:
                i, j, h, w = self.get_params(deg_img, (self.patch_size, self.patch_size), self.n)
                deg_img = self.n_random_crops(deg_img, i, j, h, w)
                gt_img = self.n_random_crops(gt_img, i, j, h, w)
                outputs = [torch.cat([self.transforms(deg_img[i]), self.transforms(gt_img[i])], dim=0) for i in range(self.n)]
                output = [self.transforms(gt_img[i]) for i in range(self.n)]
                if self.use:
                    return {'vis': torch.stack(output, dim=0)}, img_id
                else:
                    return torch.stack(outputs, dim=0), img_id
            else:
                # Resizing images to multiples of 16 for whole-image restoration
                wd_new, ht_new = deg_img.size
                if ht_new > wd_new and ht_new > 1024:
                    wd_new = int(np.ceil(wd_new * 1024 / ht_new))
                    ht_new = 1024
                elif ht_new <= wd_new and wd_new > 1024:
                    ht_new = int(np.ceil(ht_new * 1024 / wd_new))
                    wd_new = 1024
                wd_new = int(16 * np.ceil(wd_new / 16.0))
                ht_new = int(16 * np.ceil(ht_new / 16.0))  
                deg_img = deg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
                gt_img = gt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
                return torch.cat([self.transforms(deg_img), self.transforms(gt_img)], dim=0), img_id
        else:
            wd_new, ht_new = deg_img.size
            wd_new = int(16 * np.ceil(wd_new / 16.0))
            ht_new = int(16 * np.ceil(ht_new / 16.0))  
            deg_img = deg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
            gt_img = gt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
            return torch.cat([self.transforms(deg_img), self.transforms(gt_img)], dim=0), img_id

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.gt_names)

class RestorationDataset_IR(torch.utils.data.Dataset):
    def __init__(self, dir, patch_size, n, transforms, parse_patches=True, phase='train', use=False):
        super().__init__()
        self.phase = phase
        self.use = use
        self.min_max = (-1, 1)
        # print('source dir: ', dir)
        source_dir = dir
        deg_names, gt_names = [], []

        # Raindrop train filelist
        #IR
        dir_deg = os.path.join(source_dir, 'ir')
        dir_gt = os.path.join(source_dir, 'ir_en')        
        # VIS
        # dir_deg = os.path.join(source_dir, 'vi1')
        # dir_gt = os.path.join(source_dir, 'vi1_en')
        
        file_list = natsorted(os.listdir(dir_gt))
        for item in file_list:
            if item.endswith('.jpg') or item.endswith('.png') or item.endswith('.bmp'):
                deg_names.append(os.path.join(dir_deg, item))
                gt_names.append(os.path.join(dir_gt, item))
                
        x = list(enumerate(deg_names))
        if self.phase == 'train' or self.phase == 'val':
            x = list(enumerate(deg_names))
            random.shuffle(x)
            indices, deg_names = zip(*x)
            gt_names = [gt_names[idx] for idx in indices]
        self.dir = None
        self.deg_names = deg_names
        self.gt_names = gt_names
        self.patch_size = patch_size
        self.transforms = transforms
        self.n = n
        self.parse_patches = parse_patches

    @staticmethod
    def get_params(img, output_size, n):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i_list = [random.randint(0, h - th) for _ in range(n)] 
        j_list = [random.randint(0, w - tw) for _ in range(n)]
        return i_list, j_list, th, tw

    @staticmethod
    def n_random_crops(img, x, y, h, w):
        crops = []
        for i in range(len(x)):
            new_crop = img.crop((y[i], x[i], y[i] + w, x[i] + h))
            crops.append(new_crop)
        return tuple(crops)

    # @staticmethod
    # def n_crops(img, x, y, h, w):
    #     crops = []
    #     for i in range(len(x)):
    #         new_crop = img.crop((y[i], x[i], y[i] + w, x[i] + h))
    #         new_crop = transforms(new_crop) * (self.min_max[1] - self.min_max[0]) + self.min_max[0]          
    #         crops.append(new_crop)
    #     return crops

    def get_images(self, index):
        deg_name = self.deg_names[index]
        gt_name = self.gt_names[index]
        img_id = re.split('/', deg_name)[-1]
        #IR
        deg_img = PIL.Image.open(deg_name).convert('L')
        gt_img = PIL.Image.open(gt_name).convert('L')
        
        #VIS
        # deg_img = PIL.Image.open(deg_name).convert('RGB')
        # gt_img = PIL.Image.open(gt_name).convert('RGB')
        
        # deg_img = cv2.cvtColor(cv2.imread(deg_name), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        # deg_img = Image.fromarray(deg_img)
        # gt_img = cv2.cvtColor(cv2.imread(gt_name), cv2.COLOR_BGR2YCrCb)[:, :, 0]
        # gt_img = Image.fromarray(gt_img)
        if self.phase == 'train':
            if self.parse_patches:
                i, j, h, w = self.get_params(deg_img, (self.patch_size, self.patch_size), self.n)
                # ir_img = self.n_crops(gt_img, i, j, h, w)
                deg_img = self.n_random_crops(deg_img, i, j, h, w)
                gt_img = self.n_random_crops(gt_img, i, j, h, w)
                output = [self.transforms(gt_img[i]) for i in range(self.n)]
                outputs = [torch.cat([self.transforms(deg_img[i]), self.transforms(gt_img[i])], dim=0) for i in range(self.n)]            
                if self.use:
                    # return {'ir': gt_img[0:1, :, :]}
                    return { 'ir' :  torch.stack(output, dim=0)}, img_id
                else:
                    return torch.stack(outputs, dim=0), img_id
            else:
                # Resizing images to multiples of 16 for whole-image restoration
                wd_new, ht_new = deg_img.size
                if ht_new > wd_new and ht_new > 1024:
                    wd_new = int(np.ceil(wd_new * 1024 / ht_new))
                    ht_new = 1024
                elif ht_new <= wd_new and wd_new > 1024:
                    ht_new = int(np.ceil(ht_new * 1024 / wd_new))
                    wd_new = 1024
                wd_new = int(16 * np.ceil(wd_new / 16.0))
                ht_new = int(16 * np.ceil(ht_new / 16.0))  
                deg_img = deg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
                gt_img = gt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
                return torch.cat([self.transforms(deg_img), self.transforms(gt_img)], dim=0), img_id
        else:
            wd_new, ht_new = deg_img.size
            wd_new = int(16 * np.ceil(wd_new / 16.0))
            ht_new = int(16 * np.ceil(ht_new / 16.0))  
            deg_img = deg_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS)
            gt_img = gt_img.resize((wd_new, ht_new), PIL.Image.ANTIALIAS) 
            return torch.cat([self.transforms(deg_img), self.transforms(gt_img)], dim=0), img_id
    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.gt_names)


