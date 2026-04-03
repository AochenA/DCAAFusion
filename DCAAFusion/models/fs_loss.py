import torch
import torch.nn as nn
import torch.nn.functional as F
# Parts of these codes are from: https://github.com/Linfeng-Tang/SeAFusion

def RGB2YCrCb(rgb_image):
    """
    Convert RGB format to YCrCb format.
    Used in the intermediate results of the color space conversion, because the default size of rgb_image is [B, C, H, W].
    :param rgb_image: image data in RGB format
    :return: Y, Cr, Cb
    """

    R = rgb_image[:, 0:1]
    G = rgb_image[:, 1:2]
    B = rgb_image[:, 2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5

    Y = Y.clamp(0.0,1.0)
    Cr = Cr.clamp(0.0,1.0).detach()
    Cb = Cb.clamp(0.0,1.0).detach()
    return Y, Cb, Cr

class Sobelxy(nn.Module):
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernelx = [[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]]
        kernely = [[1, 2, 1],
                   [0, 0, 0],
                   [-1, -2, -1]]
        kernelx = torch.FloatTensor(kernelx).unsqueeze(0).unsqueeze(0)
        kernely = torch.FloatTensor(kernely).unsqueeze(0).unsqueeze(0)
        self.weightx = nn.Parameter(data=kernelx, requires_grad=False).cuda()
        self.weighty = nn.Parameter(data=kernely, requires_grad=False).cuda()

    def forward(self, x):
        b, c, w, h = x.shape
        batch_list = []
        for i in range(b):
            tensor_list = []
            for j in range(c):
                sobelx_0 = F.conv2d(torch.unsqueeze(torch.unsqueeze(x[i, j, :, :], 0), 0), self.weightx, padding=1)
                sobely_0 = F.conv2d(torch.unsqueeze(torch.unsqueeze(x[i, j, :, :], 0), 0), self.weighty, padding=1)
                add_0 = torch.abs(sobelx_0) + torch.abs(sobely_0)
                tensor_list.append(add_0)

            batch_list.append(torch.stack(tensor_list, dim=1))
        #最后返回所有通道和批次的梯度幅值图。
        return torch.cat(batch_list, dim=0)

#用于计算图像融合的损失，融合损失包括像素级损失和梯度级损失。
class Fusionloss(nn.Module):
    def __init__(self):
        super(Fusionloss, self).__init__()
        self.sobelconv = Sobelxy()
        self.mse_criterion = torch.nn.MSELoss()
        self.loss_func = nn.L1Loss(reduction='mean')
        
    def forward(self, image_vis, image_ir, generate_img):
        # image_vis = image_vis.squeeze(0)
        # image_ir = image_ir.squeeze(0)
        
        # print("Type of image_vis:", type(image_vis))
        # if isinstance(image_vis, torch.Tensor):
        #     print("Shape of image_vis:", image_vis.shape)
        # else:
        #     print("image_vis is not a tensor.")
        # print("Type of image_ir:", type(image_ir))
        # if isinstance(image_ir, torch.Tensor):
        #     print("Shape of image_ir:", image_ir.shape)
        # else:
        #     print("image_ir is not a tensor.")

        # print("Type of image_gt:", type(generate_img))
        # if isinstance(generate_img, torch.Tensor):
        #     print("Shape of image_gt:", generate_img.shape)
        # else:
        #     print("image_gt is not a tensor.")

        Y_fusion, Cb_fusion, Cr_fusion = RGB2YCrCb(generate_img)
        Y_B, Cb_B, Cr_B = RGB2YCrCb(image_vis)
        loss_color = 1 * (self.loss_func(Cb_fusion, Cb_B) + self.loss_func(Cr_fusion, Cr_B))

        image_y = image_vis
        B, C, W, H = image_vis.shape
        image_ir = image_ir.expand(B, C, W, H)
        x_in_max = torch.max(image_y, image_ir)
        loss_in = F.l1_loss(generate_img, x_in_max)
        # Gradient
        # image_y1 = image_vis_deg
        y_grad = self.sobelconv(image_y)
        ir_grad = self.sobelconv(image_ir)
        B, C, K, W, H = y_grad.shape
        ir_grad = ir_grad.expand(B, C, K, W, H)
        generate_img_grad = self.sobelconv(generate_img)
        x_grad_joint = torch.maximum(y_grad, ir_grad)
        loss_grad = F.l1_loss(generate_img_grad, x_grad_joint)

        return loss_in, loss_grad, loss_color
