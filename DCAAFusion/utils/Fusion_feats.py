import torch
import torch.nn as nn
import torch.nn.functional as F
import math



# class SelfAttention(nn.Module):
class ModalFusionSelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device = device

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel).to(self.device)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False).to(self.device)
        self.out = nn.Conv2d(in_channel, in_channel, 1).to(self.device)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)  # bhdyx

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input

def Normalize(in_channels):
    return torch.nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)
    
class AttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device = device
        self.in_channels = in_channels

        self.norm = Normalize(in_channels).to(self.device)
        self.q = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0).to(self.device)
        self.k = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0).to(self.device)
        self.v = torch.nn.Conv2d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0).to(self.device)
        self.proj_out = torch.nn.Conv2d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0).to(self.device)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b, c, h, w = q.shape
        q = q.reshape(b, c, h*w)
        q = q.permute(0, 2, 1)   # b,hw,c
        k = k.reshape(b, c, h*w)  # b,c,hw
        w_ = torch.bmm(q, k)     # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c)**(-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        v = v.reshape(b, c, h*w)
        w_ = w_.permute(0, 2, 1)   # b,hw,hw (first hw of k, second of q)
        # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]
        h_ = torch.bmm(v, w_)
        h_ = h_.reshape(b, c, h, w)

        h_ = self.proj_out(h_)

        return x+h_

# class MultiScaleFeatureFusion(nn.Module):
#     def __init__(self, channel_sizes):
#         super().__init__()
#         self.channels = channel_sizes
#         self.num_features = len(channel_sizes)
#         # 使用1x1卷积来调整通道数
#         self.adjust_convs = nn.ModuleList([
#             nn.Conv2d(ch, self.channels[0], 1) for ch in self.channels
#         ])
#         self.fusion_conv = nn.Conv2d(self.channels[0] * self.num_features, self.channels[0], 1)
#         self.attention = SelfAttention(self.channels[0])  # 确保 SelfAttention 类可以处理融合后的通道数

#     def forward(self, features):
#         # 假设 features 是一个列表，其中的特征图尺寸可能不同
#         target_size = features[0].shape[-2:]  # 使用第一个特征图的尺寸作为目标尺寸
#         adjusted_features = []
        
#         for feat, conv in zip(features, self.adjust_convs):
#             # 调整通道数
#             feat = conv(feat)
#             # 调整尺寸
#             if feat.shape[-2:] != target_size:
#                 feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
#             adjusted_features.append(feat)
        
#         # 在通道维度上拼接所有调整后的特征图
#         combined_feat = torch.cat(adjusted_features, dim=1)
#         # 进行融合
#         fused_feat = self.fusion_conv(combined_feat)
#         # 应用自注意力
#         fused_feat = self.attention(fused_feat)
#         return fused_feat




# class MultiScaleFeatureFusion(nn.Module):
#     def __init__(self, channel_sizes):
#         super().__init__()
#         self.channels = channel_sizes
#         self.num_features = len(channel_sizes)
#         # 使用1x1卷积来调整通道数
#         self.adjust_convs = nn.ModuleList([
#             nn.Conv2d(ch, self.channels[0], 1) for ch in self.channels
#         ])
#         self.fusion_conv = nn.Conv2d(self.channels[0] * self.num_features, self.channels[0], 1)
#         self.attention = SelfAttention(self.channels[0])  # 确保 SelfAttention 类可以处理融合后的通道数
#         self.attention = ModalFusionSelfAttention(self.channels[0]) 

#     def forward(self, features):
#         # 假设 features 是一个列表，其中的特征图尺寸可能不同
#         target_size = features[0].shape[-2:]  # 使用第一个特征图的尺寸作为目标尺寸
#         adjusted_features = []
        
#         for feat, conv in zip(features, self.adjust_convs):
#             # 调整通道数
#             feat = conv(feat)
#             # 调整尺寸
#             if feat.shape[-2:] != target_size:
#                 feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
#             adjusted_features.append(feat)
        
#         # 在通道维度上拼接所有调整后的特征图
#         combined_feat = torch.cat(adjusted_features, dim=1)
#         # 进行融合
#         fused_feat = self.fusion_conv(combined_feat)
#         # 应用自注意力
#         fused_feat = self.attention(fused_feat)
#         return fused_feat


# class FeatureFusionPerPair(nn.Module):
#     def __init__(self, num_channels):
#         super().__init__()
#         # 使用1x1卷积来统一通道数，并进行简单的特征融合
#         self.fusion_conv = nn.Conv2d(2 * num_channels, num_channels, 1)
#         # 自注意力机制可选
#         self.attention = SelfAttention(num_channels)
#         self.attention = ModalFusionSelfAttention(num_channels) 

#     def forward(self, fds_ir, fds_vis):
#         fused_features = []
#         for ir_feat, vis_feat in zip(fd_ir, fd_vis):
#             # 确保两个特征图的空间尺寸一致
#             if ir_feat.shape[-2:] != vis_feat.shape[-2:]:
#                 # 以较大的特征图尺寸为基准进行插值
#                 target_size = max(ir_feat.shape[-2:], vis_feat.shape[-2:])
#                 ir_feat = F.interpolate(ir_feat, size=target_size, mode='bilinear', align_corners=False)
#                 vis_feat = F.interpolate(vis_feat, size=target_size, mode='bilinear', align_corners=False)
            
#             # 拼接特征图
#             combined_feat = torch.cat([ir_feat, vis_feat], dim=1)
#             # 1x1卷积融合
#             fused_feat = self.fusion_conv(combined_feat)
#             # 自注意力处理
#             fused_feat = self.attention(fused_feat)
#             # 添加到结果列表
#             fused_features.append(fused_feat)

#         return fused_features

# self.cha_att = nn.Sequential(nn.Conv2d(self.out_channels * 2, self.out_channels // 2, (1, 1), (1, 1), 0, bias=True),
#                              nn.LeakyReLU(0.1),
#                              nn.Conv2d(self.out_channels // 2, self.out_channels * 2, (1, 1), (1, 1), 0, bias=True),
#                              nn.Sigmoid())
        
class FeatureFusionPerPair(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion_conv = None
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.device = device

    def forward(self, fds_ir, fds_vi):
        
        fused_features = []
        for ir_list, vi_list in zip(fds_ir, fds_vi):
            fused_list = []
            for ir_feat, vi_feat in zip(ir_list, vi_list):
                num_channels = ir_feat.size(1)
                fused_feat = self.process_pair(ir_feat, vi_feat, num_channels)
                # print("Type of fused_feat:", type(fused_feat))
                # print("size of fused_feat:", fused_feat.shape)
                # attention_module = ModalFusionSelfAttention(num_channels)
                # fused_feat = attention_module(fused_feat)
                fused_list.append(fused_feat)
            fused_features.append(fused_list)
        return fused_features

    def process_pair(self, ir_feat, vi_feat, num_channels):
        if self.fusion_conv is None or self.fusion_conv.out_channels != num_channels:
            self.fusion_conv = nn.Conv2d(2 * num_channels, num_channels, 1).to(self.device)
            
        # attention_module = AttnBlock(num_channels)
        
        combined_feat = torch.cat([ir_feat, vi_feat], dim=1)
        fused_feat = self.fusion_conv(combined_feat)
        # fused_feat = attention_module(fused_feat)
        return fused_feat

# class FeatureFusionPerPair(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.fusion_convs = {}
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     def forward(self, fd_ir, fd_vi):
#         fd_fusion = []
#         # 假设fd_ir和fd_vi是相同长度的列表
#         for ir_feat, vi_feat in zip(fd_ir, fd_vi):
#             num_channels = ir_feat.size(1)
#             if num_channels not in self.fusion_convs:
#                 # 动态创建卷积层以适应不同通道数的特征图
#                 self.fusion_convs[num_channels] = nn.Conv2d(2 * num_channels, num_channels, 1).to(self.device)
            
#             fused_feat = self.process_pair(ir_feat, vi_feat, num_channels)
#             fd_fusion.append(fused_feat)
#         return fd_fusion

#     def process_pair(self, ir_feat, vi_feat, num_channels):
#         fusion_conv = self.fusion_convs[num_channels]
#         combined_feat = torch.cat([ir_feat, vi_feat], dim=1)
#         fused_feat = fusion_conv(combined_feat)
#         return fused_feat

# fusion_module = FeatureFusionPerPair(num_channels=512)

# fused_features = fusion_module(fd_ir, fd_vis)

# class Fusion_module(nn.Module):
#     def __init__(self, channels=64, r=4):
#         super(Fusion_module, self).__init__()
#         inter_channels = int(channels // r)

#         self.Recalibrate = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(2 * channels, 2 * inter_channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([2 * inter_channels, 1, 1]),
#             # nn.LayerNorm(2 * inter_channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(2 * inter_channels, 2 * channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([2 * channels, 1, 1]),
#             # nn.LayerNorm(2 * channels),
#             nn.Sigmoid(),
#         )

#         self.channel_agg = nn.Sequential(
#             nn.Conv2d(2 * channels, channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([channels, 128, 128]),
#             # nn.LayerNorm(channels),
#             nn.ReLU(inplace=True),
#         )

#         self.local_att = nn.Sequential(
#             nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([inter_channels, 128, 128]),
#             # nn.LayerNorm(inter_channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([channels, 128, 128]),
#             # nn.LayerNorm(channels),
#         )

#         self.global_att = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([inter_channels, 1, 1]),
#             # nn.LayerNorm(inter_channels),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
#             nn.LayerNorm([channels, 1, 1]),
#             # nn.LayerNorm(channels),
#         )
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x1, x2):
#         _, c, _, _ = x1.shape
#         input = torch.cat([x1, x2], dim=1)
#         recal_w = self.Recalibrate(input)
#         recal_input = recal_w * input  # 先对特征进行一步自校正
#         recal_input = recal_input + input
#         x1, x2 = torch.split(recal_input, c, dim=1)
#         agg_input = self.channel_agg(recal_input)  # 进行特征压缩 因为只计算一个特征的权重
#         local_w = self.local_att(agg_input)  # 局部注意力 即spatial attention
#         global_w = self.global_att(agg_input)  # 全局注意力 即 channel attention
#         w = self.sigmoid(local_w * global_w)  # 计算特征x1的权重
#         xo = w * x1 + (1 - w) * x2  # fusion results  # 特征聚合
#         return xo

class Fusion_module(nn.Module):
    '''
    基于注意力的自适应特征聚合 Fusion_Module
    '''

    def __init__(self, channels=64, r=4):
        super(Fusion_module, self).__init__()
        inter_channels = int(channels // r)

        self.Recalibrate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * channels, 2 * inter_channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(2 * inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * inter_channels, 2 * channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(2 * channels),
            nn.Sigmoid(),
        )

        self.channel_agg = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            )

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            # nn.BatchNorm2d(channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x1, x2):
        _, c, _, _ = x1.shape
        input = torch.cat([x1, x2], dim=1)
        recal_w = self.Recalibrate(input)
        recal_input = recal_w * input ## 先对特征进行一步自校正
        recal_input = recal_input + input
        x1, x2 = torch.split(recal_input, c, dim =1)
        agg_input = self.channel_agg(recal_input) ## 进行特征压缩 因为只计算一个特征的权重
        local_w = self.local_att(agg_input)  ## 局部注意力 即spatial attention
        global_w = self.global_att(agg_input) ## 全局注意力 即 channel attention
        w = self.sigmoid(local_w * global_w) ## 计算特征x1的权重 
        xo = w * x1 + (1 - w) * x2 ## fusion results ## 特征聚合
        return xo

        
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备

# fusion_layers = [
#     Fusion_module(channels=128).to(device),
#     Fusion_module(channels=128).to(device),
#     Fusion_module(channels=128).to(device),
#     Fusion_module(channels=256).to(device),
#     Fusion_module(channels=256).to(device),
#     Fusion_module(channels=256).to(device),
#     Fusion_module(channels=384).to(device),
#     Fusion_module(channels=384).to(device),
#     Fusion_module(channels=384).to(device),
#     Fusion_module(channels=512).to(device),
#     Fusion_module(channels=512).to(device),
#     Fusion_module(channels=512).to(device)
# ]
fusion_layers = [
    Fusion_module(channels=128).to(device),
    Fusion_module(channels=128).to(device),
    Fusion_module(channels=128).to(device),
    Fusion_module(channels=256).to(device),
    Fusion_module(channels=256).to(device),
    Fusion_module(channels=256).to(device),
    Fusion_module(channels=512).to(device),
    Fusion_module(channels=512).to(device),
    Fusion_module(channels=512).to(device),
    Fusion_module(channels=1024).to(device),
    Fusion_module(channels=1024).to(device),
    Fusion_module(channels=1024).to(device),
    Fusion_module(channels=1024).to(device),
    Fusion_module(channels=1024).to(device),
    Fusion_module(channels=1024).to(device)
]

def fuse_features(fd_ir, fd_vi):
    fds = []  # 最终的融合特征列表
    for time_step in range(3):  # 外循环遍历每个时间步
        fused_time_step = []
        for idx, fusion_layer in enumerate(fusion_layers):  # 内循环遍历每个特征图
            ir_feature = fd_ir[time_step][idx].to(device)  # 确保特征在正确的设备上
            vi_feature = fd_vi[time_step][idx].to(device)  # 确保特征在正确的设备上
            fused_feature = fusion_layer(ir_feature, vi_feature)  # 使用对应的fusion模块进行融合
            fused_time_step.append(fused_feature)  # 将融合后的特征加入到列表中
        fds.append(fused_time_step)  # 将每个时间步融合后的结果加入到fds中
    return fds



# fusion_layers = [
#     Fusion_module(channels=128),
#     Fusion_module(channels=128),
#     Fusion_module(channels=128),
#     Fusion_module(channels=256),
#     Fusion_module(channels=256),
#     Fusion_module(channels=256),
#     Fusion_module(channels=384),
#     Fusion_module(channels=384),
#     Fusion_module(channels=384),
#     Fusion_module(channels=512),
#     Fusion_module(channels=512),
#     Fusion_module(channels=512)
# ]


# def fuse_features(fd_ir, fd_vi):
#     fds = []  # 最终的融合特征列表
#     for time_step in range(5):  # 外循环遍历每个时间步
#         fused_time_step = []
#         for idx, fusion_layer in enumerate(fusion_layers):  # 内循环遍历每个特征图
#             ir_feature = fd_ir[time_step][idx]  # 获取红外特征
#             vi_feature = fd_vi[time_step][idx]  # 获取可见光特征
#             fused_feature = fusion_layer(ir_feature, vi_feature)  # 使用对应的fusion模块进行融合
#             fused_time_step.append(fused_feature)  # 将融合后的特征加入到列表中
#         fds.append(fused_time_step)  # 将每个时间步融合后的结果加入到fds中
#     return fds







