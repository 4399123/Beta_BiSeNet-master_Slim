import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BatchNorm2d
from torch.cuda.amp import autocast
from .inceptionnext_atto import InceptionNeXt_Atto
from .fastefficientbisenet_inceptionnext_atto_sppf import ConvBNReLU, SPPF, UAFM, SegmentationHead


class DWSepConvBNReLU(nn.Module):
    """深度可分离卷积: DW3x3-BN-ReLU + PW1x1-BN-ReLU，用于 1/4 高分辨率段控制算力"""

    def __init__(self, in_chan, out_chan, ks=3):
        super(DWSepConvBNReLU, self).__init__()
        self.dw = ConvBNReLU(in_chan, in_chan, ks=ks, padding=ks // 2, groups=in_chan)
        self.pw = ConvBNReLU(in_chan, out_chan, ks=1, padding=0)

    def forward(self, x):
        return self.pw(self.dw(x))


class DetailBranch(nn.Module):
    """
    1/4 细节分支: 1x1 投影 + DW3x3。
    产线图像的浅层特征含金属反光、纹理、灰尘等噪声，先做一次局部滤波再参与融合。
    """

    def __init__(self, in_chan, out_chan):
        super(DetailBranch, self).__init__()
        self.proj = ConvBNReLU(in_chan, out_chan, ks=1, padding=0)
        self.dw = ConvBNReLU(out_chan, out_chan, ks=3, padding=1, groups=out_chan)

    def forward(self, x):
        return self.dw(self.proj(x))


class BilinearUp2x(nn.Module):
    """默认方案: 先 1x1 降通道 (在 1/8 上算，省算力)，再固定 2 倍双线性上采样"""

    def __init__(self, in_chan, out_chan):
        super(BilinearUp2x, self).__init__()
        self.reduce = ConvBNReLU(in_chan, out_chan, ks=1, padding=0)

    def forward(self, x):
        x = self.reduce(x)
        # 固定 scale_factor，ONNX 中为常量 Resize，不产生动态 Shape 子图
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)


class PixelShuffleUp2x(nn.Module):
    """
    对比方案: 亚像素卷积上采样。
    DW3x3 提供邻域上下文 -> PW1x1 生成 4*C 通道 -> PixelShuffle(2) -> BN-ReLU。
    PixelShuffle 导出 ONNX 为 DepthToSpace，TensorRT 原生支持。
    PW 权重用 ICNR 初始化，训练初期等价于最近邻上采样，抑制棋盘格伪影。
    """

    def __init__(self, in_chan, out_chan, scale=2):
        super(PixelShuffleUp2x, self).__init__()
        self.scale = scale
        self.dw = ConvBNReLU(in_chan, in_chan, ks=3, padding=1, groups=in_chan)
        self.pw = nn.Conv2d(in_chan, out_chan * scale * scale, kernel_size=1, bias=False)
        self.shuffle = nn.PixelShuffle(scale)
        self.bn = BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)
        self._icnr_init()

    def _icnr_init(self):
        r2 = self.scale * self.scale
        out_c = self.pw.out_channels // r2
        sub = torch.empty(out_c, self.pw.in_channels, 1, 1)
        nn.init.kaiming_normal_(sub, mode='fan_out', nonlinearity='relu')
        # PixelShuffle 中输出通道 c 取输入通道 [c*r2, (c+1)*r2)，按此顺序复制
        self.pw.weight.data.copy_(sub.repeat_interleave(r2, dim=0))

    def forward(self, x):
        x = self.dw(x)
        x = self.shuffle(self.pw(x))
        return self.relu(self.bn(x))


class SpatialUAFM(nn.Module):
    """
    空间注意力版 UAFM (PP-LiteSeg UAFM_SpAtten 思路)。
    用高/低层特征各自的通道均值和通道最大值 (共 4 张图) 生成逐像素权重 alpha:
        out = alpha * high + (1 - alpha) * low
    让高层语义决定每个像素取多少细节，背景纹理处的浅层噪声被压低。
    要求 high 与 low 已同尺寸、同通道。
    """

    def __init__(self, chan):
        super(SpatialUAFM, self).__init__()
        self.atten = nn.Sequential(
            ConvBNReLU(4, 2, ks=3, padding=1),
            nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(1),
        )
        self.conv_out = DWSepConvBNReLU(chan, chan)

    def forward(self, x_high, x_low):
        stats = torch.cat([
            torch.mean(x_high, dim=1, keepdim=True),
            torch.max(x_high, dim=1, keepdim=True)[0],
            torch.mean(x_low, dim=1, keepdim=True),
            torch.max(x_low, dim=1, keepdim=True)[0],
        ], dim=1)
        alpha = torch.sigmoid(self.atten(stats))
        out = x_high * alpha + x_low * (1 - alpha)
        return self.conv_out(out)


class LiteSegHead(nn.Module):
    """1/4 分辨率轻量输出头: DW3x3+PW -> Dropout -> 1x1 分类 -> 对 logits 做 4 倍双线性"""

    def __init__(self, in_chan, mid_chan, n_classes, scale_factor=4):
        super(LiteSegHead, self).__init__()
        self.conv = DWSepConvBNReLU(in_chan, mid_chan)
        self.dropout = nn.Dropout(0.1)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=True)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.conv(x)
        x = self.dropout(x)
        x = self.conv_out(x)
        if self.scale_factor > 1:
            x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        return x


class FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4(nn.Module):
    """
    在 FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF 基础上:
      - 骨干多取 1/4 特征；
      - 1/8 融合特征经 2 倍上采样后，与 1/4 细节分支做空间门控融合；
      - 输出头移到 1/4，logits 最后 4 倍上采样 (原为 1/8 输出 + 8 倍上采样)。
    backbone / proj_c3~c5 / sppf / fuse_context / fuse_final / aux_head_* 与原模型同名同形，
    可用原模型权重 strict=False 加载后微调；原 head.* 会作为 unexpected keys 被忽略。

    up_mode: 'bilinear' (默认) 或 'pixelshuffle' (对比版)
    """

    def __init__(self, n_classes, aux_mode='train', use_fp16=False, img_size=(512, 512),
                 up_mode='bilinear', s4_chan=64):
        super(FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4, self).__init__()
        self.use_fp16 = use_fp16
        self.aux_mode = aux_mode
        self.img_size = img_size
        self.up_mode = up_mode

        # 1. 骨干网络 (输出 1/4, 1/8, 1/16, 1/32)
        self.backbone = InceptionNeXt_Atto(return_s4=True)

        self.c2_chan = 40   # Stride 4
        self.c3_chan = 80   # Stride 8
        self.c4_chan = 160  # Stride 16
        self.c5_chan = 320  # Stride 32

        # 投影层 (与原模型一致)
        self.proj_c5 = ConvBNReLU(self.c5_chan, 128, ks=1, padding=0)
        self.proj_c4 = ConvBNReLU(self.c4_chan, 128, ks=1, padding=0)
        self.proj_c3 = ConvBNReLU(self.c3_chan, 128, ks=1, padding=0)

        # 2. SPPF
        self.sppf = SPPF(in_channels=128, out_channels=128, k=5)

        # 3. 1/32 -> 1/16 -> 1/8 融合 (与原模型一致)
        self.fuse_context = UAFM(high_chan=128, low_chan=128, out_chan=128)
        self.fuse_final = UAFM(high_chan=128, low_chan=128, out_chan=128)

        # 4. 1/8 -> 1/4 引导上采样
        self.proj_c2 = DetailBranch(self.c2_chan, s4_chan)
        if up_mode == 'bilinear':
            self.up_8to4 = BilinearUp2x(128, s4_chan)
        elif up_mode == 'pixelshuffle':
            self.up_8to4 = PixelShuffleUp2x(128, s4_chan, scale=2)
        else:
            raise ValueError(f'unknown up_mode: {up_mode}')
        self.fuse_s4 = SpatialUAFM(s4_chan)

        # 5. 输出头 (1/4 -> 原图, scale_factor=4)
        self.head_s4 = LiteSegHead(s4_chan, s4_chan, n_classes, scale_factor=4)

        # 6. 辅助头 (与原模型一致)
        if self.aux_mode == 'train':
            self.aux_head_c4 = SegmentationHead(128, n_classes, scale_factor=16)
            self.aux_head_c5 = SegmentationHead(128, n_classes, scale_factor=32)

    def forward(self, x):
        with autocast(enabled=self.use_fp16):
            # Encoder
            feat4, feat8, feat16, feat32 = self.backbone(x)

            # Projections
            c5 = self.proj_c5(feat32)
            c4 = self.proj_c4(feat16)
            c3 = self.proj_c3(feat8)
            c2 = self.proj_c2(feat4)

            # SPPF
            c5_sppf = self.sppf(c5)

            # 1/32 -> 1/16 -> 1/8
            feat_context = self.fuse_context(c5_sppf, c4)
            feat_s8 = self.fuse_final(feat_context, c3)

            # 1/8 -> 1/4: 上采样后与细节分支做空间门控融合
            feat_s8_up = self.up_8to4(feat_s8)
            feat_s4 = self.fuse_s4(feat_s8_up, c2)

            # Output Head (H, W 为 32 的倍数时，4 倍上采样必然对齐原图)
            logits = self.head_s4(feat_s4)

            if self.aux_mode == 'train':
                aux_out1 = self.aux_head_c4(c4)
                aux_out2 = self.aux_head_c5(c5_sppf)
                return logits, aux_out1, aux_out2

            elif self.aux_mode == 'eval':
                return logits,

            elif self.aux_mode == 'pred':
                pred = torch.argmax(logits, dim=1)
                return pred.float()  # trt11,不能使用float(),否则会报错
            else:
                raise NotImplementedError


class FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4_PS(FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4):
    """PixelShuffle 对比版: 1/8 -> 1/4 上采样改为亚像素卷积，其余结构与默认版完全相同"""

    def __init__(self, n_classes, aux_mode='train', use_fp16=False, img_size=(512, 512), s4_chan=64):
        super(FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4_PS, self).__init__(
            n_classes, aux_mode=aux_mode, use_fp16=use_fp16, img_size=img_size,
            up_mode='pixelshuffle', s4_chan=s4_chan)


if __name__ == "__main__":
    img_height, img_width = 640, 640
    n_classes = 9
    for cls in (FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4, FastEfficientBiSeNet_InceptionNeXt_Atto_SPPF_S4_PS):
        net = cls(n_classes=n_classes, aux_mode='train')
        net.train()
        in_ten = torch.randn(2, 3, img_height, img_width)
        out, aux1, aux2 = net(in_ten)
        print(cls.__name__, out.shape, aux1.shape, aux2.shape)
        assert out.shape[2:] == (img_height, img_width), "Output shape mismatch!"
