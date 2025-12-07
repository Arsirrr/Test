import torch
import torch.nn as nn
import torch.nn.functional as F
from model.usfm_seg import VisionTransformer, DecoderCup, SegmentationHead

# ==========================================
# 1. MSCG / CrossGL (直接在此定义，避免导入错误)
# ==========================================
class SSC(nn.Module):
    def __init__(self, in_ch, groups=4):
        """Multi-scale spatial convolution aggregation"""
        super(SSC, self).__init__()
        assert in_ch % groups == 0
        group_ch = in_ch // groups
        self.group_ch = group_ch
        self.conv = nn.ModuleList([
            nn.Conv2d(group_ch, group_ch, 1, 1, 0)
        ])
        for i in range(1, groups):
            self.conv.append(
                nn.Conv2d(group_ch, group_ch, 3, 1, padding=i, dilation=i, bias=False)
            )
        self.bn = nn.BatchNorm2d(in_ch)
        self.relu = nn.ReLU()

    def forward(self, x):
        groups = torch.split(x, self.group_ch, dim=1)
        features = []
        for i, group in enumerate(groups):
            features.append(self.conv[i](group))
        features = torch.cat(features, dim=1)
        features = self.bn(features)
        features += x
        features = self.relu(features)
        return features

class MSCG(nn.Module): 
    """
    即原 fusion_task.py 中的 CrossGL，这里重命名为 MSCG 以符合论文
    """
    def __init__(self, sr_ch, seg_ch, hidden_dim=64, groups=4):
        super(MSCG, self).__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(sr_ch+seg_ch, hidden_dim, 1, 1),
            SSC(hidden_dim, groups=groups)
        )
        self.sr_att = nn.Sequential(
            nn.Conv2d(hidden_dim, sr_ch, 1, 1),
            nn.Sigmoid()
        )
        self.seg_att = nn.Sequential(
            nn.Conv2d(hidden_dim, seg_ch, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, sr_fe, seg_fe):
        # 1. 对齐尺寸 (以 Seg 为基准)
        if sr_fe.shape[-2:] != seg_fe.shape[-2:]:
            sr_fe_resized = F.interpolate(sr_fe, size=seg_fe.shape[-2:], mode='bilinear', align_corners=False)
        else:
            sr_fe_resized = sr_fe
            
        cat = torch.cat([sr_fe_resized, seg_fe], dim=1)
        fusion = self.fusion(cat)
        
        # 生成 Attention Map
        sr_att = self.sr_att(fusion)
        seg_att = self.seg_att(fusion)
        
        # 2. 应用 Attention
        # Seg 分支
        seg_out = seg_att * seg_fe + seg_fe
        
        # SR 分支 (Attention Map 恢复尺寸)
        if sr_att.shape[-2:] != sr_fe.shape[-2:]:
            sr_att = F.interpolate(sr_att, size=sr_fe.shape[-2:], mode='bilinear', align_corners=False)
            
        sr_out = sr_att * sr_fe + sr_fe
        
        return sr_out, seg_out

# ==========================================
# 2. SR Decoder
# ==========================================
class SR_Decoder(nn.Module):
    def __init__(self, embed_dim=768, upscale_factor=2):
        super().__init__()
        
        self.conv_head = nn.Sequential(
            nn.Conv2d(embed_dim, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.upsample = nn.Sequential(
            nn.Conv2d(256, 64 * (upscale_factor ** 2), 3, 1, 1),
            nn.PixelShuffle(upscale_factor), 
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.final_conv = nn.Conv2d(64, 3, 3, 1, 1) 

    def forward(self, x, input_size):
        B, N, C = x.shape
        H = int(N**0.5)
        W = H
        x = x.permute(0, 2, 1).view(B, C, H, W)
        
        # 1. 恢复到 Input Size
        x = self.conv_head(x)
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
        
        # 2. 超分上采样
        feat = self.upsample(x)
        out = self.final_conv(feat)
        
        return feat, out

# ==========================================
# 3. Main Model: USFM_DS2F
# ==========================================
class USFM_DS2F(nn.Module):
    def __init__(self, img_size=224, num_classes=2, upscale_rate=2, pretrained_checkpoint=None):
        super().__init__()
        
        # A. Shared Encoder (ViT Backbone)
        self.shared_encoder = VisionTransformer(
            img_size=img_size, 
            num_classes=num_classes, 
            pretrained=False, 
            skip_decoder=True 
        )
        
        # B. Segmentation Stream
        # 使用默认初始化 (期待 Skip Connection)
        self.seg_decoder = DecoderCup() 
        self.seg_head = SegmentationHead(in_channels=16, out_channels=num_classes)
        
        # C. Super-Resolution Stream
        self.sr_decoder = SR_Decoder(embed_dim=768, upscale_factor=upscale_rate)
        
        # D. Fusion Module (MSCG)
        self.fusion = MSCG(sr_ch=64, seg_ch=16, hidden_dim=64)
        
        # E. Proxy Heads
        self.proxy_seg_head = SegmentationHead(in_channels=16, out_channels=num_classes)
        self.proxy_sr_head = nn.Conv2d(64, 3, 3, 1, 1)
        
        # F. 权重加载
        if pretrained_checkpoint:
            self._load_backbone_weights(pretrained_checkpoint)

    def _load_backbone_weights(self, checkpoint_path):
        print(f"INFO: Loading ViT Backbone from {checkpoint_path}...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
            
            backbone_dict = {}
            for k, v in state_dict.items():
                if k.startswith('transformer'):
                    backbone_dict[k] = v
                elif k.startswith('usfm.transformer'):
                    backbone_dict[k.replace('usfm.', '')] = v
            
            msg = self.shared_encoder.load_state_dict(backbone_dict, strict=False)
            print(f"INFO: ViT Backbone loaded. Missing keys: {len(msg.missing_keys)}")
        except Exception as e:
            print(f"WARNING: Failed to load backbone: {e}")

    def forward(self, x):
        input_size = x.shape[-2:]
        
        # 1. Shared Encoder
        # 获取 encoded_feat 和 skip_features (中间层特征)
        enc_feat, _, skip_features = self.shared_encoder.transformer(x)
        
        # 2. Seg Stream
        # 传入 features=skip_features 解决 768 vs 512 的通道报错
        f_seg = self.seg_decoder(enc_feat, features=skip_features) 
        o_seg = self.seg_head(f_seg)
        
        # 3. SR Stream
        f_sr, o_sr = self.sr_decoder(enc_feat, input_size)
        
        # 4. Fusion & Interaction
        f_sr_fuse, f_seg_fuse = self.fusion(f_sr, f_seg)
        
        # 5. Proxy Outputs
        o_proxy_seg = self.proxy_seg_head(f_seg_fuse)
        o_proxy_sr = self.proxy_sr_head(f_sr_fuse)
        
        # 6. 最终尺寸对齐
        if o_seg.shape[-2:] != input_size:
            o_seg = F.interpolate(o_seg, size=input_size, mode='bilinear', align_corners=False)
        
        if o_proxy_seg.shape[-2:] != input_size:
            o_proxy_seg = F.interpolate(o_proxy_seg, size=input_size, mode='bilinear', align_corners=False)

        return o_seg, o_sr, o_proxy_seg, o_proxy_sr