"""The CSI-only forward path of official_code/MMFi_HPE/X_Fi.py (MIT)."""
import torch
from torch import nn
from torch.nn import functional as F

from models.mynetwork import resize_csi


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size = 512, num_heads = 8, dropout = 0.0):
        super(MultiHeadAttention,self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.qkv = nn.Linear(emb_size, emb_size*3)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)
        self.pool = nn.AdaptiveAvgPool2d((32,None))

    def forward(self, x):
        batch, tokens, _ = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, self.num_heads, -1, 3)
        queries, keys, values = qkv.permute(4, 0, 2, 1, 3).unbind(0)
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)

        scaling = self.emb_size ** (1/2)
        att = F.softmax(energy, dim=-1) / scaling
        att = self.att_drop(att)
        # sum up over the third axis
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = out.transpose(1, 2).flatten(2)
        out = self.projection(out)
        out = self.pool(out)
        return out

class qkv_Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super(qkv_Attention,self).__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, dim * 3, bias = False)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)


        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, qkv):
        q, k, v = (t.unflatten(-1, (self.heads, -1)).transpose(1, 2) for t in qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).flatten(2)
        return self.to_out(out)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super(FeedForward,self).__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class kv_projection(nn.Module):
    def __init__(self, dim, expension = 2):
        super(kv_projection,self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.MLP = nn.Sequential(
            nn.Linear(dim, dim * expension),
            nn.LayerNorm(dim * expension),
            nn.ReLU(),
            nn.Linear(dim * expension, dim)
        )
        # self.to_q = nn.Linear(dim, dim, bias = False)
        self.to_k = nn.Linear(dim, dim, bias = False)
        self.to_v = nn.Linear(dim, dim, bias = False)

    def forward(self, x):
        x = self.MLP(x)
        # q = self.to_q(self.norm(x))
        k = self.to_k(self.norm(x))
        v = self.to_v(self.norm(x))
        kv = [k, v]
        return kv


class cross_modal_transformer(nn.Module):
    def __init__(self, num_feature=32, max_num_modality=5, dim_expansion=2, emb_size = 512, num_heads = 8, dropout=0.):
        super(cross_modal_transformer,self).__init__()
        self.attention = MultiHeadAttention(emb_size, num_heads, dropout)
        self.ffw = FeedForward(emb_size, emb_size*dim_expansion, dropout)
        self.pool = nn.AdaptiveAvgPool2d((32,None))

    def forward(self, feature_embedding):
        feature_embedding_ = self.attention(feature_embedding) + self.pool(feature_embedding)
        out_feature_embedding = self.ffw(feature_embedding_) + feature_embedding_
        return out_feature_embedding

class fusion_transformer(nn.Module):
    def __init__(self, dim, hidden_dim, num_heads, dim_heads):
        super(fusion_transformer,self).__init__()
        self.mutihead_attention = qkv_Attention(dim, num_heads, dim_heads)
        self.feed_forward = FeedForward(dim, hidden_dim)

    def forward(self, feature_embedding, kv):
        qkv = (feature_embedding, kv[0], kv[1])
        x = self.mutihead_attention(qkv) + feature_embedding
        new_feature_embedding = self.feed_forward(x) + x
        return new_feature_embedding


class regression_Head(nn.Sequential):
    def __init__(self, emb_size=512, num_classes=17*3):
        super(regression_Head,self).__init__()
        self.norm = nn.LayerNorm(emb_size)
        self.fc = nn.Linear(emb_size, num_classes)

    def forward(self, x):
        x = torch.mean(x, dim=1)
        x = self.norm(x)
        x = self.fc(x)
        x = x.view(x.size(0), 17, 3)
        return x



class X_Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep the official WiFi slot (4) so the published state dict can be checked.
        self.kv_layers = nn.ModuleDict({"4": kv_projection(512, 2)})
        self.cross_attention_transformers = nn.Module()
        self.cross_attention_transformers.transformer_layers = nn.ModuleDict({
            "4": fusion_transformer(512, 512, 8, 64),
        })
        self.cross_modal_transformer = cross_modal_transformer()
        self.regression_head = regression_Head()

    def forward(self, feature):
        kv = self.kv_layers["4"](feature)
        embedding = self.cross_modal_transformer(feature)
        cross_attention = self.cross_attention_transformers.transformer_layers["4"]
        for _ in range(4):
            embedding = self.cross_modal_transformer(cross_attention(embedding, kv))
        return self.regression_head(embedding)


class XFiCSI(nn.Module):
    def __init__(self, pose_model):
        super().__init__()
        self.feature_extractor = nn.Module()
        self.feature_extractor.csi_extractor = nn.Module()
        self.feature_extractor.csi_extractor.part = nn.Sequential(
            pose_model.encoder_conv1, pose_model.encoder_bn1, pose_model.encoder_relu,
            pose_model.encoder_layer1, pose_model.encoder_layer2,
            pose_model.encoder_layer3, pose_model.encoder_layer4,
        ).requires_grad_(False).eval()
        self.linear_projector = nn.Module()
        self.linear_projector.csi_linear_projection = nn.Sequential(
            nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(17 * 4, 32), nn.ReLU(),
        )
        self.X_Fusion_block = X_Fusion()

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def forward(self, csi):
        with torch.no_grad():
            features = self.feature_extractor.csi_extractor.part(resize_csi(csi)).flatten(2)
        projected = self.linear_projector.csi_linear_projection(features).transpose(1, 2)
        return self.X_Fusion_block(projected)
