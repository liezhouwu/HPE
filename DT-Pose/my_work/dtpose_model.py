"""MMFi model adapted from DT-Pose official_code/model/model.py (2fbbef2)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from einops import repeat, rearrange
from einops.layers.torch import Rearrange
from timm.layers import trunc_normal_
from timm.models.vision_transformer import Block


def random_indexes(size : int):
    forward_indexes = np.arange(size)
    np.random.shuffle(forward_indexes)
    backward_indexes = np.argsort(forward_indexes)
    return forward_indexes, backward_indexes

def take_indexes(sequences, indexes):
    return torch.gather(sequences, 0, repeat(indexes, 't b -> t b c', c=sequences.shape[-1]))

class PatchShuffle(torch.nn.Module):
    def __init__(self, ratio) -> None:
        super().__init__()
        self.ratio = ratio

    def forward(self, patches : torch.Tensor):
        T, B, C = patches.shape
        remain_T = int(T * (1 - self.ratio))

        indexes = [random_indexes(T) for _ in range(B)]
        forward_indexes = torch.as_tensor(np.stack([i[0] for i in indexes], axis=-1), dtype=torch.long).to(patches.device)
        backward_indexes = torch.as_tensor(np.stack([i[1] for i in indexes], axis=-1), dtype=torch.long).to(patches.device)

        patches = take_indexes(patches, forward_indexes)
        patches = patches[:remain_T]

        return patches, forward_indexes, backward_indexes

class MAE_Encoder(torch.nn.Module):
    def __init__(self,
                 image_size=(114,10),   # 32
                 patch_size=(2,2),   # 2
                 emb_dim=256,
                 num_layer=12,  # 12
                 num_head=4,
                 input_dim=3,
                 mask_ratio=0.75,
                 ) -> None:
        super().__init__()

        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, emb_dim))
        # self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size // patch_size) ** 2, 1, emb_dim))
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size[0] // patch_size[0]) *(image_size[1] // patch_size[1]), 1, emb_dim))
        self.shuffle = PatchShuffle(mask_ratio)

        # self.patchify = torch.nn.Conv2d(3, emb_dim, patch_size, patch_size)
        self.patchify = torch.nn.Conv2d(input_dim, emb_dim, (patch_size[0], patch_size[1]),(patch_size[0], patch_size[1]))

        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])

        self.layer_norm = torch.nn.LayerNorm(emb_dim)

        self.init_weight()


    def init_weight(self):
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def feature_extract(self, img):
        batch_num, anntena_num, subcarrier_num, frequency_num = img.size()
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> (h w) b c')
        patches = patches + self.pos_embedding
        patches = torch.cat([self.cls_token.expand(-1, patches.shape[1], -1), patches], dim=0)
        patches = rearrange(patches, 't b c -> b t c')
        features = self.layer_norm(self.transformer(patches))[:,0,:]
        return features

    def forward(self, img):
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> (h w) b c')
        patches = patches + self.pos_embedding

        patches, forward_indexes, backward_indexes = self.shuffle(patches)

        patches = torch.cat([self.cls_token.expand(-1, patches.shape[1], -1), patches], dim=0)
        patches = rearrange(patches, 't b c -> b t c')
        features = self.layer_norm(self.transformer(patches))
        features = rearrange(features, 'b t c -> t b c')

        return features, backward_indexes

class MAE_Decoder(torch.nn.Module):
    def __init__(self,
                 image_size=(114,10),   # 32
                 patch_size=(2,2),
                 emb_dim=256,
                 num_layer=4,    # 4
                 num_head=4,
                 output_dim=3
                 ) -> None:
        super().__init__()

        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, emb_dim))
        # self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size // patch_size) ** 2 + 1, 1, emb_dim))
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size[0] // patch_size[0]) *(image_size[1] // patch_size[1]) + 1, 1, emb_dim))
        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head) for _ in range(num_layer)])

        # self.head = torch.nn.Linear(emb_dim, 3 * patch_size ** 2 )
        self.head = torch.nn.Linear(emb_dim, output_dim * patch_size[0] * patch_size[1])   # 3
        self.patch2img = Rearrange('(h w) b (c p1 p2) -> b c (h p1) (w p2)', p1=patch_size[0], p2=patch_size[1], h=image_size[0]//patch_size[0])

        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.mask_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, features, backward_indexes):
        T = features.shape[0]
        backward_indexes = torch.cat([torch.zeros(1, backward_indexes.shape[1]).to(backward_indexes), backward_indexes + 1], dim=0)
        features = torch.cat([features, self.mask_token.expand(backward_indexes.shape[0] - features.shape[0], features.shape[1], -1)], dim=0)
        features = take_indexes(features, backward_indexes)
        features = features + self.pos_embedding

        features = rearrange(features, 't b c -> b t c')
        features = self.transformer(features)
        features = rearrange(features, 'b t c -> t b c')
        features = features[1:] # remove global feature

        patches = self.head(features)
        mask = torch.zeros_like(patches)
        mask[T-1:] = 1
        mask = take_indexes(mask, backward_indexes[1:] - 1)
        img = self.patch2img(patches)
        mask = self.patch2img(mask)

        return img, mask

class MAE_ViT(torch.nn.Module):
    def __init__(self,
                 image_size=(114, 10),   # 32
                 patch_size=(2,2),
                 emb_dim=256,   # 256
                 encoder_layer=12,
                 encoder_head=4,
                 decoder_layer=4,
                 decoder_head=4,
                 input_dim=3,
                 mask_ratio=0.75,
                 ) -> None:
        super().__init__()

        self.encoder = MAE_Encoder(image_size, patch_size, emb_dim, encoder_layer, encoder_head, input_dim, mask_ratio)
        self.decoder = MAE_Decoder(image_size, patch_size, emb_dim, decoder_layer, decoder_head, input_dim)
        # projector
        self.predictor = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(),
        )

    def forward(self, img, flag):
        features, backward_indexes = self.encoder(img)
        if flag == "test":
            unmasked_features = self.encoder.feature_extract(img)
            predicted_img, mask = self.decoder(features,  backward_indexes)
            return predicted_img, mask, unmasked_features
        else:
            predicted_img, mask = self.decoder(features,  backward_indexes)
            cl_feature = self.predictor(features[1:,:,:].mean(0))
            return predicted_img, mask, features[0], cl_feature


class GraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvLayer, self).__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        x = torch.matmul(adj, x)
        x = self.fc(x)
        return self.relu(x)


class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead):
        super(CustomTransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(0.1)
        self.dropout2 = nn.Dropout(0.1)
        self.attn_weights = None

    def forward(self, src):
        src2, attn_weights = self.self_attn(src, src, src, need_weights=True)
        self.attn_weights = attn_weights
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        # FFN
        src2 = self.linear2(F.relu(self.linear1(src)))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src




class ViT_Pose_Decoder(torch.nn.Module):
    def __init__(self, encoder: MAE_Encoder) -> None:
        super().__init__()
        self.keypoints = 17
        # pretrain model
        self.cls_token = encoder.cls_token
        self.pos_embedding = encoder.pos_embedding
        self.patchify = encoder.patchify
        self.transformer = encoder.transformer
        self.layer_norm = encoder.layer_norm
        self.emb_dim = self.cls_token.size()[2]
        for p in self.parameters():
            p.requires_grad = False

        # Task Prompt
        self.pose_prompt = nn.Parameter(torch.zeros(self.emb_dim, self.keypoints))
        trunc_normal_(self.pose_prompt, std=.02)
        # GCN
        self.gconv1 = GraphConvLayer(self.emb_dim, self.emb_dim)
        self.gconv2 = GraphConvLayer(self.emb_dim, self.emb_dim)
        self.gconv3 = GraphConvLayer(self.emb_dim, self.emb_dim)
        self.register_buffer("adj_matrix", self.generate_adjacency_matrix(), persistent=False)
        # Transformer
        self.transformer_encoder1 = CustomTransformerEncoderLayer(d_model=self.emb_dim, nhead=4)
        self.transformer_encoder2 = CustomTransformerEncoderLayer(d_model=self.emb_dim, nhead=4)
        self.transformer_encoder3 = CustomTransformerEncoderLayer(d_model=self.emb_dim, nhead=4)
        self.fc= nn.Sequential(
            nn.Linear(self.emb_dim, self.emb_dim//4),
            nn.ReLU(),
            nn.Linear(self.emb_dim//4, 3)
        )


    def forward(self, img):
        # b 3 114 10 -> b 297 3 114 10
        batch_num, anntena_num, subcarrier_num, frequency_num = img.size()
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> (h w) b c')
        patches = patches + self.pos_embedding
        patches = torch.cat([self.cls_token.expand(-1, patches.shape[1], -1), patches], dim=0)
        patches = rearrange(patches, 't b c -> b t c')
        features = self.layer_norm(self.transformer(patches))
        features = features[:,1:,:].mean(1)

        # reshape
        x = features.unsqueeze(2).expand(batch_num, self.emb_dim, self.keypoints)
        # task prompt
        x = x + self.pose_prompt.unsqueeze(0).expand(batch_num, -1, -1)
        x = x.permute(0, 2, 1)

        # GCN
        adj = self.adj_matrix
        x = self.gconv1(x, adj)
        x = self.gconv2(x, adj)
        x = self.gconv3(x, adj)
        # Transformer
        x = self.transformer_encoder1(x)
        x = self.transformer_encoder2(x)
        x = self.transformer_encoder3(x)
        # linear
        pose = self.fc(x)
        return pose, features

    def generate_adjacency_matrix(self):
        adj_matrix = torch.zeros((self.keypoints, self.keypoints))
        connections = [
            [0, 1], [1, 2], [2, 3],
            [0, 4], [4, 5], [5, 6],
            [0, 7], [7, 8], [8, 9], [9, 10],
            [8, 11], [11, 12], [12, 13],
            [8, 14], [14, 15], [15, 16],
        ]
        for i, j in connections:
            adj_matrix[i, j] = adj_matrix[j, i] = 1
        return adj_matrix
