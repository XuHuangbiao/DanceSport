from torch import nn
import torch
import torch.nn.functional as F
import numpy as np
import copy
from models.transformer import Transformer
from models.vificlip import returnCLIP
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
import torch.nn.init as init
import math
from torch.autograd import Variable


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0., max_len=136):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        pe = Variable(self.pe[:x.size(0), :], requires_grad=False)

        x = x + pe
        return self.dropout(x)


class HierarchicalActionGraphGuidance(nn.Module):
    """Hierarchical Multidimensional Action Graph Guidance (H-MAG²) Module"""
    def __init__(self, input_dim, hidden_dim, dropout):
        super(HierarchicalActionGraphGuidance, self).__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, input_dim)
        self.relu = nn.ReLU(True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.drop(x)
        x = self.conv2(x, edge_index)
        return x


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        try:
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0)
        except AttributeError:
            pass


# H-MLAVL: Hierarchical Multidimensional Language-guided Audio-Visual Learning
class HMLAVL(nn.Module):
    """
    Hierarchical Multidimensional Language-guided Audio-Visual Learning Framework
    Components:
    - S²CE: Shared-Specific Context Encoder
    - H-MAG²: Hierarchical Multidimensional Action Graph Guidance
    - AVCF: Audio-Visual Cross-modal Fusion
    - DPG: Dual-branch Prompt-guided Grading
    """
    def __init__(self, in_dim, hidden_dim, n_head, n_encoder, n_decoder, n_query, dropout, config, class_names):
        super(HMLAVL, self).__init__()
        # Shared-Specific Context Encoder (S²CE) - Visual branch
        self.in_proj = nn.Sequential(
            nn.Conv1d(kernel_size=1, in_channels=in_dim, out_channels=in_dim // 2),
            nn.BatchNorm1d(in_dim // 2),
            nn.ReLU(True),
            nn.Conv1d(kernel_size=1, in_channels=in_dim // 2, out_channels=hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        )
        
        # S²CE - Audio branch
        audio_dim = 768
        self.in_proj_audio = nn.Sequential(
            nn.Conv1d(kernel_size=1, in_channels=audio_dim, out_channels=audio_dim // 2),
            nn.BatchNorm1d(audio_dim // 2),
            nn.ReLU(True),
            nn.Conv1d(kernel_size=1, in_channels=audio_dim // 2, out_channels=hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        )
        
        text_dim = 512
        self.in_proj_text = nn.Sequential(
            nn.Conv1d(kernel_size=1, in_channels=text_dim, out_channels=hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(True),
            nn.Conv1d(kernel_size=1, in_channels=hidden_dim, out_channels=hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        )

        # Audio-Visual Cross-modal Fusion (AVCF) - Fusion projection
        self.fusion_proj = nn.Sequential(
            nn.Conv1d(kernel_size=1, in_channels=hidden_dim * 2, out_channels=hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(True),
            nn.Conv1d(kernel_size=1, in_channels=hidden_dim, out_channels=hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        )

        # S²CE - Shared encoder
        self.transformer = Transformer(
            d_model=hidden_dim,
            nhead=n_head,
            num_encoder_layers=n_encoder,
            num_decoder_layers=n_decoder,
            dim_feedforward=3 * hidden_dim,
            batch_first=True,
            dropout=dropout,
        )

        # AVCF - Cross-temporal relation decoder
        self.decoder = Transformer(
            d_model=hidden_dim,
            nhead=n_head,
            num_encoder_layers=1,
            num_decoder_layers=2,
            dim_feedforward=3 * hidden_dim,
            batch_first=True,
            dropout=dropout,
        ).decoder
        self.use_pe = config.use_pe
        self.n_text1 = config.n_text_1
        self.n_text2 = config.n_text_2
        self.n_text3 = config.n_text_3
        self.n_query = config.n_query
        # Dual-branch Prompt-guided Grading (DPG) - Regressors
        self.regressor = nn.Linear(hidden_dim, self.n_query * 2)
        self.regressor2 = nn.Linear(hidden_dim, self.n_query)
        self.pos_encoder = PositionalEncoding(hidden_dim)
        self.w1 = nn.Parameter((torch.ones(1) * 0.5).cuda().requires_grad_())
        self.weight = torch.linspace(0, 1, self.n_query * 2, requires_grad=False).cuda()
        self.weight2 = torch.linspace(0, 1, self.n_query, requires_grad=False).cuda()
        self.CLIP = returnCLIP(config, class_names=class_names, )
        # H-MAG² - Hierarchical Action Graph Guidance for visual and audio
        self.hmag2_visual = HierarchicalActionGraphGuidance(hidden_dim, hidden_dim // 2, dropout)
        self.hmag2_audio = HierarchicalActionGraphGuidance(hidden_dim, hidden_dim // 2, dropout)
        self.k_num = config.k_num

    def get_logits(self, inp, text):
        inp = inp / inp.norm(dim=-1, keepdim=True)
        text = text / text.norm(dim=-1, keepdim=True)
        logits = inp @ text.t()
        return logits

    def graph_learning(self, fea_v, fea_a, text_v, text_a, gcn1, gcn2):
        """H-MAG²: Hierarchical Multidimensional Action Graph Guidance"""
        edges = []
        num_nodes = fea_v.shape[1]
        num_nodes2 = text_v.shape[1]
        k = self.k_num
        # Construct hierarchical action knowledge graph edges (three levels)
        for group in [0, k, 2 * k]:
            for i in range(group, group + k):
                for j in range(group, group + k):
                    if i != j:
                        edges.append([i, j])
        # Cross-level edges from coarse to fine
        for i in range(k):
            for j in range(k, 2 * k):
                edges.append([i, j])
        for i in range(k, 2 * k):
            for j in range(2 * k, 3 * k):
                edges.append([i, j])
        # Visual/Audio temporal graph edges
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    edges.append([num_nodes2 + i, num_nodes2 + j])
        # Cross-graph edges from action knowledge to visual/audio features
        for i in range(num_nodes2):
            for j in range(num_nodes):
                edges.append([i, num_nodes2+j])
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous().cuda()

        # Visual branch guidance
        fusion = torch.cat([text_v, fea_v], 1)
        mixed = []
        for batch_idx in range(fusion.shape[0]):
            graph_x = fusion[batch_idx]
            mixed.append(gcn1(graph_x, edge_index))
        mixed = torch.stack(mixed)
        _, new_v = mixed[:, :num_nodes2], mixed[:, num_nodes2:]

        # Audio branch guidance
        fusion = torch.cat([text_a, fea_a], 1)
        mixed = []
        for batch_idx in range(fusion.shape[0]):
            graph_x = fusion[batch_idx]
            mixed.append(gcn2(graph_x, edge_index))
        mixed = torch.stack(mixed)
        _, new_a = mixed[:, :num_nodes2], mixed[:, num_nodes2:]
        return new_v, new_a

    def select_topk_features(self, A, B, k=30):
        """
        Select top-k features for action knowledge graph construction
        A: shape (bs, t1, c) - action text features
        B: shape (bs, t2, c) - visual/audio features
        Returns: shape (bs, k, c)
        """
        sim_matrix = torch.cosine_similarity(A.unsqueeze(2), B.unsqueeze(1), dim=-1)

        avg_sim = sim_matrix.mean(dim=-1)

        topk_indices = torch.topk(avg_sim, k=k, dim=-1).indices

        selected_features = A.gather(1, topk_indices.unsqueeze(-1).expand(-1, -1, A.size(-1)))

        return selected_features

    def forward(self, x, y):
        # x (b, t, c) - visual features
        # y (b, t, c) - audio features
        b, t, c = x.shape
        
        # S²CE: Shared-Specific Context Encoder
        x = self.in_proj(x.transpose(1, 2)).transpose(1, 2)
        y = self.in_proj_audio(y.transpose(1, 2)).transpose(1, 2)

        encode_x = self.transformer.encoder(x)
        encode_y = self.transformer.encoder(y)
        encode_x = encode_x + x
        encode_y = encode_y + y

        # Load hierarchical action text features (428-prompt bank for strict zero-shot, 468-prompt bank otherwise)
        # text_feature = self.CLIP(None)
        text_path = 'Text_Fea_Dance_ZS.npy' if self.n_text2 == 40 else 'Text_Fea_Dance.npy'
        text_feature = torch.load(text_path, map_location=x.device)
        text_feature = text_feature.unsqueeze(0)
        text_feature = self.in_proj_text(text_feature.transpose(1, 2)).transpose(1, 2)
        text_feature = text_feature.repeat(b, 1, 1)
        
        # Extract hierarchical action knowledge: M1 (coarse), M2 (fine), M3 (basic)
        text_fea1 = text_feature[:, :self.n_text1, :]  # M1 visual - general sports
        text_fea2 = text_feature[:, self.n_text1:2 * self.n_text1, :]  # M1 audio
        text_fea3 = text_feature[:, 2 * self.n_text1:2 * self.n_text1 + self.n_text2, :]  # M2 visual - events
        text_fea4 = text_feature[:, 2 * self.n_text1 + self.n_text2:2 * (self.n_text1 + self.n_text2), :]  # M2 audio
        text_fea5 = text_feature[:, -3 * self.n_query - 2 * self.n_text3:-3 * self.n_query - self.n_text3, :]  # M3 visual - basic
        text_fea6 = text_feature[:, -3 * self.n_query - self.n_text3:-3 * self.n_query, :]  # M3 audio
        text_fea7 = text_feature[:, -3 * self.n_query:-self.n_query, :]  # DPG audio-visual prompts (2N)
        text_fea8 = text_feature[:, -self.n_query:, :]  # DPG visual prompts (N)

        # Select top-k features for each level to construct hierarchical action graph
        sim_text_fea1 = self.select_topk_features(text_fea1, encode_x, self.k_num)
        sim_text_fea2 = self.select_topk_features(text_fea2, encode_y, self.k_num)

        sim_text_fea3 = self.select_topk_features(text_fea3, encode_x, self.k_num)
        sim_text_fea4 = self.select_topk_features(text_fea4, encode_y, self.k_num)

        sim_text_fea5 = self.select_topk_features(text_fea5, encode_x, self.k_num)
        sim_text_fea6 = self.select_topk_features(text_fea6, encode_y, self.k_num)

        # Concatenate hierarchical levels for visual and audio
        sim_text_visual = torch.cat([sim_text_fea1, sim_text_fea3, sim_text_fea5], 1)
        sim_text_audio = torch.cat([sim_text_fea2, sim_text_fea4, sim_text_fea6], 1)

        # H-MAG²: Apply hierarchical action graph guidance
        q1, q2 = self.graph_learning(encode_x, encode_y, sim_text_visual, sim_text_audio, 
                                     self.hmag2_visual, self.hmag2_audio)
        
        # AVCF: Audio-Visual Cross-modal Fusion - Global level
        fusion1, att_weights = self.decoder(q1, q2)

        # AVCF: Clip-wise level fusion
        fusion = torch.cat([q1, q2], -1)
        fusion = self.fusion_proj(fusion.transpose(1, 2)).transpose(1, 2)
        fusion = fusion + fusion1

        # DPG: Dual-branch Prompt-guided Grading
        if self.use_pe:
            prototype1 = self.pos_encoder(text_fea7)  # Audio-visual grade prompts (2N)
            prototype2 = self.pos_encoder(text_fea8)  # Visual grade prompts (N)
        else:
            prototype1 = text_fea7
            prototype2 = text_fea8
        
        # Performance Grading Transformer (PGT)
        fea, att_weights = self.transformer.decoder(prototype1, fusion)  # Audio-visual branch
        fea2, att_weights = self.transformer.decoder(prototype2, q1)  # Visual branch

        logits1 = self.get_logits(fea, text_fea7[0])
        logits2 = self.get_logits(fea2, text_fea8[0])

        # Score prediction - audio-visual branch (2N prompts)
        s = self.regressor(fea)  # (b, n, n)
        s = torch.diagonal(s, dim1=-2, dim2=-1)  # (b, n)
        norm_s = torch.sigmoid(s)
        norm_s = norm_s / torch.sum(norm_s, dim=1, keepdim=True)
        out = torch.sum(self.weight.unsqueeze(0).repeat(b, 1) * norm_s, dim=1)

        # Score prediction - visual branch (N prompts)
        s2 = self.regressor2(fea2)  # (b, n, n)
        s2 = torch.diagonal(s2, dim=-2, dim2=-1)  # (b, n)
        norm_s2 = torch.sigmoid(s2)
        norm_s2 = norm_s2 / torch.sum(norm_s2, dim=1, keepdim=True)
        out2 = torch.sum(self.weight2.unsqueeze(0).repeat(b, 1) * norm_s2, dim=1)
        
        # Weighted fusion of dual branches: w1 weights the AV branch (1 - alpha) and (1 - w1) weights the visual branch (alpha)
        out = (self.w1 * out) + ((1. - self.w1) * out2)
        
        text_fea_v = torch.cat([text_fea1, text_fea3, text_fea5], 1)
        text_fea_a = torch.cat([text_fea2, text_fea4, text_fea6], 1)
        return {'output': out, 'embed': fea, 'embed2': fea2, 'embed3': text_fea_v[0:1], 'embed4': text_fea_a[0:1],
                'embed5': text_fea7[0:1], 'embed6': text_fea8[0:1], 'logits1': logits1, 'logits2': logits2}
