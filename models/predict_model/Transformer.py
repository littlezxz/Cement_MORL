import torch
import torch.nn as nn
import torch.nn.functional as F
from algorithm_library.utils.masking import TriangularCausalMask, ProbMask
from algorithm_library.utils.layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from algorithm_library.utils.layers.SelfAttention_Family import FullAttention, ProbAttention, AttentionLayer
from algorithm_library.utils.layers.Embed import DataEmbedding, DataEmbeddingWithoutTime
import numpy as np


class transformer1(nn.Module):
    """
    Vanilla Transformer with O(L^2) complexity
    """
    def __init__(self, configs):
        super(transformer1, self).__init__()
        # 添加一些不在前台配置的参数
        configs.factor = 1
        configs.activation = "gelu"

        self.pred_len = configs.pred_len
        self.output_attention = bool(configs.output_attention)

        # Embedding
        self.enc_embedding = DataEmbeddingWithoutTime(configs.enc_in, configs.d_model, configs.dropout)
        self.dec_embedding = DataEmbeddingWithoutTime(configs.dec_in, configs.d_model, configs.dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        FullAttention(True, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
        )

    def forward(self, x_enc, x_dec, enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model // 2).float() * (-np.log(10000.0) / (d_model // 2)))
        # div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x


class Transformer(nn.Module):
    def __init__(self, model_parameter, num_heads=8, num_layers=6, hidden_dim=512, dropout=0.5):
        super(Transformer, self).__init__()
        self.model_parameter = model_parameter
        self.model_type = 'Transformer'
        self.pos_encoder = DataEmbeddingWithoutTime(model_parameter["input_dim"], hidden_dim, dropout)
        # self.pos_encoder = PositionalEncoding(model_parameter["input_dim"])
        encoder_layers = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                                    dim_feedforward=hidden_dim, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.encoder = nn.Linear(model_parameter["input_dim"], model_parameter["input_dim"])
        self.decoder = nn.Linear(hidden_dim, 1)
        self.fc = nn.Linear(60, 1)

    def forward(self, src):
        src = self.encoder(src) * np.sqrt(self.model_parameter["input_dim"])
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = self.decoder(output)
        output = output.view(output.size(0), -1)
        output = self.fc(output)

        return output

