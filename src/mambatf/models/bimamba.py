import torch
import numpy as np
from typing import Any, Callable, Dict, Optional, Text, Union, Iterable, List
# from torch_attention import MultiheadAttention
from einops.layers.torch import Rearrange
from torch import einsum
from einops import rearrange
from .mamba_module.modeling_caduceus import create_block

torch.manual_seed(0)


def window_partition_1d(x, window_size):
    """
    将一维序列分割为局部窗口
    参数:
        x: 输入张量，形状为 (B, C, L)  # [批次, 通道数, 序列长度]
        window_size: 每个窗口的长度
    返回:
        局部窗口特征，形状为 (num_windows*B, window_size, C)
    """
    B, C, L = x.shape
    
    # 转换为 (B, L, C) 以便处理
    x = x.permute(0, 2, 1)  # (B, L, C)
    
    # 如果序列长度不是window_size的整数倍，进行填充
    pad_size = (window_size - L % window_size) % window_size
    if pad_size > 0:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad_size))  # 在序列维度填充
        L = L + pad_size
    
    num_windows = L // window_size
    # 重塑为 [B, num_windows, window_size, C]
    windows = x.view(B, num_windows, window_size, C)
    # 合并批次和窗口维度 [B*num_windows, window_size, C]
    windows = windows.reshape(-1, window_size, C)
    
    return windows


def window_reverse_1d(windows, window_size, original_length):
    """
    将局部窗口恢复为原始一维序列
    参数:
        windows: 窗口特征，形状为 (num_windows*B, window_size, C)
        window_size: 每个窗口的长度
        original_length: 原始序列长度（填充前）
    返回:
        恢复后的序列，形状为 (B, C, original_length)
    """
    num_windows = windows.shape[0]
    B = num_windows // ((original_length + window_size - 1) // window_size)  # 更安全的除法
    
    # 计算填充后的长度（需与window_partition_1d中的填充逻辑一致）
    pad_size = (window_size - original_length % window_size) % window_size
    padded_length = original_length + pad_size
    
    # 重塑为 [B, num_windows_per_sample, window_size, C]
    x = windows.reshape(B, -1, window_size, windows.shape[-1])
    
    # 合并窗口维度 [B, padded_length, C]
    x = x.reshape(B, padded_length, -1)
    
    # 去除填充部分（恢复到原始长度）
    x = x[:, :original_length, :]
    
    # 转换回 (B, C, L) 格式
    x = x.permute(0, 2, 1)  # (B, C, original_length)
    
    return x


def relative_shift(x):
    """Shift the relative logits like in TransformerXL."""
    # We prepend zeros on the final timescale dimension.
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat([to_pad, x], -1)
    _, num_heads, t1, t2 = x.shape
    x = torch.reshape(x, shape=[-1, num_heads, t2, t1])

    x = x[:, :, 1:, :]
    x = torch.reshape(x, shape=[-1, num_heads, t1, t2 - 1])
    x = x[..., :((t2 + 1) // 2)]
    return x


def _prepend_dims(x, num_dims):
    return torch.reshape(x, shape=[1] * num_dims + list(x.shape))


def positional_features_exponential(positions: torch.Tensor,
                                    feature_size: int,
                                    seq_length: Optional[int] = None,
                                    bin_size: Optional[int] = None,
                                    min_half_life: Optional[float] = 3.0):
    """Create exponentially decaying positional weights.

    Args:
        positions: Position tensor (arbitrary shape).
        feature_size: Number of basis functions to use.
        seq_length: Sequence length.
        bin_size: (unused). See `positional_features_all`.
        min_half_life: Smallest exponential half life in the grid of half lives.

    Returns:
        A Tensor with shape [2 * seq_length - 1, feature_size].
    """
    del bin_size  # Unused.
    if seq_length is None:
        seq_length = torch.max(torch.abs(positions)) + 1

    # distributed on the log scale.
    seq_length = torch.tensor(seq_length).to(torch.float32)

    #
    max_range = torch.log2(seq_length)
    half_life = torch.pow(2.0, torch.linspace(min_half_life, max_range, feature_size))
    half_life = _prepend_dims(half_life, len(positions.shape)).to(torch.float32)

    positions = torch.abs(positions)

    outputs = torch.exp(-torch.log(torch.tensor(2.0)) / half_life * positions.unsqueeze(-1))

    return outputs


def positional_features_central_mask(positions: torch.Tensor,
                                    feature_size: int,
                                    seq_length: Optional[int] = None,
                                    bin_size: Optional[int] = None):
    """Positional features using a central mask (allow only central features)."""
    del seq_length  # Unused.
    del bin_size  # Unused.

    center_widths = torch.pow(2.0, torch.arange(1, feature_size + 1).to(torch.float32))
    center_widths = center_widths - 1
    center_widths = _prepend_dims(center_widths, len(positions.shape)).to(torch.float32)

    outputs = (center_widths > torch.abs(positions).unsqueeze(-1)).to(torch.float32)

    return outputs


def gamma_pdf(x, concentration, rate):
    """Gamma probability distribution function: p(x|concentration, rate)."""
    log_unnormalized_prob = torch.xlogy(concentration - 1., x) - rate * x

    log_normalization = (torch.lgamma(concentration) -concentration * torch.log(rate))
    
    return torch.exp(log_unnormalized_prob - log_normalization)


def positional_features_gamma(positions: torch.Tensor,
                              feature_size: int,
                              seq_length: Optional[int] = None,
                              bin_size: Optional[int] = None,
                              stddev=None,
                              start_mean=None):
    del bin_size  # Unused.
    if seq_length is None:
        seq_length = torch.max(torch.abs(positions)) + 1
    if stddev is None:
        stddev = seq_length / (2 * feature_size)
    if start_mean is None:
        start_mean = seq_length / feature_size

    mean = torch.linspace(start_mean, seq_length, feature_size)
    mean = _prepend_dims(mean, len(positions.shape)).to(torch.float32)
    concentration = (mean / stddev)**2
    rate = mean / stddev**2
    probabilities = gamma_pdf(
        torch.abs(positions.to(torch.float32)).unsqueeze(-1),
                concentration,
                rate)

    outputs = probabilities / torch.max(probabilities)

    return outputs

# Available feature functions:
def get_positional_feature_function(name):
    """Returns positional feature functions."""
    available = {
        'positional_features_exponential': positional_features_exponential,
        'positional_features_central_mask': positional_features_central_mask,
        'positional_features_gamma': positional_features_gamma,
    }
    if name not in available:
        raise ValueError(f'Function {name} not available in {available.keys()}')
    return available[name]


def positional_features_all(positions: torch.Tensor,
                            feature_size: int,
                            seq_length: Optional[int] = None,
                            bin_size: Optional[int] = None,
                            feature_functions: Optional[List[str]] = None,
                            symmetric=False):
    """Compute relative positional encodings/features.

    Each positional feature function will compute/provide the same fraction of
    features, making up the total of feature_size.

    Args:
        positions: Tensor of relative positions of arbitrary shape.
        feature_size: Total number of basis functions.
        seq_length: Sequence length denoting the characteristic length that
        the individual positional features can use. This is required since the
        parametrization of the input features should be independent of `positions`
        while it could still require to use the total number of features.
        bin_size: Bin sized used to partition the sequence. This can be used to
        compute features on the absolute scale relative to the genome.
        feature_functions: List of different feature functions to use. Each function
        will take as argument: positions, sequence length and number of features
        to compute.
        symmetric: If True, the resulting features will be symmetric across the
        relative position of 0 (i.e. only absolute value of positions will
        matter). If false, then both the symmetric and asymmetric version
        (symmetric multiplied by sign(positions)) of the features will be used.

    Returns:
        Tensor of shape: `positions.shape + (feature_size,)`.
    """
    if feature_functions is None:
        feature_functions = [
                            'positional_features_exponential',
                            'positional_features_central_mask',
                            'positional_features_gamma'
                        ]
    num_components = len(feature_functions)  # 1 per each basis function
    if not symmetric:
        num_components = 2 * num_components

    # For now, we do not allow odd sized embeddings.
    if feature_size % num_components != 0:
        raise ValueError(f'feature_size has to be divisible by {num_components}')
    
    feature_functions = [get_positional_feature_function(f)
                       for f in feature_functions]
    
    num_basis_per_class = feature_size // num_components
    embeddings = torch.cat([func(torch.abs(positions),
                                 num_basis_per_class,
                                 seq_length,
                                 bin_size)
                            for func in feature_functions],
                            dim=-1)

    if not symmetric:
        embeddings = torch.cat([embeddings,
                            torch.sign(positions).unsqueeze(-1) * embeddings],
                           dim=-1)

    return embeddings


class MultiheadAttention(torch.nn.Module):
    """Multi-head attention."""
    def __init__(self,
                channels: int,
                value_size: int,
                key_size: int,
                num_heads: int,
                scaling: bool = True,
                attention_dropout_rate: float = 0.1,
                relative_positions: bool = False,
                relative_position_symmetric: bool = False,
                relative_position_functions: Optional[List[str]] = None,
                num_relative_position_features: Optional[int] = None,
                positional_dropout_rate: float = 0.1,
                zero_initialize: bool = True,
                initializer = None,
                device = torch.device("cuda:0"),
                ):
    
        super().__init__()
        self.device = device
        self._value_size = value_size
        self._key_size = key_size
        self._num_heads = num_heads
        self._attention_dropout_rate = attention_dropout_rate
        self._scaling = scaling
        self._relative_positions = relative_positions
        self._relative_position_symmetric = relative_position_symmetric
        self._relative_position_functions = relative_position_functions
        
        if num_relative_position_features is None:
            divisible_by = 2 * len(self._relative_position_functions)
            self._num_relative_position_features = ((self._value_size // divisible_by) * divisible_by)
        else:
            self._num_relative_position_features = num_relative_position_features
        
        self._positional_dropout_rate = positional_dropout_rate

        self._initializer = initializer
        if self._initializer is None:
            self._initializer = torch.nn.init.kaiming_uniform_

        key_proj_size = self._key_size * self._num_heads
        embedding_size = self._value_size * self._num_heads
        
        # q, k, v
        self._q_layer = torch.nn.Linear(channels, key_proj_size, bias=False)
        self._k_layer = torch.nn.Linear(channels, key_proj_size, bias=False)
        self._v_layer = torch.nn.Linear(channels, key_proj_size, bias=False)

        # 这里可以改下mode参数fan_out和fan_in看看差距
        # weight initialize
        self._initializer(self._q_layer.weight)
        self._initializer(self._q_layer.weight)
        self._initializer(self._q_layer.weight)


        # the last liner
        w_init = torch.nn.init.zeros_ if zero_initialize else self._initializer
        self._embedding_layer = torch.nn.Linear(key_proj_size, embedding_size)
        w_init(self._embedding_layer.weight)

        self.position_encoding_drop = torch.nn.Dropout(p=self._positional_dropout_rate)
        self.weight_drop = torch.nn.Dropout(p=self._attention_dropout_rate)

        # Create additional layers if using relative positions.
        if self._relative_positions:
            cr = channels // self._num_heads
            self._r_k_layer = torch.nn.Linear(cr, key_proj_size, bias=False)
            self._initializer(self._r_k_layer.weight)

            self._r_w_bias = torch.nn.Parameter(self._initializer(torch.zeros([1, self._num_heads, 1, self._key_size]).to(torch.float32)))
            self._r_r_bias = torch.nn.Parameter(self._initializer(torch.zeros([1, self._num_heads, 1, self._key_size]).to(torch.float32)))

            self._initializer(self._r_w_bias)
            self._initializer(self._r_r_bias)


    def forward(self, inputs):
        # Initialise the projection layers.
        seq_len = inputs.shape[1]

        # Compute q, k and v as multi-headed projections of the inputs.
        # T: channel
        # N: seq length
        q = self._q_layer(inputs)  # [B, N, H * K]
        k = self._k_layer(inputs)  # [B, H, T, K]
        v = self._v_layer(inputs)  # [B, H, T, V]

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self._num_heads), (q, k, v))

        # Scale the query by the square-root of key size.
        if self._scaling:
            q *= self._key_size**-0.5

        if self._relative_positions:
            # For relative positions, we project positions to form relative keys.
            distances = torch.arange(-seq_len + 1, seq_len).unsqueeze(0).to(torch.float32)

            # [1, 2L-1, Cr]
            positional_encodings = positional_features_all(
                        positions=distances,
                        feature_size=self._num_relative_position_features,
                        seq_length=seq_len,
                        feature_functions=self._relative_position_functions,
                        symmetric=self._relative_position_symmetric).to(self.device)

            if self.training:
                positional_encodings = self.position_encoding_drop(positional_encodings)

            # [1, H, 2L-1, K]
            r_k = self._r_k_layer(positional_encodings)
            r_k = rearrange(r_k, 'b n (h d) -> b h n d', h = self._num_heads)

            # [B, H, T', T]
            content_logits = einsum('b h i d, b h j d -> b h i j', q + self._r_w_bias, k)
            # [B, H, T', 2T-1]
            relative_logits = einsum('b h i d, b h j d -> b h i j', q + self._r_r_bias, r_k)
            #  [B, H, T', T]
            relative_logits = relative_shift(relative_logits)
            logits = content_logits + relative_logits
        else:
            # [B, H, T', T]
            logits = einsum('b h i d, b h j d -> b h i j', q, k)

        weights = logits.softmax(dim=-1)
        # Dropout on the attention weights.
        if self.training:
            weights = self.weight_drop(weights)

        # Transpose and reshape the output
        # [B, H, T', V]
        output = einsum('b h i j, b h j d -> b h i d', weights, v)
        output = rearrange(output, 'b h n d -> b n (h d)')
        
        # print(output.shape)
        # embedding layer
        output = self._embedding_layer(output)
        
        return output


class Residual(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self._module = module

    def forward(self, inputs):
        return inputs + self._module(inputs)
    

# 后边把这个模块去掉
def pooling_module(kind, pool_size):
    """Pooling module wrapper."""
    if kind == "max":
        return torch.nn.MaxPool1d(kernel_size=pool_size)
    else:
        raise ValueError(f"Invalid pooling kind: {kind}.")
    

def exponential_linspace_int(start, end, num, divisible_by=1):
    """Exponentially increasing values of integers."""
    def _round(x):
        return int(np.round(x / divisible_by) * divisible_by)

    base = np.exp(np.log(end / start) / (num - 1))
    return [_round(start * base**i) for i in range(num)]


class TargetLengthCrop1D(torch.nn.Module):
    def __init__(self, target_length: int, name="target_length_crop", **kwargs):
        super().__init__()
        self._target_length = target_length

    def forward(self, inputs):
        trim = (inputs.shape[-2] - self._target_length) // 2
        if trim < 0:
            raise ValueError("inputs longer than target length")

        return inputs[..., trim:-trim, :]


def gelu(x: torch.Tensor, approximate: bool = True) -> torch.Tensor:
    return torch.sigmoid(1.702 * x) * x


class GELU(torch.nn.Module):
    def __init__(self, approximate: bool = True):
        super().__init__()
        self.approximate = approximate
        self.supports_masking = True
    
    def forward(self, input:torch.Tensor) -> torch.Tensor:
        return gelu(input, approximate=self.approximate)


class Residual(torch.nn.Module):
    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self._module = module

    def forward(self, inputs: torch.Tensor):
        return inputs + self._module(inputs)


def conv_block(dim_in, dim_out, width=1, w_init=None):
    bn = torch.nn.BatchNorm1d(dim_in, eps=1e-3, momentum=0.9)
    gl = GELU()
    conv = torch.nn.Conv1d(dim_in, dim_out, kernel_size=width, padding='same')

    if w_init is not None:
        w_init(conv.weight)
 
    conv_block_module = torch.nn.Sequential(bn, gl, conv)
    # conv_block_module = torch.nn.Sequential(gl, conv)
    return conv_block_module


class ConvPoolStem1D(torch.nn.Module):
    def __init__(self, in_channels: int, channels: int, pooling_type: str = "max"):
        super().__init__()
        widths = [15, 7, 5, 5]
        hidden_dims = [
            max(32, channels // 4),
            max(64, channels // 2),
            channels,
            channels,
        ]

        layers = []
        prev_channels = in_channels
        for width, out_channels in zip(widths, hidden_dims):
            layers.extend([
                torch.nn.Conv1d(prev_channels, out_channels, kernel_size=width, padding="same"),
                torch.nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.9),
                GELU(),
                pooling_module(pooling_type, pool_size=2),
            ])
            prev_channels = out_channels
        self.stem = torch.nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor):
        return self.stem(inputs)


class Dhit2(torch.nn.Module):
    """Main model."""
    def __init__(self,
               channels: int = 768,
               num_transformer_layers: int = 11,
               num_heads: int = 8,
               output_channels = 1,
               target_length=896,
               pooling_type: str = 'max',
               device = torch.device("cuda:0"),
               tf_embedding_dim: Optional[int] = None,
               ):
        super().__init__()
        self.window_size = 128
        self.device = device
        dropout_rate = 0.4
        self.output_channels = output_channels
        # 和attention相关, 里边有想关除法计算
        assert channels % num_heads == 0, ('channels needs to be divisible '
                                       f'by {num_heads}')
        
        whole_attention_kwargs = {
                'channels': channels,
                'attention_dropout_rate': 0.05,
                'initializer': None,
                'key_size': 64,
                'num_heads': num_heads,
                'num_relative_position_features': channels // num_heads,
                'positional_dropout_rate': 0.01,
                'relative_position_functions': [
                    'positional_features_exponential',
                    'positional_features_central_mask',
                    'positional_features_gamma'
                ],
                'relative_positions': True,
                'scaling': True,
                'value_size': channels // num_heads,
                'zero_initialize': True,
                'device': self.device,
            }
        
        stem = ConvPoolStem1D(in_channels=4, channels=channels, pooling_type=pooling_type)
        stem_seq = ConvPoolStem1D(in_channels=1, channels=channels, pooling_type=pooling_type)
        
    
        self.concat_x_proseq = torch.nn.Linear(channels * 2, channels * 2)

        factory_kwargs = {"device": device, "dtype": None}

        self.mamba = torch.nn.ModuleList(
            [
                create_block(
                    channels,
                    ssm_cfg={'d_state': 16, 'd_conv': 4, 'expand': 2, 'dt_rank': 'auto', 'dt_min': 0.001, 'dt_max': 0.1, 'dt_init': 'random', 'dt_scale': 1.0, 'dt_init_floor': 0.0001, 'conv_bias': True, 'bias': False, 'use_fast_path': True},
                    norm_epsilon=1e-05,
                    rms_norm=True,
                    residual_in_fp32=False,
                    fused_add_norm=True,
                    layer_idx=i,
                    bidirectional=True,
                    bidirectional_strategy='add',
                    bidirectional_weight_tie=True,
                    rcps=True,
                    **factory_kwargs,
                )
                for i in range(2)
            ]
        )

        crop_final = TargetLengthCrop1D(target_length, name='target_input')
        head_hidden_dim = 2 * channels
        if tf_embedding_dim is None:
            tf_embedding_dim = min(256, max(32, channels // 2))

        final_pointwise = torch.nn.Sequential(
            conv_block(dim_in=head_hidden_dim, dim_out=head_hidden_dim, width=1),
            torch.nn.Dropout(p=dropout_rate / 8),
            GELU()
        )

        self.conv = torch.nn.Sequential(
                            Rearrange('b n d -> b d n'),
                            stem,
                            # conv_tower,
                            Rearrange('b d n -> b n d'),
                            )
        
        self.conv_seq = torch.nn.Sequential(
                            Rearrange('b n d -> b d n'),
                            stem_seq,
                            # conv_tower_seq,
                            Rearrange('b d n -> b n d'),
                            )

        
        self.crop_final = crop_final
        self.final_pointwise = final_pointwise
        self.tf_embeddings = torch.nn.Embedding(output_channels, tf_embedding_dim)
        self.tf_head_generator = torch.nn.Sequential(
            torch.nn.Linear(tf_embedding_dim, head_hidden_dim),
            GELU(),
            torch.nn.Linear(head_hidden_dim, head_hidden_dim + 1)
        )
        self.output_activation = torch.nn.Softplus()
        
    def forward(self, dna, seq):
        input_dna_encoding = dna
        input_seq_feature = seq

        out_dna = self.conv(input_dna_encoding)
        out_seq = self.conv_seq(input_seq_feature)

        outputs = torch.cat([out_dna, out_seq], dim=-1)

        outputs = self.concat_x_proseq(outputs)

        residual = None
        for layer in self.mamba:
            # TODO: Add support for gradient checkpointing
            outputs, residual = layer(
                outputs, residual, inference_params=None
            )

        outputs = self.crop_final(outputs)
        outputs = rearrange(outputs, 'b n d -> b d n')
        outputs = self.final_pointwise(outputs)
        outputs = rearrange(outputs, 'b d n -> b n d')

        tf_index = torch.arange(self.output_channels, device=outputs.device)
        tf_head_params = self.tf_head_generator(self.tf_embeddings(tf_index))
        tf_weights = tf_head_params[:, :-1]
        tf_bias = tf_head_params[:, -1]
        logits = torch.einsum('bnd,td->bnt', outputs, tf_weights) + tf_bias.view(1, 1, -1)
        outputs = self.output_activation(logits)

        return outputs
    
