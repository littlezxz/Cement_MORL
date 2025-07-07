import torch
import torch.nn as nn
import torch.fft
from env.CementKilnEnv.fftKAN import *
from env.CementKilnEnv.effKAN import *


class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, device):
        super(LSTM, self).__init__()
        self.hidden_dim = hidden_dim  # 隐藏层维度
        self.num_layers = num_layers  # LSTM层的数量
        self.device = device

        # LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True).double()
        # 全连接层，用于将LSTM的输出转换为最终的输出维度
        self.fc = nn.Linear(hidden_dim, output_dim).double()
        
    def forward(self, x):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()
        # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 将LSTM的最后一个时间步的输出通过全连接层
        out = self.fc(out[:, -1, :])
        return out


class LSTM_ekan(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, device):
        super(LSTM_ekan, self).__init__()
        self.hidden_dim = hidden_dim  # 隐藏层维度
        self.num_layers = num_layers  # LSTM层的数量
        self.device = device

        # LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True).double()
        # 全连接层，用于将LSTM的输出转换为最终的输出维度
        self.e_kan = KAN([hidden_dim, output_dim],device=self.device).double()

    def forward(self, x):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()
        # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 将LSTM的最后一个时间步的输出通过全连接层
        out = self.e_kan(out[:, -1, :])
        return out



class BiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(BiLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 双向LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        # 注意：因为是双向，所以全连接层的输入是 hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).requires_grad_().to(self.device).requires_grad_()
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).requires_grad_().to(self.device).requires_grad_()
        # 前向传播双向LSTM
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 取双向的最后一个时间步的输出
        out = self.fc(out[:, -1, :])
        return out

class BiLSTM_ekan(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(BiLSTM_ekan, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 双向LSTM网络层
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        # 注意：因为是双向，所以全连接层的输入是 hidden_dim * 2
        self.e_kan = KAN([hidden_dim* 2, 10, output_dim])

    def forward(self, x):
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(self.device).requires_grad_()
        c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_dim).to(self.device).requires_grad_()
        # 前向传播双向LSTM
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # 取双向的最后一个时间步的输出
        out = self.e_kan(out[:, -1, :])
        return out


class CNN(nn.Module):
    # def __init__(self, model_parameter):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, device):
        """
        基础CNN类，各参数含义如下：
        :param model_parameter: 模型参数，字典类型
        - in_channels: 输入通道数,即输入维度，有几个输入变量即为几
        - out_channels: 输出通道数，即输出维度，一般为1
        - hidden_size: 隐藏层神经元个数
        - num_layers: 隐藏层层数
        - output_size: 输出层神经元个数
        - batch_size: 批次大小
        - seq_length: 序列长度
        - num_directions: LSTM方向数，单向为1，双向为2
        """
        super(CNN, self).__init__()
        self.in_channels = input_dim
        self.out_channels = 5
        self.hidden_size = hidden_dim
        self.num_layers = num_layers
        self.output_size = output_dim
        self.batch_size = 64
        self.num_directions = 1  # 单向LSTM
        self.relu = nn.ReLU(inplace=True)
        self.device = device

        # (batch_size=64, seq_len=3, input_size=3) ---> permute(0, 2, 1)
        # (64, 3, 3)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=self.in_channels, out_channels=self.out_channels, kernel_size=3),
            # shape(7,--)  ->(64,3,2)
            nn.ReLU()).double()
        self.lstm = nn.LSTM(input_size=self.out_channels, hidden_size=self.hidden_size, num_layers=self.num_layers,
                            batch_first=True).double()
        self.fc = nn.Linear(self.hidden_size, self.output_size).double()

    def forward(self, x):
        x = x.to(self.device)
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        batch_size, seq_len = x.size()[0], x.size()[1]
        h_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size, device=self.device).double()
        c_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size, device=self.device).double()
        # output(batch_size, seq_len, num_directions * hidden_size)
        output, _ = self.lstm(x, (h_0, c_0))
        pred = self.fc(output)
        pred = pred[:, -1, :]
        return pred


class CNN_LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, device):
        super(CNN_LSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.device = device

        # 添加更多卷积层，并增加输出通道数
        self.conv1 = nn.Conv1d(input_dim, 256, kernel_size=5, padding=2).double()
        self.bn1 = nn.BatchNorm1d(256).double()
        self.conv2 = nn.Conv1d(256, 128, kernel_size=5, padding=2).double()
        self.bn2 = nn.BatchNorm1d(128).double()
        self.conv3 = nn.Conv1d(128, 64, kernel_size=3, padding=1).double()
        self.bn3 = nn.BatchNorm1d(64).double()

        # 使用LSTM层
        self.lstm = nn.LSTM(64, hidden_dim, num_layers, batch_first=True).double()

        # 全连接层
        self.fc = nn.Linear(hidden_dim, output_dim).double()
        # kan层
        self.e_kan = KAN([hidden_dim, output_dim],device=self.device).double()

        # Dropout正则化
        self.dropout = nn.Dropout(p=0.5).double()

    def forward(self, x):
        # 将输入数据移到指定设备
        x = x.to(self.device)

        # 将输入从 (batch_size, seq_length, input_dim) 转换为 (batch_size, input_dim, seq_length)
        x = x.transpose(1, 2)

        # 卷积层 + BatchNorm + 激活函数
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # 转换为 LSTM 需要的 (batch_size, seq_length, feature_dim)
        x = x.transpose(1, 2)

        # 初始化隐藏状态和细胞状态，并将它们放置到对应设备
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()

        # 前向传播LSTM
        out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))

        # Dropout
        out = self.dropout(out)

        # # 通过全连接层
        out = self.fc(out[:, -1, :])
        # 通过kan层
        # out = self.e_kan(out[:, -1, :])

        return out


class GRU(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, device):
        super(GRU, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.device = device

        # GRU网络层
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True).double()
        # 全连接层，与LSTM相同
        self.fc = nn.Linear(hidden_dim, output_dim).double()

    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(self.device).requires_grad_().double()
        # 前向传播GRU
        out, hn = self.gru(x, h0.detach())
        # 将GRU的最后一个时间步的输出通过全连接层
        out = self.fc(out[:, -1, :])
        return out

class GRU_ekan(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, device):
        super(GRU_ekan, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.device = device

        # GRU网络层
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True).double()
        # 全连接层，与LSTM相同
        self.e_kan = KAN([hidden_dim,10, output_dim])
    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).requires_grad_().double()
        # 前向传播GRU
        out, hn = self.gru(x, h0.detach())
        # 将GRU的最后一个时间步的输出通过全连接层
        out = self.e_kan(out[:, -1, :])
        return out
    def to(self, device):
        super(GRU_ekan, self).to(device)
        self.device = device
        self.gru.to(device).double()
        self.e_kan.to(device).double()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1, self.conv2, self.chomp2, self.relu2, self.dropout2).double()
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1).double() if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        # self.network.double()


    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class Chomp1d(nn.Module):
    def __init__(self, padding):
        super(Chomp1d, self).__init__()
        self.padding = padding

    def forward(self, x):
        ##Chomp1d 是一个简单的自定义层，用于剪切掉因为填充(padding)导致的多余的输出，这是保证因果卷积不看到未来信息的关键。
        return x[:, :, :-self.padding]


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_outputs, num_channels, device, kernel_size=2, dropout=0.2, use_kan=True):
        super(TemporalConvNet, self).__init__()
        self.device = device
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]

        # for i in range(num_levels):
        #     kernel_size = 2 ** (i + 1)  # 每层的卷积核大小
        #     in_channels = num_inputs if i == 0 else num_channels[i - 1]
        #     out_channels = num_channels[i]
        #     layers.append(nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2))
        #     layers.append(nn.ReLU())

        self.network = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], num_outputs).double()  # 修改以匹配输出特征数

    def forward(self, x):
        x = x.to(self.device).double()
        x = x.transpose(1,2)  # 将 batch_size, sequence_length, num_features 转换为 batch_size, num_features, sequence_length
        x = self.network(x).double()
        x = x[:, :, -1]  # 选择每个序列的最后一个输出
        # x = self.fc(x)
        x = torch.sigmoid(self.fc(x))
        return x

    def to(self, device):
        super(TemporalConvNet, self).to(device)
        self.device = device
        self.network = self.network.to(device).double()  # 将网络层权重和偏置转换为双精度浮点型
        self.fc = self.fc.to(device).double()  # 将全连接层转换为双精度浮点型


class TemporalConvNet_ekan(nn.Module):
    def __init__(self, num_inputs, num_outputs, num_channels, device, kernel_size=2, dropout=0.2, use_kan=True):
        super(TemporalConvNet_ekan, self).__init__()
        self.device = device
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)
        self.e_kan = KAN([num_channels[-1], 10, num_outputs], device=self.device)

    def forward(self, x):
        x = x.to(self.device)
        x = x.transpose(1,2)  # 将 batch_size, sequence_length, num_features 转换为 batch_size, num_features, sequence_length
        x = self.network(x)
        x = x[:, :, -1]  # 选择每个序列的最后一个输出
        x = self.e_kan(x)
        return x

    def to(self, device):
        super(TemporalConvNet_ekan, self).to(device)
        self.device = device

class Local_KAN(torch.nn.Module):
    def __init__(
        self,
        layers_hidden,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
        device=None
    ):
        
        super(Local_KAN, self).__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.device = device if device is not None else torch.device("cpu")

        # self.layers = torch.nn.ModuleList()
        self.layers = torch.nn.ModuleList().double().to(self.device)
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                ).to(self.device)
            )

    def forward(self, x: torch.Tensor, update_grid=False):
        x = x.to(self.device)
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )
       


class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (
                    torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        # x = x.view(-1, self.in_features)
        x = x.reshape(-1, self.in_features)


        # base_output = F.linear(self.base_activation(x), self.base_weight)
        # spline_output = F.linear(
        #     self.b_splines(x).view(x.size(0), -1),
        #     self.scaled_spline_weight.view(self.out_features, -1),
        # )
        base_output = F.linear(self.base_activation(x), self.base_weight.double())
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1).double(),
            self.scaled_spline_weight.view(self.out_features, -1).double(),
        )

        output = base_output + spline_output
        
        output = output.view(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(
                self.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )



class Cnn_TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_outputs, num_channels, device, kernel_size=2, dropout=0.2):
        super(Cnn_TemporalConvNet, self).__init__()
        self.device = device

        # 添加卷积层用于特征提取
        self.conv1 = nn.Conv1d(num_inputs, num_channels[0], kernel_size=3, padding=1)

        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_channels[0] if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)
        self.fc1 = nn.Linear(num_channels[-1], 10)
        self.fc2 = nn.Linear(10, num_outputs)

    def forward(self, x):
        x = x.to(self.device)
        x = x.transpose(1, 2)  # batch_size, num_features, sequence_length
        x = self.conv1(x)
        residual = x  # 残差连接
        x = self.network(x)
        x = x + residual  # 添加残差
        x = x[:, :, -1]  # 选择每个序列的最后一个输出
        x = self.fc1(x)
        x = self.fc2(F.relu(x))
        return x

    def to(self, device):
        super(Cnn_TemporalConvNet, self).to(device)
        self.device = device



class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, num_heads, num_layers, num_outputs,hidden_space, dropout_rate=0.1):
        super(TimeSeriesTransformer, self).__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_outputs = num_outputs
        self.hidden_space=hidden_space

        # Transformer 的 Encoder 部分
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_space,  # 输入特征维度
            nhead=num_heads,  # 多头注意力机制的头数
            dropout=dropout_rate
        )
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=num_layers).double()

        # 将 Encoder 的输出通过一个全连接层转换为所需的输出维度
        self.output_layer = nn.Linear(hidden_space, num_outputs).double()
        self.transform_layer=nn.Linear(input_dim, hidden_space).double()

    def forward(self, x):
        # 转换输入数据维度以符合 Transformer 的要求：(seq_len, batch_size, feature_dim)

        x = x.permute(1, 0, 2)
        x = self.transform_layer(x)
        # Transformer 编码器
        x = self.transformer_encoder(x)

        # 取最后一个时间步的输出
        x = x[-1, :, :]

        # 全连接层生成最终输出
        x = self.output_layer(x)
        return x

class TimeSeriesTransformer_ekan(nn.Module):
    def __init__(self, input_dim, num_heads, num_layers, num_outputs,hidden_space, dropout_rate=0.1):
        super(TimeSeriesTransformer_ekan, self).__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_outputs = num_outputs
        self.hidden_space=hidden_space

        # Transformer 的 Encoder 部分
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_space,  # 输入特征维度
            nhead=num_heads,  # 多头注意力机制的头数
            dropout=dropout_rate
        )
        self.transformer_encoder = nn.TransformerEncoder(transformer_layer, num_layers=num_layers)

        # 将 Encoder 的输出通过一个全连接层转换为所需的输出维度
        self.e_kan = KAN([hidden_space, 10, num_outputs])
        self.transform_layer=nn.Linear(input_dim, hidden_space)

    def forward(self, x):
        # 转换输入数据维度以符合 Transformer 的要求：(seq_len, batch_size, feature_dim)

        x = x.permute(1, 0, 2)
        x = self.transform_layer(x)
        # Transformer 编码器
        x = self.transformer_encoder(x)

        # 取最后一个时间步的输出
        x = x[-1, :, :]

        # 全连接层生成最终输出
        x = self.e_kan(x)
        return x



# 以下是多层kan组合的类

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        """
        :param num_features: the number of features or channels
        :param eps: a value added for numerical stability
        :param affine: if True, RevIN has learnable affine parameters
        """
        super(RevIN, self).__init__()

        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self._init_params()

    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)

        elif mode == 'denorm':
            x = self._denormalize(x)

        else:
            raise NotImplementedError

        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias

        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        x = x + self.mean

        return x


class AdaptiveGate(nn.Module):
    def __init__(self, input_dim, num_experts):
        super(AdaptiveGate, self).__init__()
        # self.fc1 = nn.Linear(input_dim+1, 64).double()
        self.fc1 = nn.Linear(input_dim, 64).double()
        self.fc2 = nn.Linear(64, num_experts).double()

    def forward(self, x):
        x = F.relu(self.fc1(x))
        weights = self.fc2(x)
        return weights

class DenseRMoK(nn.Module):
    def __init__(self, hist_len, pred_len, var_num, output_dim, device, num_experts=4, drop=0.1, revin_affine=True):
        super(DenseRMoK, self).__init__()
        self.hist_len = hist_len
        self.pred_len = pred_len        # 预测步长
        self.var_num = var_num
        self.num_experts = num_experts    # 专家数量
        self.output_dim = output_dim
        self.drop = drop
        self.revin_affine = revin_affine
        self.device = device
        self.AdaptiveGate = AdaptiveGate(hist_len, num_experts)

        self.gate = nn.Linear(hist_len, num_experts).double()    # 线性层，用于生成专家的选择分数
        self.softmax = nn.Softmax(dim=-1).double()               # softmax层，用于将专家的选择分数转换为概率分布
        self.experts = nn.ModuleList([                  
            TaylorKANLayer(hist_len, pred_len, order=3, addbias=True),
            TaylorKANLayer(hist_len, pred_len, order=3, addbias=True),
            # WaveKANLayer(hist_len, pred_len, wavelet_type="mexican_hat", device=device),
            # WaveKANLayer(hist_len, pred_len, wavelet_type="mexican_hat", device=device),
            # HilbertTransformLayer(hist_len, pred_len),                  # 固定希尔伯特变换
            # HilbertTransformLayer(hist_len, pred_len),
            LearnableHilbertTransformLayer(hist_len, pred_len),             # 可学习希尔伯特变换
            LearnableHilbertTransformLayer(hist_len, pred_len),
            
        ])                                                  # 包含多个专家的模块列表，每个专家都是一个不同的神经网络层，目前前两层是泰勒级数展开，后两层是小波变换

        self.dropout = nn.Dropout(drop)                     # dropout 层，用于防止过拟合
        self.rev = RevIN(var_num, affine=revin_affine)       # RevIN 层，用于对输入数据进行归一化处理
        
        self.lstm = nn.LSTM(self.var_num, 96, 1, batch_first=True).double()
        self.lstm_e_kan = Local_KAN([96, output_dim], device=self.device)        # 使用lstm时用这个层
        self.e_kan = Local_KAN([self.var_num, output_dim], device=self.device)

        # Dropout正则化
        # self.dropout = nn.Dropout(p=0.5).double()

    # def forward(self, var_x, marker_x):    
    def forward(self, var_x):
        var_x = var_x.unsqueeze(3)
        var_x = var_x[..., 0]  # x: [B, Li, N]    形状为 [B, Li, N]，其中 B 是批次大小，Li 是历史时间步长，N 是变量的数量。
        x = var_x[:,-1:,:]
        B, L, N = var_x.shape
        # var_x = self.rev(var_x, 'norm') if self.rev else var_x
        var_x = self.dropout(var_x).transpose(1, 2).reshape(B * N, L)
        # var_x = var_x.transpose(1, 2).reshape(B * N, L)

        # score0 = F.softmax(self.gate(var_x), dim=-1)  # (BxN, E)
        score = F.softmax(self.AdaptiveGate(var_x), dim=-1)  # (BxN, E)

        expert_outputs = torch.stack([self.experts[i](var_x) for i in range(self.num_experts)], dim=-1)  # (BxN, Lo, E)

        prediction = torch.einsum("BLE,BE->BL", expert_outputs, score).reshape(B, N, -1).permute(0, 2, 1)   # .permute(0, 2, 1)为了满足lstm的输入格式
        # prediction = self.rev(prediction, 'denorm')
        
        
        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(1, prediction.size(0), 96).to(self.device).requires_grad_().double()
        c0 = torch.zeros(1, prediction.size(0), 96).to(self.device).requires_grad_().double()
        # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        out, (hn, cn) = self.lstm(prediction, (h0.detach(), c0.detach()))
        out = self.dropout(out)
        out = self.lstm_e_kan(out[:, -1, :])
        
        # if prediction.shape[2] == x.shape[2]:
        #     out = prediction + x  
        # else:
        #     out = prediction
        # out = self.dropout(out)
        # out = self.e_kan(out[:, -1, :])
        return out



class MultKan(nn.Module):
    def __init__(self, num_inputs, num_outputs, num_channels, device,drop=0.1):
        super(MultKan, self).__init__()
        self.device = device
        layers = []
        self.dropout = nn.Dropout(drop)     
        num_levels = len(num_channels)
        for i in range(num_levels):
            input_dim = num_inputs if i == 0 else num_channels[i - 1]
            output_dim = num_channels[i]
            layers += [Local_KAN([input_dim, 10, output_dim], device=self.device)]
        self.network = nn.Sequential(*layers)
        
        # LSTM网络层
        # self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True).double()
        self.lstm = nn.LSTM(num_channels[-1], 96, 1, batch_first=True).double()
        # self.e_kan = Local_KAN([96, num_outputs], device=self.device)
        self.e_kan = Local_KAN([num_channels[-1], num_outputs], device=self.device)
        
    def forward(self, x):
        x = x.to(self.device)
        x = self.dropout(x)
        # x = x.transpose(1,2)
        x = self.network(x)
        # # 初始化隐藏状态和细胞状态
        # h0 = torch.zeros(1, x.size(0), 96).to(self.device).requires_grad_().double()
        # c0 = torch.zeros(1, x.size(0), 96).to(self.device).requires_grad_().double()
        # # 前向传播LSTM，返回输出和最新的隐藏状态与细胞状态
        # out, (hn, cn) = self.lstm(x, (h0.detach(), c0.detach()))
        # # x = x[:, :, -1]  # 选择每个序列的最后一个输出
        # # x = self.e_kan(x)
        # out = self.e_kan(out[:, -1, :])
        out = self.e_kan(x[:, -1, :])
        return out


# class LearnableHilbertTransformLayer(nn.Module):
#     """
#     可学习的希尔伯特变换层，用于计算时序数据的瞬时幅度和频率。
#     添加了可学习的希尔伯特滤波器和组合权重参数。
#     """

#     def __init__(self, hist_len, pred_len):
#         super(LearnableHilbertTransformLayer, self).__init__()
#         self.hist_len = hist_len    # 输入的历史时间步长
#         self.pred_len = pred_len    # 预测的时间步长

#         # 初始化可学习的希尔伯特滤波器参数
#         self.h_filter = nn.Parameter(torch.ones(hist_len, dtype=torch.complex64))
#         self.h_filter.data[0] = self.h_filter.data[hist_len // 2] = 1  # 保持与常规希尔伯特滤波器类似的初始化
#         if hist_len % 2 == 0:
#             self.h_filter.data[1:hist_len // 2] = 2
#         else:
#             self.h_filter.data[1:(hist_len + 1) // 2] = 2

#         # 可学习的幅度和频率组合权重
#         self.amplitude_weight = nn.Parameter(torch.tensor(0.5))
#         self.frequency_weight = nn.Parameter(torch.tensor(0.5))

#     def forward(self, x):
#         # 假设 x 的形状为 (B * N, hist_len)
#         B_N, L = x.shape

#         # 1. 计算希尔伯特变换
#         Xf = torch.fft.fft(x, dim=-1)  # 对输入数据 x 进行 FFT

#         # 2. 乘以可学习的希尔伯特滤波器
#         h = self.h_filter.view(1, -1)  # 将 h_filter 重塑为 (1, hist_len) 以适配输入形状
#         Xf_hilbert = Xf * h  # 应用希尔伯特滤波器
#         analytic_signal = torch.fft.ifft(Xf_hilbert, dim=-1)  # 返回解析信号

#         # 3. 计算瞬时幅度和瞬时相位
#         amplitude_envelope = torch.abs(analytic_signal)
#         instantaneous_phase = torch.angle(analytic_signal)

#         # 4. 计算瞬时频率（相位变化率）
#         instantaneous_frequency = torch.diff(instantaneous_phase, dim=-1) * (1 / (2 * torch.pi))
#         instantaneous_frequency = nn.functional.pad(instantaneous_frequency, (1, 0), mode='constant', value=0)

#         # 5. 根据 pred_len 选择时间步，输出大小为 (B * N, pred_len)
#         if self.pred_len < self.hist_len:
#             amplitude_envelope = amplitude_envelope[:, -self.pred_len:]
#             instantaneous_frequency = instantaneous_frequency[:, -self.pred_len:]

#         # 6. 使用可学习的权重组合瞬时幅度和频率
#         combined_output = self.amplitude_weight * amplitude_envelope + self.frequency_weight * instantaneous_frequency
#         return combined_output



# class HilbertTransformLayer(nn.Module):
#     """
#     希尔伯特变换层，用于计算时序数据的瞬时幅度和频率。
#     适用于 DenseRMoK 的专家层，输出与其他专家层匹配的形状。
#     """

#     def __init__(self, hist_len, pred_len):
#         super(HilbertTransformLayer, self).__init__()
#         self.hist_len = hist_len    # 输入的历史时间步长
#         self.pred_len = pred_len    # 预测的时间步长

#     def forward(self, x):
#         # 假设 x 的形状为 (B * N, hist_len)
#         B_N, L = x.shape

#         # 1. 计算希尔伯特变换
#         Xf = torch.fft.fft(x, dim=-1)   # 对输入数据 x 进行 FFT
#         h = torch.zeros(L, device=x.device, dtype=torch.complex64)

#         # 2. 构造希尔伯特滤波器
#         if L % 2 == 0:
#             h[0] = h[L // 2] = 1
#             h[1:L // 2] = 2
#         else:
#             h[0] = 1
#             h[1:(L + 1) // 2] = 2
#         h = h.view(1, -1)  # 使 h 适配输入的 (1, hist_len) 形状

#         # 3. 乘以滤波器
#         Xf_hilbert = Xf * h    # 滤波器应用于频域的输入信号
#         analytic_signal = torch.fft.ifft(Xf_hilbert, dim=-1)   # 返回解析信号

#         # 4. 计算瞬时幅度和瞬时相位
#         amplitude_envelope = torch.abs(analytic_signal)
#         instantaneous_phase = torch.angle(analytic_signal)

#         # 5. 计算瞬时频率（相位变化率）
#         instantaneous_frequency = torch.diff(instantaneous_phase, dim=-1) * (1 / (2 * torch.pi))
#         # 瞬时频率 shape 变为 (B * N, L-1)，与 amplitude_envelope 不同步
#         # 使用零填充对齐长度
#         instantaneous_frequency = nn.functional.pad(instantaneous_frequency, (1, 0), mode='constant', value=0)

#         # 6. 根据 pred_len 选择时间步，输出大小为 (B * N, pred_len)
#         if self.pred_len < self.hist_len:
#             amplitude_envelope = amplitude_envelope[:, -self.pred_len:]
#             instantaneous_frequency = instantaneous_frequency[:, -self.pred_len:]

#         # 7. 拼接瞬时幅度和瞬时频率
#         # combined_output = torch.cat([amplitude_envelope, instantaneous_frequency], dim=-1)
#         combined_output = 0.5 * amplitude_envelope + 0.5 * instantaneous_frequency
#         return combined_output


class LearnableHilbertTransformLayer(nn.Module):
    """
    可学习的希尔伯特变换层，用于计算时序数据的瞬时幅度和频率。
    添加了可学习的希尔伯特滤波器和组合权重参数，以及自适应卷积层。
    """

    def __init__(self, hist_len, pred_len):
        super(LearnableHilbertTransformLayer, self).__init__()
        self.hist_len = hist_len    # 输入的历史时间步长
        self.pred_len = pred_len    # 预测的时间步长

        # 初始化可学习的希尔伯特滤波器参数
        self.h_filter = nn.Parameter(torch.ones(hist_len, dtype=torch.complex64))
        self.h_filter.data[0] = self.h_filter.data[hist_len // 2] = 1  # 保持与常规希尔伯特滤波器类似的初始化
        if hist_len % 2 == 0:
            self.h_filter.data[1:hist_len // 2] = 2
        else:
            self.h_filter.data[1:(hist_len + 1) // 2] = 2

        # 可学习的幅度和频率组合权重
        self.amplitude_weight = nn.Parameter(torch.tensor(0.5))
        self.frequency_weight = nn.Parameter(torch.tensor(0.5))

        # 自适应卷积层，用于对幅度和频率数据进一步特征提取
        self.conv = nn.Conv1d(in_channels=2, out_channels=1, kernel_size=3, padding=1).double()

    def forward(self, x):
        # 假设 x 的形状为 (B * N, hist_len)
        B_N, L = x.shape

        # 1. 计算希尔伯特变换
        Xf = torch.fft.fft(x, dim=-1)  # 对输入数据 x 进行 FFT

        # 2. 乘以可学习的希尔伯特滤波器
        h = self.h_filter.view(1, -1)  # 将 h_filter 重塑为 (1, hist_len) 以适配输入形状
        Xf_hilbert = Xf * h  # 应用希尔伯特滤波器
        analytic_signal = torch.fft.ifft(Xf_hilbert, dim=-1)  # 返回解析信号

        # 3. 计算瞬时幅度和瞬时相位
        amplitude_envelope = torch.abs(analytic_signal)
        instantaneous_phase = torch.angle(analytic_signal)

        # 4. 计算瞬时频率（相位变化率）
        instantaneous_frequency = torch.diff(instantaneous_phase, dim=-1) * (1 / (2 * torch.pi))
        instantaneous_frequency = nn.functional.pad(instantaneous_frequency, (1, 0), mode='constant', value=0)

        # 5. 根据 pred_len 选择时间步，输出大小为 (B * N, pred_len)
        if self.pred_len < self.hist_len:
            amplitude_envelope = amplitude_envelope[:, -self.pred_len:]
            instantaneous_frequency = instantaneous_frequency[:, -self.pred_len:]

        # 6. 使用卷积层对幅度和频率数据进行进一步特征提取
        # 将幅度和频率数据组合为 (B * N, 2, pred_len) 以适配卷积层输入
        combined_input = torch.cat([amplitude_envelope.unsqueeze(1), instantaneous_frequency.unsqueeze(1)], dim=1)
        combined_output = self.conv(combined_input).squeeze(1)  # 卷积层输出后去掉通道维度

        # 7. 使用可学习的权重进一步组合瞬时幅度和频率特征
        combined_output = self.amplitude_weight * amplitude_envelope + self.frequency_weight * instantaneous_frequency
        return combined_output



class TaylorKANLayer(nn.Module):
    """
    https://github.com/Muyuzhierchengse/TaylorKAN/
    
    泰勒级数展开可以捕捉输入数据的局部特性，因此在某些情况下可能比传统的线性变换更有效
    
        捕捉非线性关系：时间序列数据通常包含复杂的非线性关系，泰勒级数展开可以捕捉这些关系，从而提高模型的预测性能。

        特征提取：泰勒级数展开可以将输入数据转换为更高阶的特征，这些特征可能包含更多的信息，有助于提高模型的预测能力。

        局部特性建模：泰勒级数展开可以捕捉输入数据的局部特性，这对于时间序列预测尤为重要，因为时间序列数据通常是随时间变化的，需要模型能够捕捉到这些变化。

        参数共享：在泰勒级数展开中，不同阶数的系数可以共享，这有助于减少模型的参数数量，从而降低过拟合的风险。
        
        
    训练过程不断优化泰勒展开各项系数和偏置项，使得模型能够更好地捕捉输入数据的特性，从而提高预测性能。
    """

    def __init__(self, input_dim, out_dim, order, addbias=True):
        super(TaylorKANLayer, self).__init__()
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.order = order    # 泰勒级数展开的阶数
        self.addbias = addbias    # 是否添加偏置项，默认为 True

        self.coeffs = nn.Parameter(torch.randn(out_dim, input_dim, order) * 0.01)   # 用于存储泰勒级数展开的系数，初始化为随机数并乘以 0.01
        if self.addbias:
            self.bias = nn.Parameter(torch.zeros(1, out_dim))

    def forward(self, x):
        shape = x.shape
        outshape = shape[0:-1] + (self.out_dim,)     # 计算输出数据的形状，除了最后一个维度是 out_dim
        x = torch.reshape(x, (-1, self.input_dim))    # 将输入数据展平为一维，形状为 (batch_size, input_dim)
        x_expanded = x.unsqueeze(1).expand(-1, self.out_dim, -1)    # 扩展 x 的第二个维度，使其形状为 (batch_size, out_dim, input_dim)

        y = torch.zeros((x.shape[0], self.out_dim), device=x.device)   # 初始化输出 y 为全零张量，形状为 (batch_size, out_dim)

        for i in range(self.order):   # 计算泰勒级数展开的每一项
            term = (x_expanded ** i) * self.coeffs[:, :, i]   # 计算 x_expanded 的 i 次幂并乘以相应的系数
            y += term.sum(dim=-1)

        if self.addbias:
            y += self.bias       # 添加偏置项

        y = torch.reshape(y, outshape)
        return y



class WaveKANLayer(nn.Module):
    '''This is a sample code for the simulations of the paper:
    Bozorgasl, Zavareh and Chen, Hao, Wav-KAN: Wavelet Kolmogorov-Arnold Networks (May, 2024)

    https://arxiv.org/abs/2405.12832
    and also available at:
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4835325
    We used efficient KAN notation and some part of the code:+

    '''

    def __init__(self, in_features, out_features,device, wavelet_type='mexican_hat', with_bn=True):
        super(WaveKANLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.wavelet_type = wavelet_type      # 小波类型
        self.with_bn = with_bn

        # Parameters for wavelet transformation
        self.scale = nn.Parameter(torch.ones(out_features, in_features))
        self.translation = nn.Parameter(torch.zeros(out_features, in_features))

        # self.weight1 is not used; you may use it for weighting base activation and adding it like Spl-KAN paper
        self.weight1 = nn.Parameter(torch.Tensor(out_features, in_features))
        self.wavelet_weights = nn.Parameter(torch.Tensor(out_features, in_features))

        nn.init.kaiming_uniform_(self.wavelet_weights, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.weight1, a=math.sqrt(5))

        # Base activation function #not used for this experiment
        self.base_activation = nn.SiLU()

        # Batch normalization
        if self.with_bn:
            self.bn = nn.BatchNorm1d(out_features).double()

    def wavelet_transform(self, x):
        # 不同类型的小波变换，包括墨西哥帽小波（Mexican Hat）、Morlet 小波、导数高斯小波（Dog）、Meyer 小波和 Shannon 小波
        if x.dim() == 2:
            x_expanded = x.unsqueeze(1)
        else:
            x_expanded = x

        translation_expanded = self.translation.unsqueeze(0).expand(x.size(0), -1, -1)
        scale_expanded = self.scale.unsqueeze(0).expand(x.size(0), -1, -1)
        x_scaled = (x_expanded - translation_expanded) / scale_expanded

        # Implementation of different wavelet types
        if self.wavelet_type == 'mexican_hat':
            term1 = ((x_scaled ** 2) - 1)
            term2 = torch.exp(-0.5 * x_scaled ** 2)
            wavelet = (2 / (math.sqrt(3) * math.pi ** 0.25)) * term1 * term2
            wavelet_weighted = wavelet * self.wavelet_weights.unsqueeze(0).expand_as(wavelet)
            wavelet_output = wavelet_weighted.sum(dim=2)
        elif self.wavelet_type == 'morlet':
            omega0 = 5.0  # Central frequency
            real = torch.cos(omega0 * x_scaled)
            envelope = torch.exp(-0.5 * x_scaled ** 2)
            wavelet = envelope * real
            wavelet_weighted = wavelet * self.wavelet_weights.unsqueeze(0).expand_as(wavelet)
            wavelet_output = wavelet_weighted.sum(dim=2)

        elif self.wavelet_type == 'dog':
            # Implementing Derivative of Gaussian Wavelet
            dog = -x_scaled * torch.exp(-0.5 * x_scaled ** 2)
            wavelet = dog
            wavelet_weighted = wavelet * self.wavelet_weights.unsqueeze(0).expand_as(wavelet)
            wavelet_output = wavelet_weighted.sum(dim=2)
        elif self.wavelet_type == 'meyer':
            # Implement Meyer Wavelet here
            # Constants for the Meyer wavelet transition boundaries
            v = torch.abs(x_scaled)
            pi = math.pi

            def meyer_aux(v):
                return torch.where(v <= 1 / 2, torch.ones_like(v),
                                   torch.where(v >= 1, torch.zeros_like(v), torch.cos(pi / 2 * nu(2 * v - 1))))

            def nu(t):
                return t ** 4 * (35 - 84 * t + 70 * t ** 2 - 20 * t ** 3)

            # Meyer wavelet calculation using the auxiliary function
            wavelet = torch.sin(pi * v) * meyer_aux(v)
            wavelet_weighted = wavelet * self.wavelet_weights.unsqueeze(0).expand_as(wavelet)
            wavelet_output = wavelet_weighted.sum(dim=2)
        elif self.wavelet_type == 'shannon':
            # Windowing the sinc function to limit its support
            pi = math.pi
            sinc = torch.sinc(x_scaled / pi)  # sinc(x) = sin(pi*x) / (pi*x)

            # Applying a Hamming window to limit the infinite support of the sinc function
            window = torch.hamming_window(x_scaled.size(-1), periodic=False, dtype=x_scaled.dtype,
                                          device=x_scaled.device)
            # Shannon wavelet is the product of the sinc function and the window
            wavelet = sinc * window
            wavelet_weighted = wavelet * self.wavelet_weights.unsqueeze(0).expand_as(wavelet)
            wavelet_output = wavelet_weighted.sum(dim=2)
            # You can try many more wavelet types ...
        else:
            raise ValueError("Unsupported wavelet type")

        return wavelet_output

    def forward(self, x):
        wavelet_output = self.wavelet_transform(x)    # 先进行小波变换
        # You may like test the cases like Spl-KAN
        # wav_output = F.linear(wavelet_output, self.weight)
        # base_output = F.linear(self.base_activation(x), self.weight1)

        # base_output = F.linear(x, self.weight1)        # 线性变换计算基激活函数的输出
        combined_output = wavelet_output  # + base_output

        # Apply batch normalization
        if self.with_bn:
            return self.bn(combined_output)
        else:
            return combined_output

