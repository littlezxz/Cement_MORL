import torch
import torch.nn as nn


# 定义基础CNN类
class CNN1(nn.Module):
    def __init__(self, model_parameter):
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
        super(CNN1, self).__init__()
        self.in_channels = model_parameter["in_channels"]
        self.out_channels = model_parameter["out_channels"]
        self.hidden_size = model_parameter["hidden_size"]
        self.num_layers = model_parameter["num_layers"]
        self.output_size = model_parameter["output_size"]
        self.batch_size = model_parameter["batch_size"]
        self.num_directions = 1  # 单向LSTM
        self.relu = nn.ReLU(inplace=True)

        # (batch_size=64, seq_len=3, input_size=3) ---> permute(0, 2, 1)
        # (64, 3, 3)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=self.in_channels, out_channels=self.out_channels, kernel_size=2),
            # shape(7,--)  ->(64,3,2)
            nn.ReLU())
        self.lstm = nn.LSTM(input_size=self.out_channels, hidden_size=self.hidden_size, num_layers=self.num_layers,
                            batch_first=True)
        self.fc = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        batch_size, seq_len = x.size()[0], x.size()[1]
        h_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size, device=x.device)
        # output(batch_size, seq_len, num_directions * hidden_size)
        output, _ = self.lstm(x, (h_0, c_0))
        pred = self.fc(output)
        pred = pred[:, -1, :]
        return pred


class CNN(nn.Module):
    def __init__(self, model_parameter):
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
        self.in_channels = model_parameter["in_channels"]
        self.out_channels = model_parameter["out_channels"]
        self.hidden_size = model_parameter["hidden_size"]
        self.num_layers = model_parameter["num_layers"]
        self.output_size = model_parameter["output_size"]
        self.batch_size = model_parameter["batch_size"]
        self.num_directions = 1  # 单向LSTM
        self.relu = nn.ReLU(inplace=True)

        # (batch_size=64, seq_len=3, input_size=3) ---> permute(0, 2, 1)
        # (64, 3, 3)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=self.in_channels, out_channels=self.out_channels, kernel_size=3),
            # shape(7,--)  ->(64,3,2)
            nn.ReLU())
        self.lstm = nn.LSTM(input_size=self.out_channels, hidden_size=self.hidden_size, num_layers=self.num_layers,
                            batch_first=True)
        self.fc = nn.Linear(self.hidden_size, self.output_size)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        batch_size, seq_len = x.size()[0], x.size()[1]
        h_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size, device=x.device)
        # output(batch_size, seq_len, num_directions * hidden_size)
        output, _ = self.lstm(x, (h_0, c_0))
        pred = self.fc(output)
        pred = pred[:, -1, :]
        return pred


if __name__ == '__main__':
    model = CNN(model_parameter={"in_channels": 8, "out_channels": 3, "hidden_size": 64, "num_layers": 1,
                                 "output_size": 1, "batch_size": 64})
    print(model)
    input_tensor = torch.randn(64, 60, 8)
    output_tensor = model(input_tensor)
    print(output_tensor.shape)
