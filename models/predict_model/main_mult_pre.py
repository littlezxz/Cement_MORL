import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import time
import math, time
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
import plotly.graph_objects as go
from torch.utils.tensorboard import SummaryWriter

from algo_predict.util import split_data2
import argparse
import os
from algo_predict.model import *
from algo_predict.util import *
from pathlib import Path

from utils.load_data import load_data2
from utils.fonts import set_fonts, get_fonts_path
from matplotlib import font_manager

from utils.select_gpu import select_least_used_gpu
from utils.metrics import *
from torch.utils.data import DataLoader, TensorDataset

font_path = get_fonts_path()  # 根据安装的字体路径调整
font_prop = font_manager.FontProperties(fname=font_path)
chinese_font = font_prop
plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题


class Train_Test:

    def __init__(self, args):
        self.model = None
        self.args = args
        
        # one_scaler = MinMaxScaler(feature_range=(-1, 1))
        # one_scaled = one_scaler.fit_transform(data[['Open']])
        output_colnames = self.args.output_features
        param = list(output_colnames)
        param_index = range(len(param))
        self.param_index_dict = dict(zip(param_index, param))
        self.x_train, self.y_train, self.x_test, self.y_test = None, None, None, None
        self.train_loader = None
        self.test_loader = None
        

        # self.x_train = torch.tensor(x_train, dtype=torch.float32).to(self.args.device)
        # self.x_test = torch.tensor(x_test, dtype=torch.float32).to(self.args.device)
        # # self.x_val = torch.tensor(x_val, dtype=torch.float32).to(self.args.device)
        # self.y_train = torch.tensor(y_train, dtype=torch.float32).to(self.args.device)
        # self.y_test = torch.tensor(y_test, dtype=torch.float32).to(self.args.device)
        # # self.y_val = torch.tensor(y_val, dtype=torch.float32).to(self.args.device)
        
        self.MODEL_CLASSES = {
            'LSTM': LSTM,
            'LSTM_ekan': LSTM_ekan,
            'CNN': CNN,
            'CNN_LSTM': CNN_LSTM,
            'BiLSTM': BiLSTM,
            'BiLSTM_ekan': BiLSTM_ekan,
            'GRU': GRU,
            'GRU_ekan': GRU_ekan,
            'TCN': TemporalConvNet,
            'CNN_TCN':Cnn_TemporalConvNet,
            'TCN_ekan': TemporalConvNet_ekan,
            'Transformer': TimeSeriesTransformer,
            'Transformer_ekan': TimeSeriesTransformer_ekan, 
            'DenseRMoK': DenseRMoK
        }
        self.hyperparameters={}
        current_time = time.strftime("%Y%m%d_%H%M%S")
        output_features_name = '_'.join(item.strip("'") for item in self.args.output_features)
        
        self.file_path = f'model_save/predict/{output_features_name}/{current_time}_{self.args.model_name}'
        if not os.path.exists(self.file_path):
            os.makedirs(self.file_path)

    def train(self):
        data = pd.read_csv(self.args.path + self.args.data)
        data = load_data2(data, window_size=self.args.slid_ave_window_size)
        # 如果args.data_num不为空
        if self.args.data_num is not None:
            # 获取data的前data_num行数据
            data = data.iloc[:self.args.data_num]
        else:
            pass
        # 获取data的前data_num行数据
        
        self.features = data[self.args.input_features]
        scaler = MinMaxScaler(feature_range=(-1, 1))
        # scaler = StandardScaler(feature_range=(-1, 1))
        self.features_scaled = scaler.fit_transform(self.features)  # 输入数据归一化

        self.target_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.target = data[self.args.output_features]
        self.target_scaled = self.target_scaler.fit_transform(self.target)  # 输出数据归一化
        
        x_train, y_train, x_test, y_test = split_data2(self.features_scaled, self.target_scaled,self.args.window_size, self.args.predict_step_size)
        logger.info(f'x_train.shape = {x_train.shape}')
        logger.info(f'y_train.shape = {y_train.shape}')
        # logger.info(f'x_val.shape = {x_val.shape}')
        # logger.info(f'y_val.shape = {y_val.shape}')
        logger.info(f'x_test.shape = {x_test.shape}')
        logger.info(f'y_test.shape = {y_test.shape}')


        self.x_train = torch.tensor(x_train, dtype=torch.float64).to(self.args.device)
        self.x_test = torch.tensor(x_test, dtype=torch.float64).to(self.args.device)
        # self.x_val = torch.tensor(x_val, dtype=torch.float64).to(self.args.device)
        self.y_train = torch.tensor(y_train, dtype=torch.float64).to(self.args.device)
        self.y_test = torch.tensor(y_test, dtype=torch.float64).to(self.args.device)
        # self.y_val = torch.tensor(y_val, dtype=torch.float64).to(self.args.device)
        
        # 创建 TensorDataset
        train_dataset = TensorDataset(self.x_train, self.y_train)
        # val_dataset = TensorDataset(self.x_val, self.y_val)
        test_dataset = TensorDataset(self.x_test, self.y_test)

        # 创建 DataLoader
        self.train_loader = DataLoader(train_dataset, batch_size=self.args.batch_size, shuffle=True)
        # self.val_loader = DataLoader(val_dataset, batch_size=self.args.batch_size, shuffle=False)
        self.test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size, shuffle=False)
        
        
        # 是否查看数据集可视化
        if self.args.vision:
            # 预测目标可视化
            for i in range(len(self.args.output_features)):
                plt.clf()
                # sns.set_style("darkgrid")
                plt.figure(figsize=(16, 9))
                # plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
                # plt.rcParams['axes.unicode_minus'] = False
                plt.plot(self.target[[self.args.output_features[i]]])
                # plt.xticks(range(0, data.shape[0], 20), data['DateTime'].loc[::20], rotation=45)
                plt.title(self.args.output_features[i], fontsize=18, fontweight='bold', fontproperties=font_prop)
                plt.xlabel('Step', fontsize=18)
                plt.ylabel('Value', fontsize=18)
                plt.savefig(os.path.join(self.file_path, f'target_{self.args.output_features[i]}.png'), dpi=500)
                # plt.show()
        else:
            pass
        # 将此次训练的模型参数和数据参数保存至self.file_path下的param.csv文件
        with open(os.path.join(self.file_path, 'param.csv'), mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            for key, value in vars(self.args).items():
                writer.writerow([key, value])
        logger.info(f'参数文件已保存至 {self.file_path}/param.csv')
        
        if self.args.model_name == 'LSTM':
            self.model = LSTM(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim, num_layers=self.args.n_layers,
                              output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim, 'num_layers':self.args.n_layers,
                              'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'LSTM_ekan':
            self.model = LSTM_ekan(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim,
                                   num_layers=self.args.n_layers,
                                   output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'CNN':
            self.model = CNN(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim,
                                   num_layers=self.args.n_layers,
                                   output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'CNN_LSTM':
            self.model = CNN_LSTM(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim,
                                   num_layers=self.args.n_layers,
                                   output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'BiLSTM':
            self.model = BiLSTM(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim,
                                num_layers=self.args.n_layers,
                                output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'BiLSTM_ekan':
            self.model = BiLSTM_ekan(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim,
                                     num_layers=self.args.n_layers,
                                     output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'GRU':
            self.model = GRU(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim, num_layers=self.args.n_layers,
                             output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'GRU_ekan':
            self.model = GRU_ekan(input_dim=len(self.args.input_features), hidden_dim=self.args.hidden_dim,
                                  num_layers=self.args.n_layers,
                                  output_dim=len(self.args.output_features), device=self.args.device)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'hidden_dim':self.args.hidden_dim,
                                   'num_layers':self.args.n_layers,
                                   'output_dim':len(self.args.output_features), 'device':self.args.device}
        elif self.args.model_name == 'TCN':
            self.model = TemporalConvNet(num_inputs=len(self.args.input_features), num_outputs=len(self.args.output_features),
                                         num_channels=self.args.num_channels, kernel_size=self.args.kernel_size,
                                         dropout=self.args.dropout,device=self.args.device)
            self.hyperparameters = {'num_inputs':len(self.args.input_features), 'num_outputs':len(self.args.output_features),
                                         'num_channels':self.args.num_channels, 'kernel_size':self.args.kernel_size,
                                         'dropout':self.args.dropout,'device':self.args.device}
        elif self.args.model_name == 'CNN_TCN':
            self.model = Cnn_TemporalConvNet(num_inputs=len(self.args.input_features), num_outputs=len(self.args.output_features),
                                         num_channels=self.args.num_channels, kernel_size=self.args.kernel_size,
                                         dropout=self.args.dropout,device=self.args.device)
            self.hyperparameters = {'num_inputs':len(self.args.input_features), 'num_outputs':len(self.args.output_features),
                                         'num_channels':self.args.num_channels, 'kernel_size':self.args.kernel_size,
                                         'dropout':self.args.dropout,'device':self.args.device}
        elif self.args.model_name == 'TCN_ekan':
            self.model = TemporalConvNet_ekan(num_inputs=len(self.args.input_features),
                                              num_outputs=len(self.args.output_features),
                                              num_channels=self.args.num_channels, kernel_size=self.args.kernel_size,
                                              dropout=self.args.dropout,device=self.args.device)
            self.hyperparameters = {'num_inputs':len(self.args.input_features),
                                              'num_outputs':len(self.args.output_features),
                                              'num_channels':self.args.num_channels, 'kernel_size':self.args.kernel_size,
                                              'dropout':self.args.dropout,'device':self.args.device}
        elif self.args.model_name == 'Transformer':
            self.model = TimeSeriesTransformer(input_dim=len(self.args.input_features), num_heads=self.args.num_heads,
                                               num_layers=self.args.n_layers, num_outputs=len(self.args.output_features),
                                               hidden_space=self.args.hidden_space, dropout_rate=self.args.dropout)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'num_heads':self.args.num_heads,
                                               'num_layers':self.args.n_layers, 'num_outputs':len(self.args.output_features),
                                               'hidden_space':self.args.hidden_space, 'dropout_rate':self.args.dropout}
        elif self.args.model_name == 'Transformer_ekan':
            self.model = TimeSeriesTransformer_ekan(input_dim=len(self.args.input_features), num_heads=self.args.num_heads,
                                                    num_layers=self.args.n_layers, num_outputs=len(self.args.output_features),
                                                    hidden_space=self.args.hidden_space, dropout_rate=self.args.dropout)
            self.hyperparameters = {'input_dim':len(self.args.input_features), 'num_heads':self.args.num_heads,
                                                    'num_layers':self.args.n_layers, 'num_outputs':len(self.args.output_features),
                                                    'hidden_space':self.args.hidden_space, 'dropout_rate':self.args.dropout}
            
        elif self.args.model_name == 'DenseRMoK':
            self.model = DenseRMoK(hist_len=self.args.window_size-self.args.predict_step_size, pred_len=self.args.predict_step_size, var_num=len(self.args.input_features),
                                   output_dim=len(self.args.output_features), device=self.args.device)
                                   
            self.hyperparameters = {'hist_len':self.args.window_size-self.args.predict_step_size, 'pred_len':self.args.predict_step_size,
                                                    'var_num':len(self.args.input_features), 'output_dim':len(self.args.output_features),
                                                    'device':self.args.device}       
        else:
            logger.info('please choose correct model name')

        logger.info(f'使用 {self.args.model_name} 算法进行训练')

        self.model.to(self.args.device)

        # 设置保存路径
        Fitting_path = f'{self.file_path}/1_train'
        if not os.path.exists(Fitting_path):
            os.makedirs(Fitting_path)
            logger.info(f"训练过程保存路径 '{Fitting_path}' 创建成功。")
        else:
            logger.info(f"训练过程保存路径 '{Fitting_path}' 已存在。")

        model_path = f'{self.file_path}/3_model'
        if not os.path.exists(model_path):
            os.makedirs(model_path)
            logger.info(f"模型保存路径 '{model_path}' 创建成功。")
        else:
            logger.info(f"模型保存路径 '{model_path}' 已存在。")

        optimiser = torch.optim.Adam(self.model.parameters(), lr=0.01)
        # 统计MSE均方误差和R2决定系数
        Train_Loss_hist = np.zeros(self.args.num_epochs)
        # Vali_Loss_hist = np.zeros(self.args.num_epochs)
        Test_Loss_hist = np.zeros(self.args.num_epochs)
        Train_R2_hist = np.zeros(self.args.num_epochs)
        # Vali_R2_hist = np.zeros(self.args.num_epochs)
        Test_R2_hist = np.zeros(self.args.num_epochs)

        # 开始时间统计和结果保存
        start_time = time.time()
        Writer = SummaryWriter(log_dir=os.path.join(Fitting_path, 'logs'))
        criterion = torch.nn.MSELoss()

        # 循环训练
        for t in range(self.args.num_epochs):
            self.model.train()
            train_loss = 0
            train_loss_coal = 0
            train_loss_ele = 0
            y_train_pred = []
            y_train_true = []

            
            for x_batch, y_batch in self.train_loader:
                x_batch, y_batch = x_batch.to(self.args.device), y_batch.to(self.args.device)
                y_train_pre = self.model(x_batch)
                # y_batch = y_batch.unsqueeze(1)
                loss = criterion(y_train_pre, y_batch)

                loss_ele = criterion(y_train_pre[:,:1], y_batch[:,:1])
                loss_coal = criterion(y_train_pre[:,1:2], y_batch[:,1:2])


                y_train_pred.append(y_train_pre.cpu())
                y_train_true.append(y_batch.cpu())


                # 损失计算
                train_loss += loss.item()
                train_loss_ele += loss_ele.item()
                train_loss_coal += loss_coal.item()

                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            # 计算平均损失
            train_loss /= len(self.train_loader)
            train_loss_ele /= len(self.train_loader)
            train_loss_coal /= len(self.train_loader)
            y_train_pred = torch.cat(y_train_pred)
            y_train_true = torch.cat(y_train_true)
            R2 = r2_score(y_train_pred.detach().cpu().numpy(), y_train_true.cpu().numpy())
            self.save_model(self.model,model_name=self.args.model_name,path=model_path)
            # 验证
            # val_loss, val_R2 = self.validate()
            # 测试
            test_loss, test_R2 = self.test(t,Fitting_path)
            if R2 < 0:
                R2 = 0
            # if val_R2 < 0:
                # val_R2 = 0
            if test_R2 < 0:
                test_R2 = 0
            # if (t + 1) % self.args.log_freq == 0:
            #     logger.info(f"-----------------------------")
            #     logger.info(f"----------Epoch: {t + 1}/{self.args.num_epochs}----------")
            #     logger.info(f"Train_Loss: {train_loss:.8f}  Val_Loss: {val_loss:.8f}  Test_Loss: {test_loss:.8f}")
            #     logger.info(f"R2: {R2:.8f}           Test_R2: {test_R2:.8f}     Val_R2: {val_R2:.8f}")
            logger.info(f"-----------------------------")
            logger.info(f"Epoch: {t + 1}/{self.args.num_epochs} Tra_l: {train_loss:.8f}  Tes_l: {test_loss:.8f}  Tra_R2: {R2:.8f}  Tes_R2: {test_R2:.8f}")
            Train_Loss_hist[t] = train_loss
            # Vali_Loss_hist[t] = val_loss
            Test_Loss_hist[t] = test_loss
            Train_R2_hist[t] = R2
            # Vali_R2_hist[t] = val_R2
            Test_R2_hist[t] = test_R2
            df_loss_R2 = pd.DataFrame({f'Epoch': [t+1], 'Train_loss': [train_loss], 'Test_loss': [test_loss], 'Train_R2': [R2], 'Test_R2': [test_R2]})
            file_path = os.path.join(Fitting_path, 'loss_R2.xlsx')
            if not os.path.exists(file_path):
                df_loss_R2.to_excel(file_path, index=False)
            else:
                with pd.ExcelWriter(file_path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                    existing_df = pd.read_excel(file_path)
                    combined_df = pd.concat([existing_df, df_loss_R2], axis=0)
                    combined_df.to_excel(writer, index=False)
            Writer.add_scalars('Loss', {'Train': train_loss, 'Test': test_loss}, t + 1)
            Writer.add_scalars('R^2', {'Train': R2, 'Test': test_R2}, t + 1)

            

        training_time = time.time() - start_time
        logger.info(f"训练时长: {int(training_time)}s")
        self.plot_loss(Train_Loss_hist, Test_Loss_hist, Fitting_path)
        self.plot_r2(Train_R2_hist, Test_R2_hist, Fitting_path)
        
        
    # def validate(self):
    #     self.model.eval()
    #     val_loss = 0
    #     y_val_pred = []
    #     y_val_true = []
    #     criterion = torch.nn.MSELoss()

    #     with torch.no_grad():
    #         for x_batch, y_batch in self.val_loader:
    #             x_batch, y_batch = x_batch.to(self.args.device), y_batch.to(self.args.device)
    #             y_batch_pred = self.model(x_batch)
    #             # y_batch = y_batch.unsqueeze(1)
    #             loss = criterion(y_batch_pred, y_batch)
    #             val_loss += loss.item()
    #             y_val_pred.append(y_batch_pred.cpu())
    #             y_val_true.append(y_batch.cpu())

    #     val_loss /= len(self.val_loader)
    #     y_val_pred = torch.cat(y_val_pred)
    #     y_val_true = torch.cat(y_val_true)

    #     R2 = r2_score(y_val_pred.numpy()[:-1], y_val_true.numpy()[1:])
    #     return val_loss, R2

    def test(self,epoch,Fitting_path=None):
        if Fitting_path is None:
            Fitting_path = f'{self.file_path}/1_train'
        model = self.load_model(self.args.model_name,file_path=f'{self.file_path}/3_model/{self.args.model_name}.pth')
        model.to(self.args.device)
        model.eval()
        # self.model.eval()
        test_loss = 0
        y_test_pred = []
        y_test_true = []
        criterion = torch.nn.MSELoss()

        with torch.no_grad():
            for x_batch, y_batch in self.test_loader:
                x_batch, y_batch = x_batch.to(self.args.device), y_batch.to(self.args.device)
                # y_batch_pred = self.model(x_batch)
                y_batch_pred = model(x_batch)

                # y_batch = y_batch.unsqueeze(1)
                loss = criterion(y_batch_pred, y_batch)
                test_loss += loss.item()
                y_test_pred.append(y_batch_pred.cpu())
                y_test_true.append(y_batch.cpu())

        test_loss /= len(self.test_loader)
        y_test_pred = torch.cat(y_test_pred)
        y_test_true = torch.cat(y_test_true)

        R2 = r2_score(y_test_pred.numpy(), y_test_true.numpy())
        # logger.info(f"Test Loss: {test_loss:.8f}  Test R2: {R2:.8f}")

        if epoch % self.args.log_freq == 0:
            for i in range(len(self.args.output_features)):

                mae, mse, rmse, mape, mspe = metric(y_test_pred.numpy()[:, i], y_test_true.numpy()[:, i])
                # 反归一化
                y_test_pred_inverse_transform = self.target_scaler.inverse_transform(y_test_pred.numpy())[:, i]
                y_test_true_inverse_transform = self.target_scaler.inverse_transform(y_test_true.numpy())[:, i]

                writer = SummaryWriter(log_dir=os.path.join(Fitting_path, 'logs'))
                for step in range(len(y_test_true_inverse_transform)):
                    writer.add_scalars(f'{self.param_index_dict[i]}_{epoch}', {'true':y_test_true_inverse_transform[step], 'pre':y_test_pred_inverse_transform[step]}, step)

                y_test_true_up = y_test_true_inverse_transform * 1.01
                y_test_true_down = y_test_true_inverse_transform * 0.99
                
                # 绘制图形
                file_path = f'{self.file_path}/2_test/{self.param_index_dict[i]}'
                if not os.path.exists(file_path):
                    os.makedirs(file_path)
                
                plt.clf()
                plt.figure(figsize=(12, 8), facecolor='white')

                # 创建第一个子图：绘制真实值与预测值
                ax1 = plt.subplot(2, 1, 1)  # 两行一列，第一个子图
                # 计算 y_test_true_inverse_transform 的最大值和最小值，以及对应的位置
                y_max = max(y_test_true_inverse_transform)
                y_min = min(y_test_true_inverse_transform)
                y_max_index = y_test_true_inverse_transform.argmax()
                y_min_index = y_test_true_inverse_transform.argmin()

                # 动态调整文本的位置：放在最大值或最小值附近，避免曲线重叠
                text_x_position = y_max_index / len(y_test_true_inverse_transform)
                text_y_position = y_max

                # 文本框显示 MAE, MSE, RMSE，使用相对坐标 (0,1) 或基于数据范围动态放置
                metric_text = (f'Epoch {epoch}, \n'
                            f'MAE: {mae:.8f}, \n'
                            f'MSE: {mse:.8f}, \n'
                            f'RMSE: {rmse:.8f}')

                # 动态设置字体大小
                fig = plt.gcf()
                fig_width, fig_height = fig.get_size_inches() * fig.dpi
                font_size = max(10, min(20, fig_width // 100))  # 动态调整字体大小

                # 绘制文本，并确保不遮挡曲线
                ax1.text(text_x_position, text_y_position, metric_text,
                        verticalalignment='bottom',
                        horizontalalignment='left',
                        fontsize=font_size,
                        bbox=dict(facecolor='white', alpha=0.8))

                # 绘制真实值和预测值曲线
                ax1.fill_between(range(0, len(y_test_true_up), 1), y_test_true_up, y_test_true_down, color='#DAE9E4', alpha=0.8)
                ax1.plot(y_test_true_inverse_transform, label='True_Value', linestyle='-', marker='',
                        markerfacecolor='none', markersize=3, color='blue', linewidth=1)
                ax1.plot(y_test_pred_inverse_transform, label='Test_pre', linestyle='-', marker='',
                        markerfacecolor='none', markersize=3, color='red', linewidth=1)

                # 设置标题、坐标轴标签和图例
                ax1.set_title(f'{self.param_index_dict[i]}', fontsize=18, fontproperties=font_prop)
                ax1.set_xlabel('Step')
                ax1.set_ylabel('Value')
                ax1.legend(loc='upper right', bbox_to_anchor=(1, 1), frameon=True)

                # 创建第二个子图：绘制残差图（散点图）
                ax2 = plt.subplot(2, 1, 2)  # 两行一列，第二个子图

                # 计算残差
                residuals = y_test_true_inverse_transform - y_test_pred_inverse_transform

                # 绘制残差散点图
                ax2.scatter(range(len(residuals)), residuals, label='Residual', color='green', s=1)

                # 设置第二个子图的标题、坐标轴标签和图例
                ax2.set_title('Residual', fontsize=18, fontproperties=font_prop)
                ax2.set_xlabel('Step')
                ax2.set_ylabel('Residual')
                ax2.axhline(0, color='black', linestyle='--', linewidth=1)  # 添加水平基准线
                ax2.legend(loc='upper right', bbox_to_anchor=(1, 1), frameon=True)

                # 调整子图之间的间距
                plt.tight_layout()

                # 保存图像
                plt.savefig(os.path.join(file_path, f'{epoch}.png'), dpi=500)
                plt.close()


                logger.info(
                    f"Plot for {self.param_index_dict[i]} saved in {os.path.join(self.file_path, f'{epoch}_{self.param_index_dict[i]}.png')}")

                df_true = pd.DataFrame({f'{self.param_index_dict[i]}_True': y_test_true_inverse_transform})
                df_pre = pd.DataFrame({f'{epoch}_{self.param_index_dict[i]}_Pred': y_test_pred_inverse_transform})
                df_Residual = pd.DataFrame({f'{epoch}_{self.param_index_dict[i]}_Residual': residuals})
                test_result_file_path = os.path.join(f'{self.file_path}/2_test', 'test_result.xlsx')
                if not os.path.exists(test_result_file_path):
                    combined_df = pd.concat([df_true, df_pre, df_Residual], axis=1)
                    combined_df.to_excel(test_result_file_path, index=False)
                else:
                    existing_df = pd.read_excel(test_result_file_path)
                    # 读取existing_df的列名，判断是否有与df_true相同的列名，如果有，则跳过，如果没有，则添加
                    if df_true.columns[0] in existing_df.columns:
                        true_pre = pd.concat([df_pre, df_Residual], axis=1)
                    else:
                        true_pre = pd.concat([df_true, df_pre, df_Residual], axis=1)
                    combined_df = pd.concat([existing_df, true_pre], axis=1)
                    combined_df.to_excel(test_result_file_path, index=False)


        return test_loss, R2

    def plot_loss(self, Train_Loss_hist, Test_Loss_hist, Fitting_path):
        # 将rain_Loss_hist, Vali_Loss_hist, Test_Loss_hist保存至Fitting_path下的loss.csv文件中
        loss_df = pd.DataFrame({'Train_Loss': Train_Loss_hist, 'Test_Loss': Test_Loss_hist})
        loss_df.to_csv(os.path.join(Fitting_path, 'loss.csv'), index=False)
        plt.clf()
        plt.plot(Train_Loss_hist, label='Train_loss', linestyle='-', color='blue', linewidth=2)
        # plt.plot(Vali_Loss_hist, label='Vali_loss', linestyle='-', color='green', linewidth=2)
        plt.plot(Test_Loss_hist, label='Test_loss', linestyle='-', color='red', linewidth=2)
        plt.title('Train Loss', fontsize=18)
        plt.xlabel('Epoch')
        plt.ylabel('Loss Value')
        plt.legend()
        plt.savefig(os.path.join(Fitting_path, 'Loss.png'), dpi=500)
        plt.close()

    def plot_r2(self, Train_R2_hist, Test_R2_hist, Fitting_path):
        # 将Train_R2_hist, Vali_R2_hist, Test_R2_hist保存至Fitting_path下的R2.csv文件中
        R2_df = pd.DataFrame({'Train_R2': Train_R2_hist, 'Test_R2': Test_R2_hist})
        R2_df.to_csv(os.path.join(Fitting_path, 'R2.csv'), index=False)
        plt.clf()
        plt.plot(Train_R2_hist, label='Train_R2', linestyle='-', color='blue', linewidth=2)
        # plt.plot(Vali_R2_hist, label='Vali_R2', linestyle='-', color='green', linewidth=2)
        plt.plot(Test_R2_hist, label='Test_R2', linestyle='-', color='red', linewidth=2)
        plt.title('Validation R2', fontsize=18)
        plt.xlabel('Epoch')
        plt.ylabel('R2_Value')
        plt.legend()
        plt.savefig(os.path.join(Fitting_path, 'R2.png'), dpi=500)
        plt.close()

    def save_model(self, model, model_name, path):
        file_path = os.path.join(path, f'{model_name}.pth')
        checkpoint = {
            'model_state_dict': model.state_dict(),  # 模型权重
            'hyperparameters': self.hyperparameters       # 模型超参数
        }
        torch.save(checkpoint,file_path)
        # logger.info(f'模型{model_name}已保存至{file_path}')

    def load_model(self,model_name,file_path):
        checkpoint = torch.load(file_path,weights_only=True)
        hyperparameters = checkpoint['hyperparameters']
        
        model_class = self.MODEL_CLASSES.get(model_name)
        if model_class is None:
            raise ValueError(f"Model class {model_name} not found.")
    
        # 使用超参数实例化模型
        model = model_class(**hyperparameters)
            
        # 加载模型参数
        model.load_state_dict(checkpoint['model_state_dict'])
        
        model.eval()  # 设置为评估模式
        # logger.info(f"模型从{file_path}加载成功")
        
        return model

    def predict(self, model_name,file_path, data):
        checkpoint = torch.load(file_path,weights_only=True)
        hyperparameters = checkpoint['hyperparameters']
        
        model_class = self.MODEL_CLASSES.get(model_name)
        if model_class is None:
            raise ValueError(f"Model class {model_name} not found.")
    
        # 使用超参数实例化模型
        model = model_class(**hyperparameters)
            
        # 加载模型参数
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.args.device)
        
        model.eval()  # 设置为评估模式
        # logger.info(f"模型从{file_path}加载成功")
        with torch.no_grad():
            y_pre = model(data)
        return y_pre

    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # data
    parser.add_argument('--data', type=str, default='data_in.csv')
    parser.add_argument('--vision', type=bool, default=True)

    # parser.add_argument('--path', type=str, default=f'train_data/')
    # parser.add_argument('--input_features', type=list,
    #                     default=['高温风机电流反馈', '一级筒O2反馈', '一级筒CO反馈', '烟室O2反馈', '烟室CO反馈',
    #                              '烟室NOX反馈', 'C11B出口压力反馈', 'C11A出口压力反馈', '分解炉出口温度2', '窑尾温度',
    #                              '窑电流平均值', '二次风温平均值', '窑头罩负压反馈', '喂料量反馈','吨熟料实物煤耗',
    #                              '窑系统单位电耗'])
    # parser.add_argument('--output_features', type=list, default=['窑系统单位电耗','吨熟料实物煤耗'])
    
    # # # /强化学习回转窑煤-电数据
    # parser.add_argument('--path', type=str, default=f'train_data/强化学习回转窑煤电数据/')  
    # # parser.add_argument('--input_features', type=list,
    # #                     default=['喂料量反馈', '窑头煤反馈', '高温风机频率设定', '高温风机电流反馈', '窑头排风机变频转速反馈', '窑头排风机变频电流反馈', '尾排风机频率设定', '尾排风机变频电流反馈', 
    # #                              '二次风温平均值', '三次风温', '烟室NOX反馈', '烟室CO反馈', '烟室O2反馈', '分解炉出口温度2', '分解炉煤反馈', '分解炉O2', '窑头罩负压反馈', '窑尾负压', 
    # #                              '吨熟料实物煤耗', '窑系统单位电耗'])
    # # # parser.add_argument('--input_features', type=list,
    # # #                 default=['喂料量反馈', '窑头煤反馈', '高温风机频率设定', '高温风机电流反馈', '窑头排风机变频转速反馈', '窑头排风机变频电流反馈', '尾排风机频率设定', '尾排风机变频电流反馈'])
    # # parser.add_argument('--output_features', type=list, default=['二次风温平均值', '三次风温', '烟室NOX反馈', '烟室CO反馈', '烟室O2反馈', '分解炉出口温度2', '分解炉O2', '窑头罩负压反馈', '窑尾负压', 
    # #                              '吨熟料实物煤耗', '窑系统单位电耗'])
    # parser.add_argument('--input_features', type=list,
    #                     default=['喂料量反馈', '窑头煤反馈', '高温风机频率设定', '高温风机电流反馈', '窑头排风机变频转速反馈', '窑头排风机变频电流反馈', '尾排风机频率设定', '尾排风机变频电流反馈', 
    #                                 '二次风温平均值', '三次风温', '烟室NOX反馈', '烟室CO反馈', '烟室O2反馈', '分解炉出口温度2', '分解炉煤反馈', '分解炉O2', '窑头罩负压反馈', '窑尾负压', 
    #                                 '吨熟料实物煤耗', '窑系统单位电耗'])
    # parser.add_argument('--output_features', type=list, default=['窑系统单位电耗', '吨熟料实物煤耗'])
    
        # /强化学习回转窑煤-电数据
    # parser.add_argument('--path', type=str, default=f'train_data/强化学习回转窑煤电数据史鑫论文变量/')  
    # parser.add_argument('--input_features', type=list,
    #                     default=['分解炉煤反馈','窑头煤反馈','窑头排风机变频转速反馈','喂料量反馈','高温风机转速反馈',
    #                              '窑尾温度','窑电流平均值','分解炉出口温度2','二次风温平均值',
    #                              '吨熟料实物煤耗','窑系统单位电耗'])
    # # parser.add_argument('--output_features', type=list, default=['窑尾温度','窑电流平均值','分解炉出口温度2','二次风温平均值','吨熟料实物煤耗','窑系统单位电耗'])
    # parser.add_argument('--output_features', type=list, default=['窑系统单位电耗', '吨熟料实物煤耗'])
    
    
    # # /强化学习回转窑煤耗数据
    # parser.add_argument('--path', type=str, default=f'train_data/强化学习回转窑煤耗数据/')  
    # parser.add_argument('--input_features', type=list,
    #                     default=['喂料量反馈','窑头煤反馈','高温风机转速反馈','窑头排风机变频转速反馈','尾排风机频率设定','尾排风机变频转速设定','高温风机频率设定',
    #                              '二次风温平均值','分解炉出口温度2','窑头罩负压反馈','窑尾负压','四级筒下料温度','四级筒下料温度左','吨熟料实物煤耗'])
    # # parser.add_argument('--output_features', type=list, default=['二次风温平均值','分解炉出口温度2','窑头罩负压反馈','窑尾负压','四级筒下料温度','四级筒下料温度左','吨熟料实物煤耗'])
    # parser.add_argument('--output_features', type=list, default=['吨熟料实物煤耗'])
    
    
    parser.add_argument('--path', type=str, default=f'train_data/窗口均值三友fcao/')
    parser.add_argument('--input_features', type=list,
                        default=['f_cao','高温风机电流反馈','一级筒O2反馈','一级筒CO反馈','烟室O2反馈','烟室CO反馈','烟室NOX反馈','C11B出口压力反馈',
                                 'C11A出口压力反馈','分解炉出口温度2','窑尾温度','窑电流平均值','二次风温平均值','窑头罩负压反馈','吨熟料实物煤耗','窑系统单位电耗',
                                 '喂料量反馈','四级筒下料温度','四级筒下料温度左'])
    parser.add_argument('--output_features', type=list, default=['f_cao'])
    
    # parser.add_argument('--path', type=str, default=f'train_data/窗口均值阳泉fcao/')
    # parser.add_argument('--input_features', type=list,
    #                     default=['f_cao','窑喂料反馈','窑头煤反馈','高温风机反馈','窑头负压反馈',
    #                              '分解炉出口温度反馈','C5下料温度反馈','窑电流反馈','二次风温反馈',
    #                              '烟室温度反馈','烟室NOX反馈','入窑斗提电流2反馈','三次风温均值',
    #                              '分解炉内温度1反馈','篦冷机一室压力反馈','篦冷机二室压力反馈',
    #                              '篦冷机三室压力反馈','篦冷机八室压力反馈','F9风机电流反馈'])
    # parser.add_argument('--output_features', type=list, default=['f_cao'])
    
    parser.add_argument('--window_size', type=int, default=60, help='窗口大小，最小为2，此时预测步长必须是1')
    parser.add_argument('--predict_step_size', type=int, default=1,help='预测步长')
    parser.add_argument('--slid_ave_window_size', type=int, default=3,help='滑动平均窗口大小,煤耗单目标时取1,电耗单目标时取6')
    parser.add_argument('--batch_size', type=int, default=128)
    
    parser.add_argument('--train_test_ratio', type=float, default=0.2)
    parser.add_argument('--random_state', type=int, default=34)
    
    # model
    parser.add_argument('--model_name', type=str, default='TCN',
                        help='selection from LSTM,LSTM_ekan,CNN_LSTM,CNN,TCN_ekan,TCN,CNN_TCN,Transformer,Transformer-ekan,BiLSTM,BiLSTM_ekan,GRU,GRU-kan,DenseRMoK')
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--hidden_dim', type=int, default=96)
    parser.add_argument('--n_layers', type=int, default=1)

    # kan
    parser.add_argument('--grid_size', type=int, default=200, help='grid')
    # TCN
    parser.add_argument('--num_channels', type=list, default=[4,8,4])
    # parser.add_argument('--num_channels', type=list, default=[21, 42, 21])
    # parser.add_argument('--num_channels', type=list, default=[22,44,88,44,22])
    parser.add_argument('--kernel_size', type=int, default=3)

    # transformer
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--hidden_space', type=int, default=32)

    # training
    parser.add_argument('--num_epochs', type=int, default=1000)
    parser.add_argument('--data_num', type=int, default=40000, help='number of data to train')
    parser.add_argument('--seed', type=int, default=1)
    # logger频率
    parser.add_argument('--log_freq', type=int, default=100)
    # optimizer
    parser.add_argument('--lr', type=float, default=1e-4, help='Adam learning rate')


    args = parser.parse_args(args=[])
    args.device = select_least_used_gpu('train')

    model = Train_Test(args)
    model.train()
    model.test(args.num_epochs)
    logger.info('Finished!')

    # tensorboard --logdir ./logs/ --host 0.0.0.0 --port 8013

