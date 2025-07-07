# from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ea = EventAccumulator("experiments/dpmorl/20250610_151629.DPMORL.CementKilnEnv.LossNormLamda_0.01/PPO_1")
# ea.Reload()

# print("Available tags:")
# print(ea.Tags())
# # 读取 reward 曲线
# scalar_list = ea.Scalars("rollout/ep_rew_mean")
# print(len(scalar_list))
# for scalar in scalar_list:
#     print(f"Step: {scalar.step}, Value: {scalar.value}")

# import pickle
# import os

# import pandas as pd

# # 1. 读取已有数据
# file_path = 'normalization_data/data.pickle'
# data_path = '/mnt/data/zxz/datasets/回转窑decisiondata/data.csv'
# data = pd.read_csv(data_path)

# if os.path.exists(file_path):
#     with open(file_path, 'rb') as f:
#         normalization_data = pickle.load(f)
# else:
#     normalization_data = {}

# # 2. 定义 CementKilnEnv 的最大最小值（请根据你的实际值修改）
# # 从data中读取data[['吨熟料实物煤耗','f_cao']]，获取这两列的最大最小值作为CementKilnEnv的min和max，不保存列名

# datasets = data[['吨熟料实物煤耗','f_cao']]

# # 获取这两列的最大最小值作为CementKilnEnv的min和max，不保存列名
# cement_min = [datasets.to_numpy().min(axis=0)]
# cement_max = [datasets.to_numpy().max(axis=0)]
# # 3. 添加或更新 CementKilnEnv 项
# normalization_data['CementKilnEnv'] = {
#     'min': cement_min,
#     'max': cement_max
# }

# print(normalization_data)
# # 删除 normalization_data 中的 'CementKilnEnv' 项
# normalization_data.pop('CementKilnEnv')
# print('--------------------------------')
# print(normalization_data)
# # 4. 保存回文件
# with open(file_path, 'wb') as f:
#     pickle.dump(normalization_data, f)

# print("CementKilnEnv 的归一化参数已成功添加或更新。")

'''读取qqq文件夹下的所有.pt文件，将文件名按照-分割，取-后的部分按数字大小排序，并按照这个顺序重新命名文件，-前的部分保持不变，-后的部分从0开始按顺序命名'''
import os
import re

# 获取qqq文件夹下的所有.pt文件
file_list = os.listdir('qqq')   
file_list = [file for file in file_list if file.endswith('.pt')]

# 将文件名按照-分割，取-后的部分按数字大小排序
file_list = sorted(file_list, key=lambda x: int(re.search(r'-(\d+)\.pt', x).group(1)))

# 按照这个顺序重新命名文件，-前的部分保持不变，-后的部分从0开始按顺序命名
for i, file in enumerate(file_list):
    os.rename(os.path.join('qqq', file), os.path.join('qqq', f'utility-{i}.pt'))
    
    
   
# import pandas as pd
# import matplotlib.pyplot as plt
# import numpy as np

# # 读取数据
# datasets = pd.read_csv('/mnt/data/zxz/datasets/回转窑decisiondata/data.csv')

# # 将 DateTime 列解析为时间格式
# datasets['DateTime'] = pd.to_datetime(datasets['DateTime'])

# datasets.drop(columns=['DateTime'], inplace=True)
# for i in range(0, datasets.shape[1]):
    
# # 设置图像大小（可选）
# plt.clf()
# plt.figure(figsize=(12, 6))

# # 绘图
# plt.plot(datasets['吨熟料实物煤耗'], label='Coal')

# # 添加标签和标题
# plt.xlabel('Samples')
# plt.ylabel('Coal Consumption (t)')
# plt.title('Coal Consumption')
# plt.legend()
# plt.tight_layout()

# # 保存图像
# plt.savefig('True_coal.png', dpi=800)


# plt.clf()
# plt.figure(figsize=(12, 6))

# # 绘图
# plt.plot(datasets['f_cao'], label='f_cao')

# # 添加标签和标题
# plt.xlabel('Samples')
# plt.ylabel('f_cao (%)')
# plt.title('f_cao')
# plt.legend()
# plt.tight_layout()

# # 保存图像
# plt.savefig('True_f_cao.png', dpi=800)