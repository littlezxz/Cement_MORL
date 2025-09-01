import os
import json

import IPython
from loguru import logger
import numpy as np
import matplotlib
matplotlib.rcParams.update({'font.size': 22})
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tqdm import tqdm
import matplotlib.colors as mcolors
import glob
import sys

def read_returns(save_dir, env_name, algo_name, seeds):
    """
    读取指定环境、算法和种子的回报数据
    :param save_dir: 保存目录
    :param env_name: 环境名称
    :param algo_name: 算法名称
    :param seeds: 随机种子列表
    :return: 所有种子的回报数据列表
    """
    all_returns = []
    for seed in seeds:
        file_name = f"{env_name}_{algo_name}_seed{seed}.npz"
        file_path = os.path.join(save_dir, file_name)
        returns = np.load(file_path)['returns']
        all_returns.append(returns)
    return all_returns

def resample_returns(returns_list, target_length):
    """
    对回报数据进行重采样，使其长度一致
    :param returns_list: 回报数据列表
    :param target_length: 目标长度
    :return: 重采样后的回报数据列表
    """
    resampled_returns = []
    for returns in returns_list:
        indices = np.linspace(0, len(returns)-1, target_length, dtype=int)
        resampled_returns.append(np.array(returns)[indices])
    return resampled_returns

def plot_returns(env_name, algo_names, seeds, save_dir='Returns'):
    """
    绘制回报的均值和标准差曲线
    :param env_name: 环境名称
    :param algo_names: 算法名称列表
    :param seeds: 随机种子列表
    :param save_dir: 保存目录
    """
    plt.figure(figsize=(10, 6))
    logger.info(f"plotting env {env_name}")
    for algo_name in algo_names:
        all_returns = read_returns(save_dir, env_name, algo_name, seeds)

        min_length = min([len(returns) for returns in all_returns])

        resampled_returns = resample_returns(all_returns, min_length)

        returns_mean = np.mean(resampled_returns, axis=0)
        returns_std = np.std(resampled_returns, axis=0)

        x = np.arange(len(returns_mean))
        plt.plot(x, returns_mean, label=algo_name)
        plt.fill_between(x, returns_mean - returns_std, returns_mean + returns_std, alpha=0.2)

    plt.xlabel('Episode')
    plt.ylabel('Return')
    plt.title(f'{env_name} - Mean Return and Standard Deviation')
    plt.legend()
    plt.savefig(os.path.join(save_dir, env_name + '.png'), bbox_inches='tight', dpi=500)

def plot_scatter(env_name, prefix, save_dir, batch_size=1, plot_frequency=1):
    """
    绘制回报的散点图
    :param env_name: 环境名称
    :param prefix: 文件名前缀
    :param save_dir: 保存目录
    :param batch_size: 批量大小，用于计算平均回报
    :param plot_frequency: 绘图频率，控制数据采样间隔
    """
    # 设置保存子目录
    save_sub_dir = save_dir
    logger.info(save_sub_dir)
    
    # 初始化最小值和最大值列表，用于后续计算回报范围
    min_vals, max_vals = [], []
    
    # 遍历所有MORL开头的npz文件，获取回报数据
    for file_path in glob.glob(f'{save_sub_dir}/MORL*.npz'):
        # 加载回报数据
        episode_vec_returns = np.load(file_path)['episode_vec_returns']
        # 记录每个文件的最小值和最大值
        min_vals.append(episode_vec_returns.min(0))
        max_vals.append(episode_vec_returns.max(0))
    
    # 计算所有文件中的最小值和最大值
    min_vals = np.min(min_vals, 0)[:2]  # 只取前两个维度的最小值
    max_vals = np.max(max_vals, 0)[:2]  # 只取前两个维度的最大值
    
    # 加载归一化数据
    import pickle
    with open('normalization_data/data.pickle', 'rb') as file:
        normalization_data = pickle.load(file)
    
    # 计算回报范围
    intervals = max_vals - min_vals
    
    # 如果设置了绘制学习曲线
    if plot_learning_curve:
        # 如果设置了绘制历史数据  训练表现
        if plot_history_data:
            # 遍历所有MORL开头的npz文件
            for file_path in glob.glob(f'{save_sub_dir}/MORL*.npz'):
                # 判断file_path中是否包含\或者\\，如果有，全部替换成/
                file_path = file_path.replace("\\", "/")
                # 解析文件名，获取算法名称和效用函数名称
                name = '/'.join(file_path.split('/')[-1].split('.')[:-1])
                _, _, algo_name, utility_name, *_ = name.split('_')
                utility_name = utility_name[6:]
                
                # 如果文件存在
                if os.path.exists(file_path):
                    # logger.info(file_path)
                    # 加载回报数据
                    # 从file_path剔除save_sub_dir
                    
                    logger.info(f'loading {file_path.replace(save_sub_dir+"/", "")}')
                    episode_vec_returns = np.load(file_path)['episode_vec_returns']
                    logger.info(f'shape:{episode_vec_returns.shape}')
                    logger.info(f'episode_vec_returns:{episode_vec_returns}')
                    
                    # 按指定频率采样数据
                    episode_vec_returns = np.asarray([
                        episode_vec_returns[i] for i in range(0, len(episode_vec_returns), plot_frequency)
                    ])

                    # 计算批量平均值
                    episode_batches = [
                        np.mean(episode_vec_returns[i:i + batch_size], 0) for i in range(0, len(episode_vec_returns), batch_size)
                    ]
                    episode_batches = np.asarray(episode_batches)
                    
                    # 创建图形
                    # fig, ax = plt.subplots(figsize=(10, 6))
                    fig = plt.figure(figsize=(16, 9))
                    ax = fig.add_subplot(111, projection='3d')  # 创建3D坐标轴
                    # 设置颜色映射
                    colors = cm.rainbow(np.linspace(0, 1, len(episode_batches)))
                    
                    x_data = episode_batches[:,0]
                    y_data = episode_batches[:,1]
                    z_data = np.arange(len(episode_batches))
                    
                    # 绘制3D散点图
                    sc = ax.scatter(x_data, y_data, z_data, c=z_data, cmap='rainbow', alpha=0.6)
                    # 设置坐标轴标签
                    ax.set_xlabel('Return 1',fontsize=14,labelpad=15)
                    ax.set_ylabel('Return 2',fontsize=14,labelpad=15)
                    ax.set_zlabel('Episode',fontsize=14,labelpad=15)
                    # 调整坐标轴刻度数值的大小以及刻度值与坐标轴的距离
                    ax.tick_params(axis='x', labelsize=12, pad=10)
                    ax.tick_params(axis='y', labelsize=12, pad=10)  
                    ax.tick_params(axis='z', labelsize=12, pad=10)  
                    
                    # # 如果环境有归一化数据，设置坐标轴范围
                    # if env_name in normalization_data:
                    #     x_min, y_min = normalization_data[env_name]['min'][0][0], normalization_data[env_name]['min'][0][1]
                    #     x_max, y_max = normalization_data[env_name]['max'][0][0], normalization_data[env_name]['max'][0][1]
                        
                    #     # 调整坐标轴范围，使其保持正方形
                    #     if y_max - y_min > x_max - x_min:
                    #         interval = y_max - y_min
                    #         mid = (x_max + x_min) / 2
                    #         x_max = mid + interval / 2
                    #         x_min = mid - interval / 2
                    #     else:
                    #         interval = x_max - x_min
                    #         mid = (y_max + y_min) / 2
                    #         y_max = mid + interval / 2
                    #         y_min = mid - interval / 2
                        
                    #     ax.set_xlim(x_min, x_max)
                    #     ax.set_ylim(y_min, y_max)

                    # 设置标题
                    ax.set_title(f'{env_name} - {algo_name} - {utility_name} - Return Scatter', fontsize=16,loc='center', pad=-100)

                    # 添加颜色条
                    cbar = plt.colorbar(sc, ax=ax,fraction=0.01, pad=0.05)
                    # cbar.set_label('Episode', rotation=270, labelpad=100)
                    cbar.ax.tick_params(axis='y', labelsize=12)
                    
                    # 图片内容适应图片大小
                    plt.tight_layout()
                    # 保存图形
                    plt.savefig(os.path.join(save_sub_dir, f'1_{name}_b{batch_size}_3d.png'), bbox_inches='tight', dpi=500)
                    plt.close()

        
        # 绘制测试回报分布测试表现
        for file_path in glob.glob(f'{save_sub_dir}/test_returns*.npz'):
            plt.clf()
            # 解析文件名，获取策略编号
            file_path = file_path.replace("\\", "/")
            name = file_path.split('/')[-1].split('.')[0].split('_')[-1]
            number = name.split('-')[-1]
            
            # 处理预训练策略的编号
            pretrain_type = name.split('-')[0]
            if pretrain_type == 'pretrain':
                number = int(number) + 3
            else:
                number = int(number)
            # name = f'pretrain-{number}'
            
            # 加载测试回报数据
            episode_vec_returns = np.load(file_path)['test_returns']
            
            # 绘制散点图
            plt.scatter(episode_vec_returns[:, 0], episode_vec_returns[:, 1], alpha=0.6, label=name, s=80)
            plt.xlabel('Return 1', fontsize=14, labelpad=15)
            plt.ylabel('Return 2', fontsize=14, labelpad=15)
            # 设置刻度标签大小和距离
            plt.tick_params(axis='x', labelsize=12, pad=10)
            plt.tick_params(axis='y', labelsize=12, pad=10)
            plt.title(rf'Return Distribution of $\pi {number}$', fontsize=16, loc='center', pad=20)
            
            # 如果是DiverseGoal环境，设置特定的坐标轴范围
            if env_name == 'DiverseGoal':
                plt.xlim(-10, 20)
                plt.ylim(-10, 20)
            
            # 保存图形
            plt.savefig(f'{save_sub_dir}/2_test_returns_{name}.png', dpi=500, bbox_inches='tight')
            print(f'{save_sub_dir}/2_test_returns_{name}.png')
    
    # 如果设置了绘制最终策略
    if plot_final:
        """每个策略测试的回报分布"""
        plt.clf()
        # 获取所有测试回报文件并按名称排序
        paths = sorted(glob.glob(f'{save_sub_dir}/test_returns*.npz'))
        marker = ['o', 'v', '^', 's', 'p', '*', 'D', 'x', '+', '<', '>']   # 设置不同的标记样式
        
        # 绘制每个策略的回报分布
        for i, file_path in enumerate(paths):
            name = file_path.split('/')[-1].split('.')[0].split('_')[-1]
            number = name.split('-')[-1]
            episode_vec_returns = np.load(file_path)['test_returns']
            
            # 计算批量平均值
            episode_batches = [
                np.mean(episode_vec_returns[idx:idx + batch_size], 0) for idx in range(0, len(episode_vec_returns), batch_size)
            ]
            episode_batches = np.asarray(episode_batches)
            
            # 绘制散点图，使用不同的标记样式
            # print(f'episode_batches shape: {episode_batches.shape}')
            plt.scatter(episode_batches[:, 0], episode_batches[:, 1], alpha=0.6, label=f'Policy #{i}', marker=marker[i // 5])
        
        # 设置图形属性
        plt.title('Return Distribution of Final Policies', fontsize=16, loc='center', pad=20)
        # plt.legend(prop={'size': 12})
        plt.xlabel('Return 1', fontsize=14, labelpad=15)
        plt.ylabel('Return 2', fontsize=14, labelpad=15)
        # 设置图例的位置
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
        
        # 保存图形
        plt.savefig(f'{save_sub_dir}/3_test_final_batch_{batch_size}.png', dpi=500, bbox_inches='tight')
        
        
        """每个策略训练的最后500个回合的回报分布"""
        # 绘制非支配策略的回报分布
        plt.clf()
        file_paths = sorted(glob.glob(f'{save_sub_dir}/MORL*.npz'))
        
        # 初始化列表
        sample_returns = []
        sample_returns_old = []
        max_returns = []
        min_returns = []
        
        # 收集每个策略的最后500个回合的回报数据
        for file_path in file_paths:
            file_path = file_path.replace("\\", "/")
            episode_vec_returns = np.load(file_path)['episode_vec_returns']
            max_returns.append(episode_vec_returns[-1000:, :2].max(0))
            min_returns.append(episode_vec_returns[-1000:, :2].min(0))
            # sample_returns_old.append(episode_vec_returns[-1000:, :2])
            # 将episode_vec_returns[-1000:, :2]和file_path保存到sample_returns中
            sample_returns.append((episode_vec_returns[-1000:, :2], file_path.split('/')[-1].split('.')[0]))
        
        # 选择非支配策略
        selected_policies_first_iter = []
        selected_policies = []
        selected_policies_file_name = []
        
        # 使用帕累托支配关系选择策略
        # for i in range(len(max_returns)):
        #     def not_dominate_sample(current, other):
        #         return (current - other).max() >= 0
        #     not_dominated = True
        #     for j in range(len(min_returns)):
        #         if j == i: continue
        #         if not not_dominate_sample(max_returns[i], min_returns[j]):
        #             not_dominated = False
        #             break
        #     if not_dominated or True:
        #         selected_policies_first_iter.append(i)
        
        # average_returns = np.mean(np.array(sample_returns), axis=1)
        
        average_returns = [(np.mean(x[0], axis=0), x[1]) for x in sample_returns]
        # for i in range(len(max_returns)):
        #     is_dominated_flag = False
        #     for j in range(len(max_returns)):
        #         if i != j:
        #             if is_dominated_mean(average_returns[i], average_returns[j]):
        #                 is_dominated_flag = True
        #                 break
        #     if not is_dominated_flag:
        #         selected_policies_first_iter.append(i)
        
        flag_list = []
        for i in range(len(max_returns)):
            is_dominated_flag = False
            for j in range(len(max_returns)):
                if i != j:
                    # if is_dominated_m(max_returns[i], min_returns[i], max_returns[j], min_returns[j]):
                    # if is_dominated_mean(average_returns[i][0], average_returns[j][0]):
                    if is_dominated(average_returns[i][0], max_returns[i], min_returns[i],
                             average_returns[j][0], max_returns[j], min_returns[j]):
                        is_dominated_flag = True
                        break
            if not is_dominated_flag:
                selected_policies_first_iter.append(i)
                selected_policies_file_name.append(sample_returns[i][1])
        
        selected_policies = selected_policies_first_iter
        num_plot_policies = len(selected_policies)
        print('非支配策略分别为:\n' + '\n'.join(selected_policies_file_name))
        print(f'非支配策略数量: {num_plot_policies}')
        
        # 设置颜色映射
        colors = matplotlib.colormaps['gist_rainbow'](np.linspace(0, 1, num_plot_policies))
        
        # 绘制非支配策略的回报分布
        count = 0
        marker = ['o', 'v', '^', 's', 'p', '*', 'D', 'x', '+', '<', '>']
        for i, policy_index in enumerate(selected_policies):
            color = colors[i]
            file_path = file_paths[policy_index]
            name = '/'.join(file_path.split('/')[-1].split('.')[:-1])
            _, _, algo_name, utility_name, *_ = name.split('_')
            utility_name = utility_name[6:]
            
            # 获取最后100个批次的回报数据
            episode_vec_returns = np.load(file_path)['episode_vec_returns']
            final_episode_vec_returns = episode_vec_returns[-100 * batch_size:]
            
            # 计算批量平均值
            episode_batches = [
                np.mean(final_episode_vec_returns[idx:idx + batch_size], 0) for idx in range(0, len(final_episode_vec_returns), batch_size)
            ]
            episode_batches = np.asarray(episode_batches)
            
            # 绘制散点图
            plt.scatter(episode_batches[:, 0], episode_batches[:, 1], alpha=0.6, marker=marker[count // 5], label=f'policy-{i}')
            count += 1
        # 设置刻度值属性
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        # 设置坐标轴标签
        plt.xlabel('Return 1', fontsize=14, labelpad=15)
        plt.ylabel('Return 2', fontsize=14, labelpad=15)
        # 设置图例
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
        # 设置图形属性
        plt.title(f'{env_name}, batch={batch_size}', fontsize=16, loc='center')
        
        # 保存图形
        plt.savefig(os.path.join(save_sub_dir, f'4_{env_name}_final_batch_{batch_size}.png'), dpi=500, bbox_inches='tight')
        plt.clf()
        
# 判断是否为非支配策略
def is_dominated_mean(current, other):
    """
    判断当前策略current是否被策略other支配
    current 和 other 都是形状为 (2,) 的数组，表示每个策略的两个目标的平均回报。
    """
    return (other >= current).all() and (other > current).any()

# 判断是否为非支配策略
def is_dominated_m(current_max, current_min, other_max, other_min):
    """
    判断当前策略是否被其他策略支配
    current_max 和 current_min 是当前策略的最大和最小回报
    other_max 和 other_min 是其他策略的最大和最小回报
    """
    return (other_max >= current_max).all() and (other_min <= current_min).all()

def is_dominated(current_mean, current_max, current_min, other_mean, other_max, other_min):
    """
    判断当前策略是否被其他策略支配
    current_mean, current_max, current_min 是当前策略的均值、最大值和最小值
    other_mean, other_max, other_min 是其他策略的均值、最大值和最小值
    """
    a = (other_mean <= current_mean).all()
    b = (other_max <= current_max).all()
    c = (other_min >= current_min).all()
    d = ((current_mean > other_mean) | (current_max > other_max) | (current_min < other_min)).any()
    return a and b and c and d


if __name__ == '__main__':
    # assert len(sys.argv) >= 2, 'Please run "python plot_utility_returns.py [exp_name]". '
    # global_save_dir = sys.argv[1] 
    global_save_dir = 'dpmorl/20250710_161114.DPMORL.CementKilnEnv.LossNormLamda_0.01'
    # global_save_dir = 'dpmorl/20250513_100234.DPMORL.MountainCar.LossNormLamda_0.01'
    # global_save_dir = '/mnt/data/zxz/0.Logs/decision/' + global_save_dir
    global_save_dir = 'decision/' + global_save_dir
    # global_save_dir = global_save_dir
    plot_history_data = False      # 训练表现
    plot_learning_curve = True
    plot_final = True            # 测试表现
    batch = [1, 10]
    # batch = [1]
    prefix = "DPMORL"
    all_subdir = glob.glob(f'{global_save_dir}/*.npz')
    try:
        env_names = [s.split('/')[7].split('.')[2] for s in all_subdir]
    except:
        env_names = [s.split('/')[2].split('.')[2] for s in all_subdir]
    # 对env_names进行去重
    env_names = list(set(env_names))
    logger.info(f'env_names: {env_names}')
    logger.info(f'len(env_names): {len(env_names)}')

    for env in env_names:
        for batch_size in batch:
            if env == 'DeepSeaTreasure' or env == 'FruitTree':
                plot_frequency = 20
            elif env == 'ResourceGathering':
                plot_frequency = 10
            else:
                plot_frequency = 1
            logger.info(f"Plotting {env}, batch_size={batch_size}")
            plot_scatter(env, prefix, global_save_dir, batch_size=batch_size, plot_frequency=plot_frequency)
