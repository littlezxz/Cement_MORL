import pandas as pd
import numpy as np
from loguru import logger


def load_data(filename):
    data_in = pd.read_csv(f"datasets/{filename}/data_in.csv")
    data_out = pd.read_csv(f"datasets/{filename}/data_out.csv")
    data_in = data_in
    data_out = data_out
    # window_size = window_size

    try:
        limits = {

            # # 煤电同步预测数据处理

            # '吨熟料实物煤耗': (100, 150),
            # '窑系统单位电耗': (25, 35),
            # '喂料量反馈': (10, 500),
            # '分解炉出口温度2': (750, 950),
            # '二次风温平均值': (900, 1200),
            # '窑尾温度': (800, 1200),
            # '烟室O2反馈': (-0.1, 2)

            # # 细节变量
            # # 游离钙 预测数据处理
            # '窑头煤反馈': (0, 14),
            # '窑尾温度平均值': (800, 1200),
            # 'C11B出口压力反馈': (-5000, 0),
            # 'C11A出口压力反馈': (-5000, 0),
            # '一级筒CO反馈': (0, 3300),
            # '分解炉出口温度2': (700, 1400),
            # '高温风机电流反馈': (0, 400),
            # '窑尾温度': (500, 1300),
            # '窑头罩负压反馈': (-1000, 0),
            # '烟室O2反馈': (0, 22),
            # '窑电流平均值': (0, 1200),
            # '吨熟料实物煤耗': (90, 160),
            # '烟室NOX平均值': (0, 1400),
            # '窑头排风机变频转速反馈': (0, 700),
            # '喂料量反馈': (10, 500),
            # '二次风温平均值': (800, 1200),
            # '窑系统单位电耗': (0, 350),
            # '分解炉煤反馈': (0, 30),
            
        }
        # 遍历需要剔除异常值的列并根据上下限剔除异常值
        for column, (lower_limit, upper_limit) in limits.items():
            if column in data_out.columns:
                data_out.loc[(data_out[column] <= lower_limit) | (data_out[column] >= upper_limit), column] = np.nan
                data_in.loc[(data_in[column] <= lower_limit) | (data_in[column] >= upper_limit), column] = np.nan

        # 删除包含NaN值的行
        data_out.dropna(inplace=True)
        data_in.dropna(inplace=True)
        logger.info(f"已知目标范围，去除异常值成功！")
    except Exception as e:
        logger.error(f"已知目标范围，去除异常值失败，原因：{e}！")

    # logger.info(f"对输入数据进行均值滤波和滑动滤波,滑动滤波长度为{window_size}！")
    # 如果data_in和data_out数量级一致，则data_out也做相同的处理
    # if 0.1 < len(data_in) / len(data_out) < 10:
    #     # data_out['DateTime'] = pd.to_datetime(data_out['DateTime'])
    #     data_out['DateTime'] = pd.to_datetime(data_out['DateTime'], format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
    #     # 删除包含无效日期时间的行
    #     # data_out = data_out.dropna(subset=['DateTime'])
    #     data_out.set_index('DateTime', inplace=True)
    #     # data_out = data_out.resample('T').mean()
    #     data_out.dropna(inplace=True)
    #     # data_out = data_out.rolling(window=window_size, min_periods=1).mean()

    # 将第一列转换为时间格式
    data_in['DateTime'] = pd.to_datetime(data_in['DateTime'])  # 假设时间列名为DateTime
    # 设置时间列为索引
    data_in.set_index('DateTime', inplace=True)
    # 分钟均值，如果进行分钟均值，则x_length=60，否则x_length=360
    # x_length = 60
    # data_in = data_in.resample('T').mean()  # 'T'表示分钟
    x_length = 360
    data_in.dropna(inplace=True)  # 删除空值
    # 滑动平均
    # data_in = data_in.rolling(window=6, min_periods=1).mean()
    data_in.reset_index(inplace=True)

    if "tagTime" in data_out.columns:
        print("输出数据中包含TagTime列，输出是从质检表里取的数据，使用match_data_quality方法匹配数据！")
        # data_in, data_out = match_data_quality(data_in, data_out, "1 hour", x_length=x_length)
        data_in, data_out = match_data(data_in, data_out, "1 hour", x_length=x_length)
    else:
        print("输出数据中不包含TagTime列，输出是从控制表里取的数据，使用match_data_control方法匹配数据！")
        data_in, data_out = match_data_control(data_in, data_out)

    # 匹配完成后删除DateTime和TagTime列
    # data_in = delete_time(data_in)
    # data_out = delete_time(data_out)
    
    # for column in data_in.columns:
    #     mask = (data_in[column] == data_in[column].shift()).astype(int)
    #     groups = mask.cumsum()
    #     group_sizes = mask.groupby(groups).transform('size')
    #     to_delete = group_sizes >= 10
    #     data_in = data_in[~to_delete]

    return data_in, data_out

def match_data(control_data: pd.DataFrame, quality_data: pd.DataFrame, match_type: str, x_length):
    """
    根据时间戳匹配控制器数据和质检数据
    选择控制器特定时间范围内的数据，计算均值后与质量数据匹配
    """
    data1 = control_data
    data2 = quality_data

    # 1. 转换 data1 的 DateTime 列
    data1['Timestamp_d1'] = pd.to_datetime(data1['DateTime'])

    # 2. 转换 data2 的 tagTime 列
    data2["tagTime"] = pd.to_datetime(
        data2["tagTime"].astype(str),
        format="%Y%m%d%H",
        errors='coerce'
    )
    data2["Timestamp_d2_end"] = pd.to_datetime(data2['tagTime'], format='%Y%m%d%H')

    # 定义区间的开始时间 (即 data2 时间点的前一个小时)
    data2['Timestamp_d2_start'] = data2['Timestamp_d2_end'] - pd.Timedelta(hours=1)

    # 3. 定义一个函数来为 data2 的每一行计算 data1 中筛选出的数值列的均值
    def calculate_previous_hour_mean(row_data2, df1):
        """
        计算 df1 中，在 row_data2 定义的时间区间内的所有数值列的均值。
        时间区间是 (row_data2['Timestamp_d2_start'], row_data2['Timestamp_d2_end']]
        返回一个包含所有数值列均值的 Series。
        """
        start_time = row_data2['Timestamp_d2_start']
        end_time = row_data2['Timestamp_d2_end']

        # 筛选 data1 中符合时间区间的数据
        # 注意：区间是 (start_time, end_time]
        mask = (df1['Timestamp_d1'] > start_time) & (df1['Timestamp_d1'] <= end_time)
        relevant_data1 = df1.loc[mask]

        if not relevant_data1.empty:
            # 选择数值列并计算均值
            numeric_cols = relevant_data1.select_dtypes(include=np.number)
            return numeric_cols.mean()  # 按列计算均值
        else:
            # 如果没有数据，则返回一个空的 Series
            return pd.Series()

    # 应用函数到 data2 的每一行
    aggregated_means = data2.apply(
        lambda row: calculate_previous_hour_mean(row, data1),
        axis=1
    )

    # 将计算得到的均值合并回 data2
    # data2 = pd.concat([data2, aggregated_means.add_prefix('Mean_PrevHour_')], axis=1)
    data2 = pd.concat([data2, aggregated_means], axis=1)
    # 将data2的空值整行删除
    data2.dropna(inplace=True)
    # 删除data2中的Timestamp_d2_start和Timestamp_d2_end列
    data2.drop(['Timestamp_d2_start', 'Timestamp_d2_end'], axis=1, inplace=True)
    # 将列名tagTime改为DateTime
    data2.rename(columns={'tagTime': 'DateTime'}, inplace=True)
    data2.sort_values(by='DateTime', inplace=True)
    

    print("--- Data1 with Timestamps ---")
    print(data1)
    print("\n--- Data2 with Interval Timestamps and Aggregated Means ---")
    print(data2)

    return data1, data2


def match_data_quality(control_data: pd.DataFrame, quality_data: pd.DataFrame, match_type: str, x_length):
    """
    匹配控制器数据库和质检表的数据
    :param control_data: 控制器数据库的数据，pd.DataFrame
    :param quality_data: 质检表的数据，pd.DataFrame
    :param match_type: 匹配类型，根据匹配类型选择时间匹配的长度，可选项有：'1 hour','2 hours'
    :param x_length: 匹配数据的长度
    :return: 匹配好的输入数据和输出数据，pd.DataFrame、pd.DataFrame
    """
       
    # 第0步，获取输入输出数据的列名
    name_list1 = control_data.columns.values.tolist()
    name_list2 = quality_data.columns.values.tolist()

    # 第1步，数据预处理，处理空值、零值和重复值
    to_nan_list = [np.nan, None, "null", ""]
    
    # 控制器数据处理
    control_data = control_data.fillna(0)
    control_data.replace(to_nan_list, np.nan, inplace=True)
    control_data.dropna(axis=0, how='any', inplace=True)
    # print(control_data)

    # 查询质检表的数据
    quality_data = quality_data.fillna(0)
    quality_data.replace(to_nan_list, np.nan, regex=True, inplace=True)
    quality_data.dropna(axis=0, how='any', inplace=True)
    # print(quality_data)

    # 第2步，数据类型转换
    control_data.reset_index(inplace=True)
    
    control_data['DateTime'] = pd.to_datetime(control_data['DateTime'])
    
    control_data['Date'] = control_data['DateTime'].dt.date
    control_data['Hour'] = control_data['DateTime'].dt.hour
    grouped = control_data.groupby(['Date', 'Hour']).size().reset_index(name='counts')
    filtered = grouped[grouped['counts'] == x_length]
    filtered_data = control_data.merge(filtered[['Date', 'Hour']], on=['Date', 'Hour'])
    control_data = filtered_data

    # 提取在时间范围内的所有行并将其添加到 combined_result 中
    input_data_matched = pd.DataFrame()  # input的拼接结果
    output_data_matched = pd.DataFrame()  # output的拼接结果

    time_format1 = "%Y%m%d%H%M%S"
    time_format2 = "%Y%m%d%H"
    control_data["DateTime"] = pd.to_datetime(control_data["DateTime"], format=time_format1)

    # 先将quality_data中的tagTime列转换为int类型，然后再转换为datetime类型
    try:
        quality_data["tagTime"] = quality_data["tagTime"].astype(int) - 1
    except ValueError as e:
        print(f"Error converting tagTime to int: {e}")
        
    # 使用 errors='coerce' 处理无法转换的值
    quality_data["tagTime"] = pd.to_datetime(
        quality_data["tagTime"].astype(str),
        format=time_format2,
        errors='coerce'
    )
    quality_data["tagTime"] = pd.to_datetime(quality_data['tagTime'], format='%Y/%m/%d %H:%M')

    # 提取 tagTime 前若干个小时的时间
    time_delta = pd.to_timedelta(match_type)

    # 将每一个TagTime和DateTime时间戳进行匹配
    for i in range(len(quality_data)):
        # 提取quality_data中的tagTime和质量指标
        data = quality_data.iloc[i, :]
        tagTime = data["tagTime"]
        quality_value = data.iloc[-1]

        start_time = tagTime
        end_time = tagTime + time_delta
        # 提取时间段内的质量指标
        mask = (control_data["DateTime"] >= start_time) & (control_data["DateTime"] < end_time)
        # print("mask=",mask)
        controller_data_match = control_data.loc[mask]

        # 判断匹配的数据量是否符合要求
        if len(controller_data_match) != x_length:
            continue

        input_data_matched = pd.concat([input_data_matched, controller_data_match], ignore_index=True)
        data = pd.DataFrame([data.to_dict()])  # 将data从series转换为dataframe
        output_data_matched = pd.concat([output_data_matched, data], axis=0, ignore_index=True)

    # 打印输入样本表
    print("Input Sample Table is：")
    print(input_data_matched.shape)
    # 打印输出样本表
    print("Output Sample Table is：")
    print(output_data_matched.shape)

    return input_data_matched, output_data_matched


def match_data_control(data_input, data_output):
    """
    匹配控制器数据库的数据.由于时间上的问题，导出的视图多个变量和单个变量的数量不一致，需要重新匹配数据
    param data_input: 输入数据，pd.DataFrame
    param data_output: 输出数据，pd.DataFrame
    return: 匹配好的输入数据和输出数据，pd.DataFrame、pd.DataFrame
    通常输入的行数会少于输出的行数
    根据DateTime匹配数据
    """
    # 第0步，获取输入输出数据的列名
    data_input.reset_index(inplace=True)
    data_output.reset_index(inplace=True)
    name_list1 = data_input.columns.values.tolist()
    name_list2 = data_output.columns.values.tolist()

    # 第1步，数据预处理，处理空值、零值和重复值
    to_nan_list = [np.nan, None, "null", ""]
    # 输入数据处理
    data_input = data_input.fillna(0)
    data_input.replace(to_nan_list, np.nan, inplace=True)
    data_input.dropna(axis=0, how='any', inplace=True)
    # print(data_input)

    # 输出数据处理
    data_output = data_output.fillna(0)
    data_output.replace(to_nan_list, np.nan, regex=True, inplace=True)
    data_output.dropna(axis=0, how='any', inplace=True)
    # print(data_output)

    data_input = data_input[data_input['DateTime'].isin(data_output['DateTime'])]
    data_output = data_output[data_output['DateTime'].isin(data_input['DateTime'])]

    return data_input, data_output



if __name__ == '__main__':
    # filename = '回转窑decisiondata'
    # data_in, data_out = load_data(filename=filename)
    # data_out.to_csv(f'datasets/{filename}/data.csv', index=False)
    
    filename = '阳泉回转窑联合训练fcao样本'
    data_in, data_out = load_data(filename=filename)
    data_out.to_csv(f'datasets/{filename}/data.csv', index=False)