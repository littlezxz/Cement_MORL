# 优化模块
import pymoo.termination.default

from algorithm_library.models.optimization_model.problem import DoubleProblemWithConstraint
from algorithm_library.utils.Database.MSSQL_library import MSSQL
from algorithm_library.models.get_prediction_model import prediction_model

# 从widgets中导入需要的模块
from widgets.fetch_data import FetchOptimizeData

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.termination import get_termination
from pymoo.optimize import minimize
from pymoo.decomposition.asf import ASF

import datetime
import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import logging
import pandas as pd
import pymssql
import pymongo
# 导入线程相关的包
from threading import Thread
from threading import Event
from logging.handlers import TimedRotatingFileHandler


# logging配置:optimization
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
optimization_logger = logging.getLogger("optimization")
optimization_logger.setLevel(logging.INFO)
# 创建一个 StreamHandler，用于输出到控制台
console_handler_optimization = logging.StreamHandler()
console_handler_optimization.setLevel(logging.DEBUG)
# 创建handler,用于写入日志文件
# fh_optimization = logging.FileHandler(f'logs/optimization_logs/{datetime.datetime.now().date()}.log')
fh_optimization = TimedRotatingFileHandler(f'logs/optimization_logs/optimization_log.log', when='D', interval=1,
                                           backupCount=30)
fh_optimization.suffix = "%Y-%m-%d.log"
fh_optimization.setLevel(logging.INFO)
# 将formatter添加到handler
console_handler_optimization.setFormatter(formatter)
fh_optimization.setFormatter(formatter)
# 将 StreamHandler 添加到 logger 中
# optimization_logger.addHandler(console_handler_optimization)
optimization_logger.addHandler(fh_optimization)


def data_process(data_in, num):
    """
    数据处理
    :param data_in: 原始数据，pd.dataframe
    :param num: 滑动窗口大小
    :return: 处理后的数据，pd.dataframe
    """
    # 将第一列转换为时间格式
    data_in['DateTime'] = pd.to_datetime(data_in['DateTime'])  # 假设时间列名为DateTime
    # 设置时间列为索引
    data_in.set_index('DateTime', inplace=True)
    data_in = data_in.resample('T').mean()[-num:]  # 'T'表示分钟
    data_in.dropna(inplace=True)  # 删除空值
    data_in = data_in.rolling(window="60min", min_periods=1).mean()
    return data_in


# 从pareto前沿面找到最优解的策略
def select_solution(selection_type: int, solution):
    """
    param: selection_type: 选择最优解的策略
    param: solution: 优化求解的结果, pymoo.core.result.Result
    return: list: 决策值列表
    """
    F = solution.F
    X = solution.X
    if selection_type == 0:
        # 偏好第一个目标
        return X[0]
    elif selection_type == 1:
        # 偏好第二个目标
        return X[1]
    elif selection_type == 2:
        # 目标函数值归一化
        fl = F.min(axis=0)
        fu = F.max(axis=0)
        print(f"Scale f1: [{fl[0]}, {fu[0]}]")
        print(f"Scale f2: [{fl[1]}, {fu[1]}]")

        approx_ideal = F.min(axis=0)
        approx_nadir = F.max(axis=0)
        # plt.figure(figsize=(7, 5))
        # plt.scatter(F[:, 0], F[:, 1], s=30, facecolors='none', edgecolors='blue')
        # plt.scatter(approx_ideal[0], approx_ideal[1], facecolors='none', edgecolors='red', marker="*", s=100,
        #             label="Ideal Point (Approx)")
        # plt.scatter(approx_nadir[0], approx_nadir[1], facecolors='none', edgecolors='black', marker="p", s=100,
        #             label="Nadir Point (Approx)")
        # plt.title("Objective Space")
        # plt.legend()
        # plt.show()

        nF = (F - approx_ideal) / (approx_nadir - approx_ideal)

        fl = nF.min(axis=0)
        fu = nF.max(axis=0)
        print(f"Scale f1: [{fl[0]}, {fu[0]}]")
        print(f"Scale f2: [{fl[1]}, {fu[1]}]")

        # plt.figure(figsize=(7, 5))
        # plt.scatter(nF[:, 0], nF[:, 1], s=30, facecolors='none', edgecolors='blue')
        # plt.title("Objective Space")
        # plt.show()

        # 均衡解
        weights = np.array([0.2, 0.8])
        decomp = ASF()
        i = decomp.do(nF, 1 / weights).argmin()
        print("Best regarding ASF: Point \ni = %s\nF = %s" % (i, F[i]))

        plt.figure(figsize=(7, 5))
        plt.scatter(F[:, 0], F[:, 1], s=30, facecolors='none', edgecolors='blue')
        plt.scatter(F[i, 0], F[i, 1], marker="x", color="red", s=200)
        plt.title("Objective Space")
        plt.show()
        return X[i]


class SolutionForMulti(Thread):
    """
    双目标优化求解模型
    """

    def __init__(self, optimization_project_name: str):
        super(SolutionForMulti, self).__init__()
        self.event = Event()  # 用于判断是否需要停止优化
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 优化求解相关名称设定
        self.optimization_project_name = optimization_project_name

        self.optimization_variable_name_list = []  # 优化用到的变量名称列表

        # SQL server 连接参数
        self.user_mssql = 'sa'  # 数据库用户名
        self.password_mssql = 'ysdxdckj@666'  # 数据库密码
        self.optimization_database = "控制器数据库"
        self.control_user = '172.30.46.115'
        self.write_data_mssql = MSSQL(self.control_user, self.user_mssql, self.password_mssql,
                                      self.optimization_database)

        # MongoDB 连接参数
        self.mongo_client = pymongo.MongoClient("mongodb://localhost:27017/")
        self.mongo_db = self.mongo_client["optimization_results"]
        self.mongo_collection = self.mongo_db[self.optimization_project_name]

        # 优化模块参数
        # 根据获取到的项目名在数据库中获取到对应的输入数据和参数，包括优化模型变量的上下限、优化模型参数、预测模型样本列表、预测模型列表、预测模型的输入输出变量名列表
        self.optimization_data_client = FetchOptimizeData()
        self.optimization_constraint_table, self.optimization_arguments_dict, self.prediction_model_table_list, \
            self.prediction_model_list, self.input_name_list = \
            self.optimization_data_client.get_optimization_data(self.optimization_project_name)

        self.optimization_variable_name_list = self.optimization_constraint_table.iloc[:, 0].tolist()
        # self.function_type = self.optimization_arguments_dict["function_type"]

        # 优化模型的特殊相关变量
        # 优化时读取输入变量的视图
        self.history_data_table_list = []
        for i in self.prediction_model_table_list:
            history_table = i.split("_")[0] + "_in"
            self.history_data_table_list.append(history_table)

        self.decision_length = self.optimization_arguments_dict["decision_length"]
        self.function_type = self.optimization_arguments_dict["optimization_function_type"]
        self.function_parameter = self.optimization_arguments_dict["function_parameter"]

        # 预测模型相关变量
        self.model_name_list = []
        self.prediction_model_parameter_list = []
        self.model_list = []  # 根据模型参数列表实例化的训练好的模型列表

        self.x_length = []  # 存储输入长度的列表,从预测模型的字典中获取
        self.predict_length = []  # 存储预测长度的列表,从预测模型的字典中获取

        self._get_model_data()

        # 优化求解的问题设定
        self.xl = self.optimization_constraint_table.iloc[:, 1].tolist()
        self.xu = self.optimization_constraint_table.iloc[:, 2].tolist()
        # # TODO 由于数据库缺陷，暂时写死上下限
        # self.xl = [-1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0, -1000.0]
        # self.xu = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
        # self.optimization_variable_name_list = self.input_name_list[0]
        # 实例化优化问题
        self.problem = None
        # self.problem = MyProblem()
        self.algorithm = NSGA2(
            pop_size=self.optimization_arguments_dict["population_count"],
            n_offsprings=self.optimization_arguments_dict["population_count"],
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(prob=0.1, eta=20),
            eliminate_duplicates=True
        )

    # 停止优化
    def stop_optimizing(self):
        self.event.set()
        print(f"项目{self.optimization_project_name}中止优化决策！！！")
        return

    # 预测模型参数设定与模型实例化
    def _get_model_data(self):
        # 模型参数列表
        for i in self.prediction_model_list:
            algo_parameter = self.optimization_data_client.get_model_parameter(i)
            self.prediction_model_parameter_list.append(algo_parameter)
            self.x_length.append(algo_parameter["x_length"])
            self.predict_length.append(algo_parameter["pred_len"])

        # 根据读取到的模型名和参数实例化预测模型
        for i in range(len(self.prediction_model_list)):
            model_name = self.prediction_model_table_list[i] + "_" + self.prediction_model_list[i]
            self.model_name_list.append(model_name)
            algo_name = self.optimization_data_client.get_algo_name(self.prediction_model_list[i])
            model = prediction_model(algo_name)(self.prediction_model_parameter_list[i])
            model.load_state_dict(torch.load(f"checkpoints/{model_name}/checkpoint.pth", map_location=self.device))
            self.model_list.append(model)

    def query_history_data_by_name(self, table_name, time_query):
        """
        根据时间和名称查询历史数据
        :param table_name: 表名
        :param time_query: 查询时间
        :return: 查询结果
        """
        # SQL server 连接参数
        connection = pymssql.connect(host=self.control_user, user=self.user_mssql, password=self.password_mssql,
                                     database=self.optimization_database)
        cursor = connection.cursor()
        # 从视图中查询给定长度的数据
        time_query = time_query * 6  # 默认的查询时间为分钟，1min控制器数据库中有6个数，查询的时候需要转换一下
        sql_sentence = f"SELECT Top {time_query} * FROM {table_name} " \
                       f"WHERE (DateTime BETWEEN SUBSTRING(CONVERT(varchar, DATEADD(hour, - 2, GETDATE()), 120), 1, 16) AND " \
                       f"SUBSTRING(CONVERT(varchar, DATEADD(hour, +1, GETDATE()), 120), 1, 16))" \
                       f"ORDER BY DateTime DESC"
        cursor.execute(sql_sentence)
        sql_data_results = cursor.fetchall()
        sql_data_results = pd.DataFrame(sql_data_results)

        # 查询输入数据的列名
        sql_input_name = f"SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='{table_name}'"
        # 查询列名并将列名赋给输入输出数据
        cursor.execute(sql_input_name)
        column_in_str = cursor.fetchall()
        input_name_list = [i[0] for i in column_in_str]
        sql_data_results.columns = input_name_list

        # 计算分钟均值和平滑滤波
        sql_data_results = data_process(sql_data_results, int(time_query / 6))
        # sql_data_results.drop(['DateTime'], axis=1, inplace=True)

        cursor.close()
        connection.close()
        return sql_data_results

    # 优化求解
    def run(self):
        while True:
            time_start_optimization = time.time()
            # 判断是否需要停止优化
            if self.event.is_set():
                # 在此添加退出前要做的工作，如保存文件等
                optimization_logger.info(f"项目{self.optimization_project_name}手动中止决策！！！")
                break

            # 优化求解主程序
            # 终止条件
            # termination = get_termination("n_gen", self.optimization_arguments_dict["generation"])

            termination = pymoo.termination.default.DefaultMultiObjectiveTermination(
                xtol=1e-8,
                cvtol=1e-6,
                ftol=0.0025,
                period=10,
                n_max_gen=self.optimization_arguments_dict["generation"],
                n_max_evals=10000
            )

            history_length = []  # 优化求解时从数据库中取出的历史数据的长度
            for i in range(len(self.x_length)):
                history_length.append(self.x_length[i] - self.decision_length)

            history_data = []
            for i in range(len(self.model_name_list)):
                history_data.append(self.query_history_data_by_name(self.history_data_table_list[i], history_length[i]))

            # 实例化优化问题
            problem = DoubleProblemWithConstraint(self.function_parameter,
                                                  n_var=self.optimization_arguments_dict["variable_count"],
                                                  n_obj=self.optimization_arguments_dict["object_count"],
                                                  n_constr=0, xl=np.array(self.xl), xu=np.array(self.xu),
                                                  model_name_list=self.model_name_list, model_list=self.model_list,
                                                  x_length=self.x_length, decision_length=self.decision_length,
                                                  history_data_table_list=self.history_data_table_list,
                                                  name_list=self.optimization_variable_name_list,
                                                  input_name_list=self.input_name_list,
                                                  function_type=self.function_type, history_data=history_data)

            res = minimize(
                problem,
                self.algorithm,
                termination,
                seed=1,
                save_history=True,
                verbose=True
            )

            # 获取优化结果
            print("Best solution found: %s" % res.X)
            print("Function value: %s" % res.F)
            print("Constraint violation: %s" % res.CV)
            print("Computation time: %s" % res.exec_time)

            # 画图
            # fig, ax = plt.subplots()
            # ax.scatter(res.F[:, 0], res.F[:, 1], s=30, facecolors='none', edgecolors='r')
            # plt.show()

            # 从pareto前沿中选择最优解
            print("从pareto前沿中选择最优解")
            best_solution = select_solution(2, res)
            print("Best solution found: %s" % best_solution)
            # 将求解结果写入数据库
            print("将求解结果写入数据库")
            # 写入SQL server数据库中供前台读取
            self.write_data_mssql.write_decision_value(self.optimization_project_name,
                                                       self.optimization_variable_name_list,
                                                       best_solution.tolist(), "均衡")
            optimization_logger.info(f"优化项目{self.optimization_project_name}写入SQL server数据库成功！")
            # 写入MongoDB数据库中供后台读取
            # 将数据封装成一个字典
            mongo_doc = {
                "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            }
            for item, value in zip(self.optimization_variable_name_list, best_solution.tolist()):
                mongo_doc[item] = value
            # 插入到Mongodb
            self.mongo_collection.insert_one(mongo_doc)
            optimization_logger.info(f"优化项目{self.optimization_project_name}写入Mongodb数据库成功！")
            # 写入logging
            optimization_logger.info(f"项目@@{self.optimization_project_name}@@本次优化决策结果：")
            for item, value in zip(self.optimization_variable_name_list, best_solution.tolist()):
                optimization_logger.info(f'---------------{item}: {value}---------------')

            # 删除problem对象，防止内存泄漏
            del problem
            time_end_optimization = time.time()
            optimization_logger.info(f"项目@@{self.optimization_project_name}@@本次优化决策用时：" +
                                     str(time_end_optimization - time_start_optimization) + "s")

            # 创建供前台读取的视图
            # 先判断视图是否存在，若不存在则创建，否则pass
            view_name = self.optimization_project_name + "均衡决策"
            if self.write_data_mssql.judge_exist(view_name):
                pass
            else:
                optimization_logger.info(f"------{view_name}视图不存在，创建视图！------")
                view_sql = f"""
                                CREATE VIEW {view_name} AS 
                                SELECT
                                  d.DateTime,
                                  d.variable_name,
                                  t1.TagVal AS 反馈值,
                                  COALESCE(t2.TagVal, 0) AS 当前决策值,
                                  d.decision_value AS 建议决策值
                                FROM decision d
                                LEFT JOIN TagDatabase t1
                                  ON d.variable_name = t1.TagName
                                LEFT JOIN TagDatabase t2
                                  ON d.variable_name + '设定' = t2.TagName
                                WHERE d.optimization_project_name = '{self.optimization_project_name}'
                                  AND d.optimization_type = '均衡'
                            """
                try:
                    self.write_data_mssql.cursor.execute(view_sql)
                    self.write_data_mssql.connect.commit()
                    optimization_logger.info(f"项目{self.optimization_project_name}创建视图成功！")
                except Exception as e:
                    optimization_logger.error(f"项目{self.optimization_project_name}创建视图失败，原因是{e}！")

            time.sleep(600)


if __name__ == '__main__':
    import os

    os.chdir("C:/Users/lyh/Documents/GitHub/DecisionPro_alter")
    # optimization_client = SolutionForMulti(optimization_project_name='水泥磨')
    # optimization_client = SolutionForMulti(optimization_project_name='水泥A磨均衡决策')
    optimization_client = SolutionForMulti(optimization_project_name='水泥A')
    optimization_client.start()
    optimization_client.join()
