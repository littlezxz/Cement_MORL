"""
三率值协同优化
SM是硅酸率，IM是铝氧率，HM是水硬率
"""
# 导入系统库
import numpy as np
# import pandas as pd
import pymongo
import time

from loguru import logger
from threading import Event, Thread
from joblib import load

from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.operators.sampling.lhs import LHS
from pymoo.optimize import minimize
from pymoo.core.problem import Problem

# 导入自定义库
from algorithm_library.utils.Database.MSSQL_library import MSSQL
from widgets.config_read import read_config

from material_information import MaterialInformation

# 配置loguru
logger.add("logs/cement_ratio_logs/cement_ratio_log_{time:YYYY-MM-DD}.log", format="{time} - {level} - {message}", rotation="1 day",
           retention="14 days", level="INFO")


# 从MongoDB中获取熟料的三率值目标值
class MongoDBLibrary4ThreeValue:
    def __init__(self):
        self.client = pymongo.MongoClient("mongodb://localhost:27017/")
        self.db = self.client["three_value"]
        self.collection = self.db["three_value_target"]
        self.collection_range = self.db["three_value_range"]
        # 定义三率值
        self.cement_three_value_list = ["hm", "im", "sm"]

    # 更新三率值目标值
    def update_three_value_target(self, three_value_name, value):
        self.collection.update_one({"three_value_name": three_value_name}, {"$set": {"value": value}}, upsert=True)
        print(f"三率值{three_value_name}目标值更新成功！")

    # 查询三率值目标值
    def get_three_value_target(self):
        three_value_target = {}
        for name in self.cement_three_value_list:
            three_value_target[name] = self.collection.find_one({"three_value_name": name})["value"]
        return three_value_target

    # 更新入窑三率值范围
    def update_three_value_range(self, three_value_name, min_value, max_value):
        self.collection_range.update_one({"three_value_name": three_value_name}, {"$set": {"min_value": min_value, "max_value": max_value}}, upsert=True)
        print(f"三率值{three_value_name}范围更新成功！")

    # 查询三率值范围
    def get_three_value_range(self):
        three_value_range = {}
        for name in self.cement_three_value_list:
            three_value_range[name] = self.collection_range.find_one({"three_value_name": name})
        return three_value_range


# 定义水泥原料配比决策问题
class CementThreeValueProblem(Problem):
    """
    水泥原料配比决策问题
    """

    def __init__(self, n_var: int, n_obj: int, n_constr: int, xl: np.ndarray, xu: np.ndarray, model_dict: dict, target_dict: dict):
        """
        参数说明：
        n_var: 变量的个数
        n_obj: 目标函数的个数
        n_constr: 约束的个数
        n_ieq_constr: 不等式约束的个数
        xl: 变量的下界
        xu: 变量的上界
        model_dict: 存储质量模型的字典
        目标函数为：|predict-target|
        """
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, xl=xl, xu=xu)
        self.model_dict = model_dict
        self.target_dict = target_dict
        self.three_value_list = ["hm", "im", "sm"]

    def _evaluate(self, x, out, *args, **kwargs):
        quality_objection = 0
        i = 0
        for name in self.three_value_list:
            quality_objection += np.abs(self.model_dict[name].predict(x) - self.target_dict[name])
            i += 1

        out["F"] = quality_objection


# 定义水泥原料配比决策类
class CementThreeValue(Thread):
    """
    水泥原料配比决策类
    """

    def __init__(self):
        super(CementThreeValue, self).__init__()
        self.event = Event()  # 用于判断是否需要停止配比决策

        # 读取配置文件
        self.config = read_config("database")
        # Mongodb配置
        self.mongodb_host = self.config["mongo"]["cement_three_value"]["host"]
        self.mongodb_port = self.config["mongo"]["cement_three_value"]["port"]
        self.mongodb_database = self.config["mongo"]["cement_three_value"]["database"]
        self.mongodb_collection = self.config["mongo"]["cement_three_value"]["collection"]

        # 初始化Mongodb数据库，用于存储每次原料配比决策的结果
        self.mongo_client = pymongo.MongoClient(host=self.mongodb_host, port=self.mongodb_port)
        self.mongo_db = self.mongo_client[self.mongodb_database]
        self.mongo_collection = self.mongo_db[self.mongodb_collection]

        # 水泥配比参数MongoDB数据库
        self.three_value_mongo_client = MongoDBLibrary4ThreeValue()

        # 优化求解参数
        self.optimization_interval = 60  # 优化间隔，单位为秒。默认为10分钟

        # 使用DE作为单目标优化算法
        self.optimization_algorithm = DE(
            pop_size=100,
            sampling=LHS(),
            variant="DE/rand/1/bin",
            CR=0.3,
            dither="vector",
            jitter=False
        )
        print(f"使用{self.optimization_algorithm}作为水泥磨配比单目标优化算法！")
        # 优化求解终止条件
        self.termination = ("n_eval", 200)

        # 定义三率值
        self.cement_three_value_list = ["hm", "im", "sm"]
        self.cement_three_value_name_list = ["水硬率", "铝氧率", "硅酸率"]

        # 导入配比模型
        self._load_cement_three_value_model()

        self.sql_server_client = MaterialInformation()

    def __del__(self):
        del self.mongodb_host
        del self.mongodb_port
        del self.mongodb_database
        del self.mongodb_collection
        # del self.three_value_mongo_client

    # 停止优化
    def stop_optimizing(self):
        self.event.set()
        print(f"停止优化决策水泥磨原料配比！！！")
        return

    # 导入配比模型
    def _load_cement_three_value_model(self):
        # 使用字典存储模型
        self.model_dict = {}
        # 根据模型名加载模型
        for model_name in self.cement_three_value_list:
            model = load(f"checkpoints/{model_name}_xgb_model.joblib")
            self.model_dict[model_name] = model
            print(f"Model loaded: {model_name}")

    # 从MongoDB中获取熟料的三率值目标值
    def _get_cement_three_value_target(self):
        # 从MongoDB中获取当前水泥品种的三率值目标值
        self.cement_three_value_target = self.three_value_mongo_client.get_three_value_target()
        print(f"当前水泥品种的三率值目标值为：{self.cement_three_value_target}")

    # 从MongoDB中获取熟料的三率值范围
    def _get_cement_three_value_range(self):
        # 从MongoDB中获取当前水泥品种的三率值范围
        self.cement_three_value_range = self.three_value_mongo_client.get_three_value_range()
        print(f"当前水泥品种的三率值范围为：{self.cement_three_value_range}")

    # 从MongoDB中获取当前水泥品种、使用的原料、对应的价格、上下限、质量指标
    def _get_cement_three_value_info(self):
        # 获取当前水泥品种
        self._get_cement_three_value_target()
        # 获取当前水泥品种的三率值范围
        self._get_cement_three_value_range()

    # 水泥成本配比单目标优化，将成本作为优化目标，约束是成品质量要求
    def cement_cost_optimization(self):
        """
        水泥成本配比单目标优化，将成本作为优化目标，约束是成品质量要求
        :return: 优化结果，同时写入数据库
        """
        # 优化主程序
        logger.info(f"开始三率值决策单目标优化，优化间隔为{self.optimization_interval}秒！")
        # 上下限是每种配料max和min
        x_min_list = []
        x_max_list = []
        for i in self.cement_three_value_list:
            x_min_list.append(self.cement_three_value_range[i]["min_value"])
            x_max_list.append(self.cement_three_value_range[i]["max_value"])
        # 定义优化问题
        problem = CementThreeValueProblem(n_var=3, n_obj=1, n_constr=0, xl=np.array(x_min_list), xu=np.array(x_max_list), model_dict=self.model_dict, target_dict=self.cement_three_value_target)
        # 优化求解
        res = minimize(
            problem,
            self.optimization_algorithm,
            ('n_iter', 50),
            seed=1,
            save_history=True,
            verbose=True
        )
        # 获取优化结果
        logger.info("Best solution found: %s" % res.X)
        logger.info("Function value: %s" % res.F)
        # optimization_logger.info("Constraint violation: %s" % res.CV)
        logger.info("Computation time: %s" % res.exec_time)
        # 保存优化结果到数据库
        # 存入Mongodb
        # 将数据封装成一个字典
        mongo_doc = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "cement_material_ratio": res.X.tolist()
        }
        # 插入到Mongodb
        self.mongo_collection.insert_one(mongo_doc)
        logger.info(f"水泥磨配比写入Mongodb数据库成功！")

        # TODO 将三率值决策写入SQL Server数据库的Tagdatabase中
        result_list = res.X.tolist()
        result_dict = {}
        result_num = 0
        for name in self.cement_three_value_name_list:
            result_dict[name] = result_list[result_num]
            result_num += 1
        self.sql_server_client.write_three_value(result_dict)

        # 删除problem对象，防止内存泄漏
        del problem

    # 优化求解运行时
    def run(self):
        while True:
            time_start_optimization = time.time()
            # 判断是否需要停止优化
            if self.event.is_set():
                logger.info(f"水泥磨配比手动中止决策！！！")
                break

            # 每次优化决策前，获取当前水泥品种、使用的原料、对应的价格、上下限、质量指标等必要信息
            self._get_cement_three_value_info()

            # 执行一次优化求解 TODO 为了满足实际需求，可以多次求解
            self.cement_cost_optimization()

            time_end_optimization = time.time()
            logger.info(f"三率值设定单次优化求解耗时{time_end_optimization - time_start_optimization}秒！")
            time.sleep(self.optimization_interval)


if __name__ == '__main__':
    import os
    os.chdir("D:/xtyh/AlgorithmServer_Sanyou3")
    client = CementThreeValue()
    client.start()
    client.join()
