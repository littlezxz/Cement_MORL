"""
根据水泥原料的价格优化配比，约束是成品质量要求
"""
# 导入系统库
import datetime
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
from algorithm_library.utils.Database.MSSQL_library import MSSQL, MSSQLWeb
from widgets.config_read import read_config
from algorithm_library.models.optimization_model.material_information import MaterialInformation

# 配置loguru
logger.add("logs/cement_ratio_logs/cement_ratio_log_{time:YYYY-MM-DD}.log", format="{time} - {level} - {message}", rotation="1 day",
           retention="14 days", level="INFO")


# 计算一致性指标
def calculate_consistency(origin_ratio: float, optimization_ratio: float) -> float:
    if origin_ratio == 0:
        consistency_index = 0
    else:
        if abs(optimization_ratio - origin_ratio) / origin_ratio > 1:
            consistency_index = 0
        else:
            consistency_index = 1 - abs(optimization_ratio - origin_ratio) / origin_ratio
    return consistency_index


# 用于水泥磨配比的MongoDB数据库library
class MongoDBLibrary4Material:
    """
    MongoDB数据库操作类
    每一个document包含material、price、limit、flag字段
    material: 原料名称
    price: 原料价格
    limit: 原料配比上下限
    flag: 原料是否可用
    """

    def __init__(self):
        self.client = pymongo.MongoClient("mongodb://localhost:27017/")
        self.db = self.client["material"]
        self.collection = self.db["material_information"]
        self.collection_price = self.db["material_price"]

    def __del__(self):
        self.client.close()

    # 写入当前生产水泥品种的所有信息
    def write_material_info(self, cement_information: dict) -> None:
        cement_variety = cement_information["cement_variety"]
        material_info = cement_information["material_info"]
        quality_info = cement_information["quality_info"]
        self.collection.insert_one(
            {"cement_variety": cement_variety,
             "material_info": {
                 "老库熟料": {
                     "range": {
                         "min": material_info["老库熟料"]["range"]["min"],
                         "max": material_info["老库熟料"]["range"]["max"]
                     },
                     "flag": material_info["老库熟料"]["flag"]
                 },
                 "新库熟料": {
                     "range": {
                         "min": material_info["新库熟料"]["range"]["min"],
                         "max": material_info["新库熟料"]["range"]["max"]
                     },
                     "flag": material_info["新库熟料"]["flag"]
                 },
                 "碱石": {
                     "range": {
                         "min": material_info["碱石"]["range"]["min"],
                         "max": material_info["碱石"]["range"]["max"]
                     },
                     "flag": material_info["碱石"]["flag"]
                 },
                 "炉渣": {
                     "range": {
                         "min": material_info["炉渣"]["range"]["min"],
                         "max": material_info["炉渣"]["range"]["max"]
                     },
                     "flag": material_info["炉渣"]["flag"]
                 },
                 "矿渣": {
                     "range": {
                         "min": material_info["矿渣"]["range"]["min"],
                         "max": material_info["矿渣"]["range"]["max"]
                     },
                     "flag": material_info["矿渣"]["flag"]
                 },
                 "电厂石膏": {
                     "range": {
                         "min": material_info["电厂石膏"]["range"]["min"],
                         "max": material_info["电厂石膏"]["range"]["max"]
                     },
                     "flag": material_info["电厂石膏"]["flag"]
                 },
                 "矿渣粉": {
                     "range": {
                         "min": material_info["矿渣粉"]["range"]["min"],
                         "max": material_info["矿渣粉"]["range"]["max"]
                     },
                     "flag": material_info["矿渣粉"]["flag"]
                 }
             },
             "quality_info": {
                 "CaO": {
                     "min": quality_info["CaO"]["min"],
                     "max": quality_info["CaO"]["max"]
                 },
                 "MgO": {
                     "min": quality_info["MgO"]["min"],
                     "max": quality_info["MgO"]["max"]
                 },
                 "SO3": {
                     "min": quality_info["SO3"]["min"],
                     "max": quality_info["SO3"]["max"]
                 },
                 "K2O": {
                     "min": quality_info["K2O"]["min"],
                     "max": quality_info["K2O"]["max"]
                 },
                 "Na2O": {
                     "min": quality_info["Na2O"]["min"],
                     "max": quality_info["Na2O"]["max"]
                 },
                 "R2O": {
                     "min": quality_info["R2O"]["min"],
                     "max": quality_info["R2O"]["max"]
                 },
                 "cl": {
                     "min": quality_info["cl"]["min"],
                     "max": quality_info["cl"]["max"]
                 }
             }
             })

        print("写入MongoDB成功！")

    # 更新当前生产水泥品种的配料信息
    def update_material_info(self, cement_variety: str, material: str, limit_min: float, limit_max: float, flag: int) -> None:
        self.collection.update_one(
            {"cement_variety": cement_variety},
            {
                "$set": {
                    f"material_info.{material}.range.min": limit_min,
                    f"material_info.{material}.range.max": limit_max,
                    f"material_info.{material}.flag": flag
                }
            }
        )
        print(f"更新{cement_variety}的配料信息成功！")

    # 查询当前生产水泥品种的配料信息
    def query_material_info(self, cement_variety: str) -> dict:
        material_info = self.collection.find_one({"cement_variety": cement_variety})["material_info"]
        return material_info

    # 查询当前生产水泥品种的质量指标
    def query_quality_info(self, cement_variety: str) -> dict:
        quality_info = self.collection.find_one({"cement_variety": cement_variety})["quality_info"]
        return quality_info

    def write_new_material_info(self) -> None:
        cement_variety = "水泥APO525"
        material_info = self.collection.find_one({"cement_variety": cement_variety})
        material_info.pop("_id")
        # material_info["cement_variety"] = "水泥A道路水泥"
        # self.collection.insert_one(material_info)
        material_info["cement_variety"] = '水泥A铁标水泥'
        self.collection.insert_one(material_info)

    # 更新当前生产水泥品种的质量指标
    def update_quality_info(self, cement_variety: str, quality_index: str, quality_min: float, quality_max: float) -> None:
        self.collection.update_one(
            {"cement_variety": cement_variety},
            {
                "$set": {
                    f"quality_info.{quality_index}.min": quality_min,
                    f"quality_info.{quality_index}.max": quality_max
                }
            }
        )
        print(f"更新{cement_variety}的质量指标成功！")

    # 写入每种原料的价格
    def write_material_price(self, material: str, price: float) -> None:
        self.collection_price.insert_one({
            "material": material,
            "price": price
        })
        print(f"写入{material}价格成功！")

    # 更新每种原料的价格
    def update_material_price(self, material: str, price: float) -> None:
        self.collection_price.update_one(
            {"material": material},
            {
                "$set": {
                    "price": price
                }
            }
        )
        print(f"更新{material}价格成功！")

    # 查询每种原料的价格
    def query_material_price(self, material: str) -> float:
        material_info = self.collection_price.find_one({"material": material})
        return material_info["price"]


# 配比缩放
def ratio_scaling(ratio: np.ndarray, ratio_sum: int) -> np.ndarray:
    """
    配比缩放
    :param ratio: 原始配比
    :param ratio_sum: 配比之和
    :return: 缩放后的配比
    """
    # 计算每一行的总和
    row_sums = np.sum(ratio, axis=1)
    # 先判断ndarray的每一行总和是否等于ratio_sum，如果不等于，则进行缩放，使其等于ratio_sum
    # 判断每一行的总和是否为100，并进行缩放
    for i, row_sum in enumerate(row_sums):
        if row_sum != ratio_sum:
            scale_factor = ratio_sum / row_sum
            ratio[i] *= scale_factor
    assert np.allclose(np.sum(ratio, axis=1), ratio_sum), "缩放后的配比之和不等于ratio_sum！"
    return ratio


# 定义水泥原料配比决策问题
class CementMaterialRatioProblem(Problem):
    """
    水泥原料配比决策问题
    """

    def __init__(self, n_var: int, n_obj: int, n_ieq_constr: int, xl: np.ndarray, xu: np.ndarray, price_dict: dict, model_dict: dict,
                 material_list: list, cement_quality_index: dict, cement_quality_index_list: list):
        """
        参数说明：
        n_var: 变量的个数
        n_obj: 目标函数的个数
        n_constr: 约束的个数
        n_ieq_constr: 不等式约束的个数
        xl: 变量的下界
        xu: 变量的上界
        model_dict: 存储质量模型的字典
        """
        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=n_ieq_constr, xl=xl, xu=xu)
        self.material_price_dict = price_dict
        self.model_dict = model_dict
        self.material_list = material_list
        self.cement_quality_index = cement_quality_index
        self.cement_quality_index_list = cement_quality_index_list
        self.ratio_sum = 100
        # 惩罚项权重
        self.penalty_weight_list = [50, 10, 10, 10, 10, 10, 10]

    def _evaluate(self, x, out, *args, **kwargs):
        quality_penalty = 0  # 质量惩罚项
        # 先进行缩放，使得每一行的和为100
        x = ratio_scaling(x, self.ratio_sum)

        # 价格目标
        price_object = 0
        i = 0
        for name in self.material_list:
            price_object += x[:, i] * self.material_price_dict[name]
            i += 1

        # 计算水泥品种的质量指标，做成约束条件
        quality_array = np.zeros((0, 1))
        for name in self.cement_quality_index_list:
            model = self.model_dict[name]
            quality = model.predict(x).reshape(-1, 1)
            # quality_list.append(quality)
            if quality_array.shape[0] == 0:
                quality_array = quality
            else:
                quality_array = np.concatenate((quality_array, quality), axis=1)
            # quality_array = np.concatenate((quality_array, quality), axis=1)
        # 质量不等式约束
        G_list = []
        j = 0
        for name in self.cement_quality_index_list:
            g1 = self.cement_quality_index[name]["min"] - quality_array[:, j]
            g2 = quality_array[:, j] - self.cement_quality_index[name]["max"]
            G_list.append(g1)
            G_list.append(g2)
            # 计算质量惩罚项，这里假设质量目标是最小化，所以惩罚项是质量值的平方
            quality_penalty += self.penalty_weight_list[j] * (quality_array[:, j] ** 2)
            j += 1

        # 在价格目标中加入质量惩罚项
        price_object += quality_penalty

        out["F"] = price_object
        out["G"] = G_list


# 定义水泥原料配比决策类
class CementMaterialRatio(Thread):
    """
    水泥原料配比决策类
    """

    def __init__(self):
        super(CementMaterialRatio, self).__init__()
        self.event = Event()  # 用于判断是否需要停止配比决策

        # 读取配置文件
        self.config = read_config("database")
        # Mongodb配置
        self.mongodb_host = self.config["mongo"]["cement_material_ratio"]["host"]
        self.mongodb_port = self.config["mongo"]["cement_material_ratio"]["port"]
        self.mongodb_database = self.config["mongo"]["cement_material_ratio"]["database"]
        self.mongodb_collection = self.config["mongo"]["cement_material_ratio"]["collection"]
        # 控制器数据库SQL Server配置
        self.mssql_controller_host = self.config["mssql"]["data_collection"]["server"]
        self.mssql_controller_username = self.config["mssql"]["data_collection"]["username"]
        self.mssql_controller_password = self.config["mssql"]["data_collection"]["password"]
        self.mssql_controller_database = self.config["mssql"]["data_collection"]["database"]

        # web服务器数据库配置
        self.mssql_web_host = self.config["mssql"]["web"]["server"]
        self.mssql_web_username = self.config["mssql"]["web"]["username"]
        self.mssql_web_password = self.config["mssql"]["web"]["password"]
        self.mssql_web_database = self.config["mssql"]["web"]["database"]

        # 初始化Mongodb数据库，用于存储每次原料配比决策的结果
        self.mongo_client = pymongo.MongoClient(host=self.mongodb_host, port=self.mongodb_port)
        self.mongo_db = self.mongo_client[self.mongodb_database]
        self.mongo_collection = self.mongo_db[self.mongodb_collection]

        # 连接SQL server控制器数据库，用于从TagDatabase中获取当前生产的水泥品种
        self.mssql_controller = MSSQL(host=self.mssql_controller_host, user=self.mssql_controller_username,
                                      password=self.mssql_controller_password, database=self.mssql_controller_database)

        self.mssql_web = MSSQLWeb(host=self.mssql_web_host, user=self.mssql_web_username,
                                  password=self.mssql_web_password, database=self.mssql_web_database)

        self.sql_server_client = MaterialInformation()

        # 水泥配比参数MongoDB数据库
        self.ratio_mongo_client = MongoDBLibrary4Material()

        # 优化求解参数
        self.optimization_interval = 600  # 优化间隔，单位为秒。默认为10分钟

        # 使用DE作为单目标优化算法
        self.optimization_algorithm = DE(
            pop_size=50,
            sampling=LHS(),
            variant="DE/rand/1/bin",
            CR=0.3,
            dither="vector",
            jitter=False
        )
        print(f"使用{self.optimization_algorithm}作为水泥磨配比单目标优化算法！")
        # 其他参数配置
        self.cement_variety = None  # 当前生产的水泥品种
        self.cement_material_flag_dict = {}  # 当前生产水泥品种的配料种类,dict,包括老库、新库、三友碱石、炉渣、矿渣、电厂石膏、矿渣粉,1表示使用，0表示不使用
        self.cement_quality_index = None  # 当前生产水泥品种的质量指标

        self.cement_variety_list = ['水泥APO425管装水泥', '水泥APO425D', '水泥APO425普通水泥', '水泥APO525']
        self.cement_material_list = ["老库熟料", "新库熟料", "碱石", "炉渣", "矿渣", "电厂石膏", "矿渣粉"]
        self.cement_quality_index_list = ["CaO", "MgO", "SO3", "K2O", "Na2O", "R2O", "cl"]
        self.cement_material_price_dict = {}  # 各种原料的价格，dict
        # self.cement_material_limit_dict = {}  # 各种原料的上下限，dict
        self.cement_material_upper_limit_dict = {}
        self.cement_material_lower_limit_dict = {}
        self.cement_quality_index = {}  # 当前水泥品种的质量指标，dict

        # 写入数据库的TagName
        self.tagname_list = []
        for material in self.cement_material_list:
            self.tagname_list.append(f"水泥A{material}配比寄存")
        # 配料标志位list
        self.cement_material_flag_list = []
        for material in self.cement_material_list:
            self.cement_material_flag_list.append(f"水泥A{material}配比标志")
        # 配比实际值TagName list
        self.cement_material_actual_list = ["孰料配比", "水泥A次熟料配比", "水泥A石灰石配比", "水泥A燃煤炉渣配比", "水泥A矿渣配比", "水泥A磨脱硫石膏配比",
                                            "水泥A磨矿渣粉配比2"]
        # 配比实际值反馈TagName list
        self.cement_material_actual_feedback_list = ["孰料配比反馈", "水泥A次熟料配比反馈", "水泥A石灰石配比反馈", "水泥A燃煤炉渣配比反馈",
                                                     "水泥A矿渣配比反馈", "水泥A磨脱硫石膏配比反馈", "水泥A磨矿渣粉配比反馈2"]
        # 导入配比模型
        self._load_cement_ratio_model()

        # 优化前后的价格指标
        self.price_opt = 0  # 优化后的价格目标
        self.price_org = 0  # 优化前的价格目标
        self.price_feedback = 0  # 实时反馈的价格目标

    def __del__(self):
        del self.mongodb_host
        del self.mongodb_port
        del self.mongodb_database
        del self.mongodb_collection
        del self.mssql_controller_host
        del self.mssql_controller_username
        del self.mssql_controller_password
        del self.mssql_controller_database
        del self.ratio_mongo_client

    # 停止优化
    def stop_optimizing(self):
        self.event.set()
        print("停止优化决策水泥磨原料配比！！！")
        return

    # 导入配比模型
    def _load_cement_ratio_model(self):
        # 使用字典存储模型
        self.model_dict = {}
        # 根据模型名加载模型
        for model_name in self.cement_quality_index_list:
            model = load(f"checkpoints/{model_name}_xgb_model.joblib")
            self.model_dict[model_name] = model
            print(f"Model loaded: {model_name}")

    # 从数据库中获取当前生产的水泥品种
    def _get_cement_target(self):
        """
        从TagDatabase中读取比表面积目标值
        :return: 比表面积目标值
        """
        # target_sql = "SELECT Top 1 TagVal FROM TagDatabase WHERE TagName='水泥A比表面积目标'"
        # target_result = self.write_data_mssql.fetch_data(target_sql)
        # target_result = target_result.iloc[0][0]

        cement_variety_sql = """SELECT tagName FROM [TagDataBase] WHERE tagName IN (
                                    '水泥APO425管装水泥',
                                    '水泥APO425D',
                                    '水泥APO425普通水泥',
                                    '水泥APO525',
                                    '水泥A道路水泥',
                                    '水泥A铁标水泥'
                                ) AND tagVal = 1;"""
        cement_variety_result = self.mssql_controller.fetch_data(cement_variety_sql)
        self.cement_variety = cement_variety_result.iloc[0][0][0]
        logger.info(f"当前水泥品种为{self.cement_variety}")
        return self.cement_variety

    # 从数据库中获取当前生产水泥品种的配料种类
    def _get_cement_material_actual(self):
        """
        从数据库的TagDatabase表中获取当前生产水泥品种的配料种类
        :return: 配料种类 list
        """
        # 根据self.cement_material_flag_list和self.cement_material_actual_list分别查询flag和实际配比
        # 查询flag
        flag_list = []
        for name in self.cement_material_flag_list:
            flag_query = f"SELECT TagVal FROM TagDatabase WHERE TagName='{name}'"
            flag_query_result = self.mssql_controller.fetch_data(flag_query)
            flag_list.append(int(flag_query_result.iloc[0][0][0]))
        # 查询实际配比
        actual_list = []
        for name in self.cement_material_actual_list:
            actual_query = f"SELECT TagVal FROM TagDatabase WHERE TagName ='{name}'"
            actual_list.append(self.mssql_controller.fetch_data(actual_query).iloc[0][0][0])

        # 查询实际配比反馈
        actual_feedback_list = []
        for name in self.cement_material_actual_feedback_list:
            actual_feedback_query = f"SELECT TagVal FROM TagDatabase WHERE TagName ='{name}'"
            actual_feedback_list.append(self.mssql_controller.fetch_data(actual_feedback_query).iloc[0][0][0])
        return flag_list, actual_list, actual_feedback_list

    def _get_cement_ratio_advice(self) -> list:
        """
        从数据库中获取当前生产水泥品种的配料建议配比
        :return: 建议配比
        """
        # 根据self.cement_material_list从数据库中获取当前生产水泥品种的配料建议配比
        cement_ratio_advice_list = []
        for material in self.tagname_list:
            advice_query = f"SELECT TagVal FROM TagDatabase WHERE TagName='{material}'"
            advice_query_result = self.mssql_controller.fetch_data(advice_query)
            cement_ratio_advice_list.append(advice_query_result.iloc[0][0][0])
        return cement_ratio_advice_list

    # 根据flag和实际值修改约束
    @staticmethod
    def _modify_constraints(xl: list, xu: list, flag_list: list, actual_list: list):
        """
        根据flag和实际值修改约束
        :param xl: list, 下界
        :param xu: list, 上界
        :param flag_list: list, flag值
        :param actual_list: list, 实际值
        :return: 修改后的约束
        """
        # 先根据实际值修改约束，使其在实际值上下10%范围内。此外，如果10%波动超过原有范围，则已初始范围为准。如果flag为0，则将上下限都设为0
        for i in range(len(actual_list)):
            # if flag_list[i] == 0:
            if actual_list[i] == 0:
                xl[i] = 0
                xu[i] = 0
            else:
                xl_temp = actual_list[i] * 0.75
                xu_temp = actual_list[i] * 1.25
                if xl_temp > xl[i]:
                    xl[i] = xl_temp
                if xu_temp < xu[i]:
                    xu[i] = xu_temp
        return xl, xu

    # 从数据库中获取当前生产水泥品种的质量指标
    def _get_cement_quality_index(self):
        """
        从MongoDB数据库中获取当前生产水泥品种的质量指标
        质量指标有一个最小值和一个最大值，共有7列，CaO	MgO	SO3	K2O	Na2O R2O cl
        这不是一个定值，而是一个范围，例如：CaO的最小值为60，最大值为65
        并且可以从前台修改
        :return: 质量指标
        """
        # 根据self.cement_variety从MongoDB中获取当前生产水泥品种的质量指标

        self.cement_quality_index = self.ratio_mongo_client.query_quality_info(self.cement_variety)
        print(f"当前水泥品种的质量指标为{self.cement_quality_index}")

    def _get_cement_material_information(self):
        high_list, low_list, price_list = self.sql_server_client.get_material_information()
        i = 0
        for name in self.cement_material_list:
            self.cement_material_upper_limit_dict[name] = high_list[i]
            self.cement_material_lower_limit_dict[name] = low_list[i]
            self.cement_material_price_dict[name] = price_list[i]
            i += 1

    # 根据配料配比和训练模型预测配好的水泥质量
    def _predict_cement_quality(self, x):
        """
        根据配料配比和训练模型预测配好的水泥质量
        :param x: 配料配比
        :return: 预测的水泥质量
        """
        quality_list = []
        for name in self.cement_quality_index_list:
            model = self.model_dict[name]
            quality = model.predict(x).reshape(-1, 1)
            quality_list.append(round(quality[0][0], 2))
        print(f"预测的水泥质量为{quality_list}")
        return quality_list

    # 计算优化前后的价格目标
    @staticmethod
    def _calculate_price_object(opt_list, actual_list, price_list, feedback_list):
        """
        计算优化前后的价格目标
        :param opt_list: 优化后的配比
        :param actual_list: 优化前的配比
        :param price_list: 价格列表
        :return: 优化前后的价格目标
        """
        price_object_before = 0
        price_object_after = 0
        price_feedback = 0
        for i in range(len(opt_list)):
            price_object_before += actual_list[i] * price_list[i]
            price_object_after += opt_list[i] * price_list[i]
            price_feedback += feedback_list[i] * price_list[i]
        print(f"优化前的价格目标为:{price_object_before}")
        print(f"优化后的价格目标为:{price_object_after}")
        print(f"实时反馈的价格目标为:{price_feedback}")
        return price_object_before / 100, price_object_after / 100, price_feedback / 100

    # 从MongoDB中获取当前水泥品种、使用的原料、对应的价格、上下限、质量指标
    def _get_cement_material_info(self):
        # 获取当前水泥品种
        self._get_cement_target()
        # 获取当前水泥品种的配料种类
        # self._get_cement_material_distribution()
        # # 获取各种配料的价格
        # self._get_cement_material_price()
        self._get_cement_material_information()
        # 获取当前水泥品种的质量指标
        self._get_cement_quality_index()

    # 水泥成本配比单目标优化，将成本作为优化目标，约束是成品质量要求
    def cement_cost_optimization(self):
        """
        水泥成本配比单目标优化，将成本作为优化目标，约束是成品质量要求
        :return: 优化结果，同时写入数据库
        """
        # 优化主程序
        logger.info(f"开始水泥磨配比单目标优化，优化间隔为{self.optimization_interval}秒！")
        # 上下限是每种配料max和min
        x_min_list = []
        x_max_list = []
        for i in self.cement_material_list:
            # x_min_list.append(self.cement_material_limit_dict[i]["min"])
            # x_max_list.append(self.cement_material_limit_dict[i]["max"])
            x_min_list.append(self.cement_material_lower_limit_dict[i])
            x_max_list.append(self.cement_material_upper_limit_dict[i])
        # 根据是否使用原料，设置上下限
        flag_list_actual, actual_var_list, actual_feedback_list = self._get_cement_material_actual()
        x_min_list, x_max_list = self._modify_constraints(x_min_list, x_max_list, flag_list_actual, actual_var_list)
        # 定义优化问题
        problem = CementMaterialRatioProblem(n_var=7, n_obj=1, n_ieq_constr=14, xl=np.array(x_min_list), xu=np.array(x_max_list),
                                             price_dict=self.cement_material_price_dict, model_dict=self.model_dict, material_list=self.cement_material_list,
                                             cement_quality_index=self.cement_quality_index, cement_quality_index_list=self.cement_quality_index_list)
        # 优化求解
        res = minimize(
            problem,
            self.optimization_algorithm,
            ('n_iter', 200),
            # seed=1,
            save_history=True,
            verbose=False
        )
        # 获取优化结果
        logger.info("Best solution found: %s" % res.X)
        logger.info("Function value: %s" % res.F)
        # optimization_logger.info("Constraint violation: %s" % res.CV)
        logger.info("Computation time: %s" % res.exec_time)

        # 在写入数据库前需要对res.X进行缩放，使得每一行的和为100
        results = ratio_scaling(res.X.reshape(1, -1), 100)
        print(f"水泥磨配比结果为{results}")
        # 保存优化结果到数据库
        # 存入Mongodb
        # 将数据封装成一个字典
        mongo_doc = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "cement_material_ratio": results.tolist()
        }
        # 插入到Mongodb
        self.mongo_collection.insert_one(mongo_doc)
        logger.info("水泥磨配比写入Mongodb数据库成功！")

        # 写入SQL server中的TagDatabase
        for i in range(len(self.tagname_list)):
            self.mssql_controller.update_tagdatabase(self.tagname_list[i], results[0][i])

        # 删除problem对象，防止内存泄漏
        del problem

        # 计算质量指标并写入数据库
        quality_list = self._predict_cement_quality(results)
        # 将quality list写入sql server数据库
        for i in range(6):
            self.mssql_web.update_cement_ratio(self.cement_quality_index_list[i], quality_list[i])

        # 计算优化前后的价格指标
        price_list = []
        for name in self.cement_material_list:
            price_list.append(self.cement_material_price_dict[name])
        self.price_org, self.price_opt, self.price_feedback = self._calculate_price_object(results.tolist()[0], actual_var_list, price_list, actual_feedback_list)
        self.price_opt = round(self.price_opt, 2)
        self.price_org = round(self.price_org, 2)
        self.price_feedback = round(self.price_feedback, 2)
        # 将价格指标写入sql server数据库
        self.mssql_web.update_cement_ratio("水泥配比原始成本", self.price_org)
        self.mssql_web.update_cement_ratio("水泥配比优化决策成本", self.price_opt)
        self.mssql_web.update_cement_ratio("水泥配比实时反馈成本", self.price_feedback)

    # 优化求解运行时
    def run(self):
        while True:
            time_start_optimization = time.time()
            # 判断是否需要停止优化
            if self.event.is_set():
                logger.info("水泥磨配比手动中止决策！！！")
                break

            # 每次优化决策前，获取当前水泥品种、使用的原料、对应的价格、上下限、质量指标等必要信息
            try:
                self._get_cement_material_info()
            except Exception as e:
                logger.error(f"获取水泥品种、原料、价格、上下限、质量指标等信息失败！错误信息为{e}")
                time.sleep(self.optimization_interval)
                continue

            # 执行一次优化求解 TODO 为了满足实际需求，可以多次求解

            self.cement_cost_optimization()

            time_end_optimization = time.time()
            logger.info(f"水泥磨配比单次优化求解耗时{time_end_optimization - time_start_optimization}秒！")
            time.sleep(self.optimization_interval)

    # 写入配比决策历史
    def write_ratio_history(self):
        # 先判断ratio_history是否存在，不存在则创建
        self.mssql_controller.create_ratio_history()
        while True:
            try:
                time_ratio_now = datetime.datetime.now().replace(microsecond=0, second=0)
                # 查询水泥生产品种
                cement_variety = self._get_cement_target()
                # 查询实际配比和建议配比
                _, actual_ratio, actual_ratio_feedback = self._get_cement_material_actual()
                suggested_ratio = self._get_cement_ratio_advice()
                for i in range(7):
                    # 计算一致性指标
                    consistency_index = calculate_consistency(actual_ratio[i], suggested_ratio[i])
                    # 写入数据库
                    self.mssql_controller.insert_ratio_history(time_ratio_now, cement_variety, self.cement_material_list[i], actual_ratio[i],
                                                               suggested_ratio[i], consistency_index)
                # 从77查询实际价格和建议价格
                actual_price, suggested_price = self.mssql_web.query_cement_cost()
                consistency_index = 0
                # 写入数据库
                self.mssql_controller.insert_ratio_history(time_ratio_now, cement_variety, "成本对比", actual_price, suggested_price, consistency_index)
                logger.info("水泥磨配比历史写入成功！")
                time.sleep(60)
            except Exception as e:
                logger.error(f"水泥磨配比历史写入失败！错误信息为{e}")
                time.sleep(60)


if __name__ == '__main__':
    import os

    os.chdir("D:/xtyh/AlgorithmServer_Sanyou3")
    client = CementMaterialRatio()
    client.start()
    client.join()

    # client = MongoDBLibrary4Material()
    # client.write_new_material_info()
