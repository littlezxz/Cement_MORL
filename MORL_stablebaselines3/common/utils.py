import copy
import os
from typing import Dict
from GPUtil import GPUtil
import os
from loguru import logger


def set_overrides(cfg:Dict, overrides:Dict):
    """
    Overriding the specified entries in the dictionary.
    :param overrides: override entries
    :param cfg: main dictionary 
    """
    new_cfg = copy.deepcopy(cfg)
    if overrides:
        for key in overrides.keys():
            new_cfg[key] = overrides[key]
    return new_cfg    

def create_path(experiment_name:str, agent_name:str, task_name:str, params:Dict):
    """Create a path for saving the experiments."""
    exp_dir = os.path.join('logs',                            
                           experiment_name,
                           task_name,
                           agent_name)
    for key in params.keys():
        exp_dir = os.path.join(exp_dir, key + '_' + str(params[key]))
    if not os.path.isdir(exp_dir):
        os.makedirs(exp_dir)
    return exp_dir  


def select_least_used_gpu(mode):
    gpus = GPUtil.getGPUs()
    if not gpus:
        return None

    # 计算每个 GPU 的综合评分，负载和显存占用各占50%
    scores = []
    for gpu in gpus:
        load_score = gpu.load
        memory_score = gpu.memoryUtil
        combined_score = (load_score + memory_score) / 2
        scores.append((gpu.id, combined_score))

    # 找到评分最低的 GPU
    best_gpu_id, best_score = min(scores, key=lambda x: x[1])

    if best_gpu_id is not None:
        # os.environ["CUDA_VISIBLE_DEVICES"] = str(best_gpu_id)
        device = "cuda"
        if mode == "train":
            logger.info(f"使用GPU{best_gpu_id}进行训练")
        if mode == "test":
            logger.info(f"使用GPU{best_gpu_id}进行测试")
        return f'{device}:{best_gpu_id}'
    else:
        # os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"
        if mode == "train":
            logger.info(f"未找到GPU，使用CPU训练")
        if mode == "test":
            logger.info(f"未找到GPU，使用CPU测试")
        return f'{device}'
