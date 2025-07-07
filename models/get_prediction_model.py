import importlib
import inspect


def prediction_model(model_name):
    class_dict = {}
    module = importlib.import_module(f"algorithm_library.models.predict_model.{model_name}")
    # 使用 inspect 获取模块中定义的全部成员
    members = inspect.getmembers(module)
    # 遍历全部成员
    for member in members:
        # 判断成员是否为类
        if inspect.isclass(member[1]):
            # 将类添加到字典中
            class_dict[member[0]] = member[1]
    model_ = class_dict[model_name]
    return model_


if __name__ == '__main__':
    model = prediction_model("LSTM")
    print(model)
