import pyodbc


class MaterialInformation:
    def __init__(self):
        self.user_mssql = 'sa'  # 数据库用户名
        self.password_mssql = 'ysdxdckj@666'  # 数据库密码
        self.optimization_database = "控制器数据库"
        self.control_user = '172.30.46.115'
        self.conn = pyodbc.connect(
            f'DRIVER=ODBC Driver 17 for SQL Server;SERVER={self.control_user};DATABASE={self.optimization_database};'
            f'UID={self.user_mssql};PWD={self.password_mssql}')
        self.cursor = self.conn.cursor()

        self.cement_material_list = ["老库熟料", "新库熟料", "碱石", "炉渣", "矿渣", "电厂石膏", "矿渣粉"]
        self.three_value_list = ["水硬率", "铝氧率", "硅酸率"]

    def get_material_information(self):
        high_list = []
        for item in self.cement_material_list:
            item_query = f"水泥A{item}配比高限"
            sql_sentence = f"SELECT TagVal FROM TagDataBase where TagName = '{item_query}'"

            self.cursor.execute(sql_sentence)
            sql_data_results = self.cursor.fetchall()
            high_val = float(sql_data_results[0][0]) if sql_data_results else None
            high_list.append(high_val)

        low_list = []
        for item in self.cement_material_list:
            item_query = f"水泥A{item}配比低限"
            sql_sentence = f"SELECT TagVal FROM TagDataBase where TagName = '{item_query}'"

            self.cursor.execute(sql_sentence)
            sql_data_results = self.cursor.fetchall()
            low_val = float(sql_data_results[0][0]) if sql_data_results else None
            low_list.append(low_val)

        price_list = []
        for item in self.cement_material_list:
            item_query = f"水泥A{item}物料价格"
            sql_sentence = f"SELECT TagVal FROM TagDataBase where TagName = '{item_query}'"

            self.cursor.execute(sql_sentence)
            sql_data_results = self.cursor.fetchall()
            price_val = float(sql_data_results[0][0]) if sql_data_results else None
            price_list.append(price_val)

        return high_list, low_list, price_list

    def write_three_value(self, three_value_dict: dict):
        """
        将三率值决策写入TagDatabase
        顺序为hm, im, sm
        """
        for name in self.three_value_list:
            tagname = f"原料磨{name}建议寄存"
            sql_three_value_write = f"UPDATE TagDataBase SET TagVal = '{three_value_dict[name]}' where TagName = '{tagname}'"
            self.cursor.execute(sql_three_value_write)
            self.conn.commit()
        print("三率值设定写入完毕！")


if __name__ == '__main__':
    client = MaterialInformation()
    client.get_material_information()
