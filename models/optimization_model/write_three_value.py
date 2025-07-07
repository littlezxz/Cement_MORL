from three_value import MongoDBLibrary4ThreeValue


def test_three_value_write():
    three_value = MongoDBLibrary4ThreeValue()
    three_value.update_three_value_target("hm", 2.1)
    three_value.update_three_value_target("im", 1.1)
    three_value.update_three_value_target("sm", 1.5)
    assert three_value.get_three_value_target() == {"hm": 2.1, "im": 1.1, "sm": 1.5}
    del three_value


def test_range_value_write():
    three_value = MongoDBLibrary4ThreeValue()
    three_value.update_three_value_range("hm", 2.1, 2.3)
    three_value.update_three_value_range("im", 1.1, 1.3)
    three_value.update_three_value_range("sm", 1.5, 1.7)
    print(three_value.get_three_value_range())
    # assert three_value.get_three_value_range() == {"hm": {'min': 2.1, 'max': 2.3}, "im": {'min': 1.1, 'max': 1.3}, "sm": {'min': 1.5, 'max': 1.7}}
    del three_value


if __name__ == '__main__':
    # test_three_value_write()
    test_range_value_write()
