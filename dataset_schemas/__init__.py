"""E12 第二数据集 schema 适配层（总纲 v1.10 例外条款允许的唯一新增包）。

每个数据集一个模块；schema 必须先经 validate_against_csv() 校验通过才可用于跑数。
本包不得 import 任何训练/划分脚本，只依赖 utils.schema_registry 与现有单一真相源的只读引用。
"""
