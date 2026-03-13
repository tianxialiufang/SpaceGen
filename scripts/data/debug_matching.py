import pandas as pd
import os

# 读取反应规则文件
rules_path = '../../Data/2_rules/rules.xlsx'
rules = pd.read_excel(rules_path, engine='openpyxl')

# 检查目录中的反应名称
brick_dir = '../../Data/1_brickdata/brick_process/enamine_bbcat'
reactions = os.listdir(brick_dir)

# 测试匹配过程
for reaction in reactions:
    target_row = rules[rules['Name_reactions'] == reaction]
    print(f"反应: {reaction}")
    print(f"  匹配行数: {len(target_row)}")
    if len(target_row) > 0:
        print(f"  Reactant1: {target_row['Reactant1'].iloc[0]}")
        print(f"  Reactant2: {target_row['Reactant2'].iloc[0]}")
    else:
        print(f"  没有找到匹配!")
    print()