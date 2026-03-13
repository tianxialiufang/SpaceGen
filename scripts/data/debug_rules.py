import pandas as pd
import os

# 读取反应规则文件
rules_path = '../../Data/2_rules/rules.xlsx'
rules = pd.read_excel(rules_path, engine='openpyxl')

print("反应规则文件内容:")
print(f"总共有 {len(rules)} 个反应规则")
print("\n列名:")
print(rules.columns.tolist())

print("\n前几行数据:")
print(rules.head())

print("\nName_reactions列的所有值:")
for i, name in enumerate(rules['Name_reactions']):
    print(f"{i+1}: {name}")

# 检查目录中的反应名称
brick_dir = '../../Data/1_brickdata/brick_process/enamine_bbcat'
reactions = os.listdir(brick_dir)
print(f"\n目录中的反应名称 ({len(reactions)} 个):")
for i, reaction in enumerate(reactions):
    print(f"{i+1}: {reaction}")

# 检查匹配情况
print("\n匹配检查:")
matching = []
for reaction in reactions:
    if reaction in rules['Name_reactions'].values:
        matching.append(reaction)
        print(f"✓ {reaction}")
    else:
        print(f"✗ {reaction}")

print(f"\n匹配的反应数量: {len(matching)} / {len(reactions)}")