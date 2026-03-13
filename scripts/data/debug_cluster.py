import os

# 检查目录结构
process_dir = '../../Data/1_brickdata/brick_process'
print("process_dir:", process_dir)
print("Contents:", os.listdir(process_dir))

# 检查enamine_bbcat目录
enamine_dir = os.path.join(process_dir, 'enamine_bbcat')
print("enamine_dir:", enamine_dir)
print("Contents:", os.listdir(enamine_dir)[:5])  # 只显示前5个

# 检查其中一个反应目录
reaction_dir = os.path.join(enamine_dir, 'Amidecoupling')
print("reaction_dir:", reaction_dir)
print("Contents:", os.listdir(reaction_dir))