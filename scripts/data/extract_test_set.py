#!/usr/bin/env python3
"""
从Enamine构建块库中提取指定数量的分子用于测试
"""

import argparse
import random
from rdkit import Chem
from rdkit.Chem import SDWriter
from tqdm import tqdm
import os

def extract_test_set(input_sdf, output_sdf, num_molecules=10000, random_seed=42):
    """
    从SDF文件中提取指定数量的分子

    Args:
        input_sdf: 输入SDF文件路径
        output_sdf: 输出SDF文件路径
        num_molecules: 要提取的分子数量
        random_seed: 随机种子
    """
    # 设置随机种子
    random.seed(random_seed)

    print(f"正在读取输入文件: {input_sdf}")

    # 读取所有分子
    supplier = Chem.SDMolSupplier(input_sdf)
    molecules = []

    print("正在读取分子...")
    for mol in tqdm(supplier):
        if mol is not None:
            molecules.append(mol)

    total_molecules = len(molecules)
    print(f"总共读取到 {total_molecules} 个分子")

    if total_molecules < num_molecules:
        print(f"警告: 输入文件只有 {total_molecules} 个分子，少于请求的 {num_molecules} 个")
        num_molecules = total_molecules

    # 随机选择分子
    print(f"正在随机选择 {num_molecules} 个分子...")
    selected_molecules = random.sample(molecules, num_molecules)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_sdf), exist_ok=True)

    # 写入选中的分子
    print(f"正在写入输出文件: {output_sdf}")
    writer = SDWriter(output_sdf)

    for mol in tqdm(selected_molecules):
        writer.write(mol)

    writer.close()

    print(f"成功提取 {num_molecules} 个分子到 {output_sdf}")
    print(f"输出文件大小: {os.path.getsize(output_sdf) / (1024*1024):.2f} MB")

def main():
    parser = argparse.ArgumentParser(description='从Enamine构建块库中提取测试集')
    parser.add_argument('--input', type=str,
                       default='../../Data/1_brickdata/Enamine_Building_Blocks_Stock_266483cmpd_20230901.sdf',
                       help='输入SDF文件路径')
    parser.add_argument('--output', type=str,
                       default='../../Data/1_brickdata/test.sdf',
                       help='输出SDF文件路径')
    parser.add_argument('--num_molecules', type=int, default=10000,
                       help='要提取的分子数量')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='随机种子')

    args = parser.parse_args()

    extract_test_set(
        input_sdf=args.input,
        output_sdf=args.output,
        num_molecules=args.num_molecules,
        random_seed=args.random_seed
    )

if __name__ == '__main__':
    main()