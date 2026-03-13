import argparse
import multiprocessing as mp
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Bricap import RecapDecompose
from utils import standardize_smi, get_morgen_fingerprint, process_reac_file
from break_ligand_5 import CompoundSplit
from rdkit.Chem import AllChem, MACCSkeys
from tqdm import tqdm
import pickle


def parse_args():
    parser = argparse.ArgumentParser(description='SMILES Fragmentation and Building Block Matching')
    parser.add_argument('-i', '--input', type=str, default='CC1=CC(=CC=C1)N(C)C(=O)[C@@H]2[C@@H](CCN2C3=NC(=CC(=C3C#N)C(F)(F)F)C)O',
                        help='Input SMILES string')
    parser.add_argument('-s', '--sdf_library', type=str, default='/data/jli/Spacegen-main/Spacegen-main/Data/1_brickdata/Enamine_Building_Blocks_1233427cmpd_20230901.sdf',
                        help='Building block library SDF file path')
    parser.add_argument('-b', '--BB_data', type=str, choices=['Enamine BB Catalog', 'Enamine stock', 'mcule'],
                        default='Enamine BB Catalog', help='Brick stock data for fingerprint matching')
    parser.add_argument('-m', '--minFragmentSize', type=int, default=4,
                        help='Minimum fragment size')
    parser.add_argument('-c', '--cut_num', type=int, default=2,
                        help='Ligand fragmentation level (recommended 1 or 2)')
    parser.add_argument('-t', '--threshold', type=float, default=0.32,
                        help='Similarity search threshold (value between 0 and 1)')
    parser.add_argument('-f', '--fingerprint', type=str, choices=['Morgan','MACCS','Pharm2D'],default='Morgan',
                        help='Fingerprint type')
    parser.add_argument('--feature', type=int, default=256)
    parser.add_argument('--processes', type=int, default=4,
                        help='Number of processes for parallel processing')
    parser.add_argument('-r', '--onlyUseReactions', type=list, default=None,
                        help='Fragmentation rules to be used')
    args = parser.parse_args()
    return args


def worker(smi, args):
    return get_morgen_fingerprint(smi, nBits=args.feature)


def process_smiles(args):
    """Process SMILES string and fragment it"""

    # 检查砌块库文件是否存在
    if not os.path.exists(args.sdf_library):
        print(f"错误: 砌块库文件 {args.sdf_library} 不存在")
        return False

    # 创建输出文件路径
    output_dir = 'data_pol_th'
    os.makedirs(output_dir, exist_ok=True)

    # 输出文件命名（与inhibitor_data.py保持一致）
    frag_path = f'{output_dir}/query_frags_rule.txt'
    filter_rules_path = f'{output_dir}/rxn_filter_rule.txt'
    match_bb_path = f'{output_dir}/matched_bbs_rule.txt'
    npy_output_path = f'{output_dir}/matched_bbs_emb_256_rule.npy'
    rule_json_path = f'{output_dir}/data_for_reaction_filtered_rule.json.gz'
    output_path = f'{output_dir}/processed_molecules.sdf'

    print(f"输入SMILES: {args.input}")
    print(f"砌块库文件: {args.sdf_library}")

    # 初始化碎片化处理器
    try:
        ts = CompoundSplit(args)
    except Exception as e:
        print(f"初始化碎片化处理器失败: {e}")
        return False

    # 处理SMILES
    try:
        # 标准化SMILES
        standardized_smiles = standardize_smi(args.input)
        print(f"标准化SMILES: {standardized_smiles}")

        # 创建分子对象
        mol = Chem.MolFromSmiles(standardized_smiles)
        if mol is None:
            print("错误: 无法从SMILES创建分子对象")
            return False

        # 进行分子分解
        decompose_result = ts.decompose(mol)
        print(f"分子分解结果数量: {len(decompose_result)}")
        if len(decompose_result) > 0:
            print(f"  前3个片段: {decompose_result[:3]}")

        # 保存处理的分子
        mol.SetProp('_Name', 'query_molecule')
        mol.SetProp('_Input_SMILES', args.input)
        mol.SetProp('_Standardized_SMILES', standardized_smiles)

        # 写入处理的分子到SDF文件
        sdf_writer = Chem.SDWriter(output_path)
        sdf_writer.write(mol)
        sdf_writer.close()
        print(f"\n处理的分子已保存到: {output_path}")

        return decompose_result, ts, [mol]

    except Exception as e:
        print(f"处理SMILES时出错: {e}")
        return False


def process_results(break_result_lst, ts, args):
    """Process fragmentation results and generate outputs"""

    # 创建输出文件路径
    output_dir = 'data_pol_th'
    os.makedirs(output_dir, exist_ok=True)

    # 输出文件命名（与inhibitor_data.py保持一致）
    frag_path = f'{output_dir}/query_frags_rule.txt'
    filter_rules_path = f'{output_dir}/rxn_filter_rule.txt'
    match_bb_path = f'{output_dir}/matched_bbs_rule.txt'
    npy_output_path = f'{output_dir}/matched_bbs_emb_256_rule.npy'
    rule_json_path = f'{output_dir}/data_for_reaction_filtered_rule.json.gz'

    # 去重
    break_result_lst = list(set(break_result_lst))
    print(f"去重后碎片数量: {len(break_result_lst)}")

    if len(break_result_lst) == 0:
        print("没有可处理的碎片")
        return False

    # 实现简化的碎片匹配逻辑（基于相似性）
    try:
        # 将碎片作为查询片段
        query_frags = []
        for frag in break_result_lst:
            try:
                mol = Chem.MolFromSmiles(frag)
                if mol:
                    standardized_frag = Chem.MolToSmiles(mol)
                    query_frags.append(standardized_frag)
            except Exception as e:
                print(f"处理片段 {frag} 时出错: {e}")
                continue

        # 基于相似性匹配砌块（优化版本）
        match_bbid = []
        query_fps = []

        # 为查询片段生成指纹
        for frag in query_frags:
            try:
                mol = Chem.MolFromSmiles(frag)
                if mol:
                    fp = get_morgen_fingerprint(frag, nBits=args.feature)
                    query_fps.append(fp)
            except Exception as e:
                print(f"生成片段 {frag} 指纹时出错: {e}")
                continue

        # 处理全部砌块
        bb_suppl = Chem.SDMolSupplier(args.sdf_library)
        bb_count = 0
        match_count = 0  # 匹配计数器

        print("开始处理砌块库...")
        for i, mol in enumerate(bb_suppl):
            if mol is not None:
                bb_smiles = Chem.MolToSmiles(mol)
                mol_weight = rdMolDescriptors.CalcExactMolWt(mol)

                # 分子量过滤
                if mol_weight <= 300:
                    try:
                        bb_fp = get_morgen_fingerprint(bb_smiles, nBits=args.feature)

                        # 计算与查询片段的相似性
                        for query_fp in query_fps:
                            from rdkit import DataStructs
                            similarity = DataStructs.TanimotoSimilarity(query_fp, bb_fp)

                            # 如果相似性超过阈值，则匹配
                            if similarity >= args.threshold:
                                match_bbid.append(i)
                                match_count += 1
                                break

                        bb_count += 1
                        if bb_count % 1000 == 0:
                            print(f"已处理 {bb_count} 个砌块，找到 {match_count} 个匹配...")

                    except Exception as e:
                        print(f"处理砌块 {i} 时出错: {e}")
                        continue

        match_bbid = list(set(match_bbid))
        print(f'query_frags: {len(query_frags)}')
        print(f'match_bbid: {len(match_bbid)} (从{bb_count}个砌块中匹配)')

    except Exception as e:
        print(f"碎片匹配失败: {e}")
        return False

    # 保存查询片段
    try:
        with open(frag_path, 'w') as f:
            for frag in query_frags:
                try:
                    mol = Chem.MolFromSmiles(frag)
                    if mol:
                        frag = Chem.MolToSmiles(mol)
                        f.write(frag + '\n')
                except Exception as e:
                    print(f"处理片段 {frag} 时出错: {e}")
                    continue
        print(f"查询片段已保存到: {frag_path}")
    except Exception as e:
        print(f"保存查询片段失败: {e}")
        return False

    # 从指定的SDF文件读取砌块库并建立索引
    try:
        bb_suppl = Chem.SDMolSupplier(args.sdf_library)
        bb_data = []
        bb_smiles_to_id = {}

        for i, mol in enumerate(bb_suppl):
            if mol is not None:
                bb_smiles = Chem.MolToSmiles(mol)
                mol_weight = rdMolDescriptors.CalcExactMolWt(mol)

                # 分子量过滤
                if mol_weight <= 500:
                    bb_data.append({
                        'ID': i,
                        'SMILES': bb_smiles,
                        'mol': mol,
                        'mol_weight': mol_weight
                    })
                    bb_smiles_to_id[bb_smiles] = i

        if len(bb_data) == 0:
            print("错误: 砌块库文件中没有找到有效的分子")
            return False

        print(f"从砌块库中读取了 {len(bb_data)} 个有效分子")
    except Exception as e:
        print(f"读取砌块库文件失败: {e}")
        return False

    # 根据match_bbid从砌块库中获取匹配的砌块
    match_bbs = set()
    for bb_id in match_bbid:
        try:
            if bb_id < len(bb_data):
                bb_smiles = bb_data[bb_id]['SMILES']
                match_bbs.add(bb_smiles)
        except Exception as e:
            print(f"处理砌块ID {bb_id} 时出错: {e}")
            continue

    match_bbs = list(match_bbs)
    print(f'match_bbs: {len(match_bbs)}')

    # 保存匹配的砌块
    try:
        with open(match_bb_path, 'w') as f:
            for bb in match_bbs:
                f.write(bb + '\n')
        print(f"匹配的砌块已保存到: {match_bb_path}")
    except Exception as e:
        print(f"保存匹配的砌块失败: {e}")
        return False

    # 处理反应规则
    try:
        rule_info = pd.read_excel('../../Data/2_rules/rules.xlsx', engine='openpyxl')
        rules = rule_info['Smirks'].tolist()

        with open('../../Data/2_rules/rxn_set_uspto.txt', 'r') as f:
            uspto_rules = [l.strip() for l in f.readlines()]

        # 处理规则
        process_reac_file(rules, match_bbs, filter_rules_path, match_bb_path=match_bb_path, rule_json_path=rule_json_path)
        process_reac_file(uspto_rules, match_bbs, filter_rules_path, match_bb_path=match_bb_path, rule_json_path=rule_json_path)

        print(f"反应规则已保存到: {filter_rules_path}")
        print(f"反应JSON数据已保存到: {rule_json_path}")
    except Exception as e:
        print(f"处理反应规则失败: {e}")
        return False

    # 生成指纹嵌入
    try:
        with open(match_bb_path, 'r') as f:
            match_bbs_smiles = [l.strip() for l in f.readlines()]
        print(f'待生成指纹的砌块数量: {len(match_bbs_smiles)}')

        if len(match_bbs_smiles) > 0:
            with mp.Pool(processes=args.processes) as pool:
                embeddings = pool.starmap(worker, [(smi, args) for smi in match_bbs_smiles])

            np.save(npy_output_path, np.array(embeddings))
            print(f"指纹嵌入已保存到: {npy_output_path}")
        else:
            print("没有可生成指纹的砌块")
    except Exception as e:
        print(f"生成指纹嵌入失败: {e}")
        return False

    print("\n处理完成!")
    print(f"生成的文件:")
    print(f"  - 处理的分子: data/processed_molecules.sdf")
    print(f"  - 查询片段: {frag_path}")
    print(f"  - 匹配砌块: {match_bb_path}")
    print(f"  - 反应规则: {filter_rules_path}")
    print(f"  - 指纹嵌入: {npy_output_path}")
    print(f"  - 反应数据: {rule_json_path}")

    return True


if __name__ == '__main__':
    args = parse_args()

    # 处理SMILES
    result = process_smiles(args)

    if result is False:
        print("\n❌ 处理过程中出现错误!")
        sys.exit(1)

    break_result_lst, ts, processed_molecules = result

    # 处理碎片化结果
    success = process_results(break_result_lst, ts, args)

    if success:
        print(f"\n✅ 成功处理 {len(processed_molecules)} 个分子!")
    else:
        print("\n❌ 处理过程中出现错误!")
        sys.exit(1)