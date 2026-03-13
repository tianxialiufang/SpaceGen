import os
import time
import random
import torch 
import argparse
from env import SynthesisEnv
from td3 import TD3
from dock import *
from utils import *

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--match_brick_npy', type=str, default='data_pol_th/matched_bbs_emb_256_rule.npy') # qi kuai zhi wen
    parser.add_argument('--match_brick_txt', type=str, default='data_pol_th/matched_bbs_rule.txt') # qi kuai ku
    parser.add_argument('--match_rules', type=str, default='data_pol_th/rxn_filter_rule.txt') # fan ying gui ze
    parser.add_argument('--receptor_file', type=str, default='/data/whji/code/nc/Spacegen-main_3/Spacegen-main/Data/4_pdbdata/pol_th_7zx0.pdbqt') #
    parser.add_argument('--rule_json_path', type=str, default='data_pol_th/data_for_reaction_filtered_rule.json.gz') # zi dian


    parser.add_argument('--max_episodes', type=int, default=5)
    parser.add_argument('--max_action', type=int, default=2, help='max step to generate molecule')
    parser.add_argument('--ckpt_dir', type=str, default='ckpt/', help='the dir for saving models') # mo xing bao cun wen jian
    parser.add_argument('--predictor', type=str, default='vina', help='which reward predictor to be used')

    # Multi-objective optimization parameters
    parser.add_argument('--multi_objective', action='store_true',default=True, help='enable multi-objective optimization with multiple molecular descriptors')
    parser.add_argument('--weight_docking', type=float, default=0.4, help='weight for docking score in multi-objective optimization')
    parser.add_argument('--weight_qed', type=float, default=0.2, help='weight for QED (drug-likeness) in multi-objective optimization')
    parser.add_argument('--weight_sa', type=float, default=0.15, help='weight for SA score (synthetic accessibility) in multi-objective optimization')
    parser.add_argument('--weight_logp', type=float, default=0.1, help='weight for LogP in multi-objective optimization')
    parser.add_argument('--weight_tpsa', type=float, default=0.1, help='weight for TPSA in multi-objective optimization')
    parser.add_argument('--weight_mw', type=float, default=0.05, help='weight for molecular weight in multi-objective optimization')
    parser.add_argument('--normalize_final_rewards', action='store_true', help='normalize final combined rewards to similar range as docking scores')

    parser.add_argument('--state_dim', type=int, default=256)
    parser.add_argument('--t_dim', type=int, default=300, help='the number of used templates')
    parser.add_argument('--act_dim', type=int, default=256)

    parser.add_argument('--tau', type=float, default=0.005)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--action_noise', type=float, default=0.1)
    parser.add_argument('--policy_noise', type=float, default=0.2)
    parser.add_argument('--policy_noise_clip', type=float, default=0.2)
    parser.add_argument('--temp', type=float, default=1.0, help='the temperature for gumbel softmax')

    parser.add_argument('--delay_time', type=int, default=2)
    parser.add_argument('--max_size', type=int, default=1e6)
    parser.add_argument('--batch_size', type=int, default=128)
    args = parser.parse_args()

    # Process multi-objective optimization weights
    if args.multi_objective:
        args.objective_weights = {
            'docking': args.weight_docking,
            'qed': args.weight_qed,
            'sa_score': args.weight_sa,
            'logp': args.weight_logp,
            'tpsa': args.weight_tpsa,
            'mol_weight': args.weight_mw
        }
        print("Multi-objective optimization enabled with weights:")
        for key, value in args.objective_weights.items():
            print(f"  {key}: {value}")
    else:
        print("Single-objective optimization (docking only)")

    model_dir = os.path.join(args.ckpt_dir, 'TD3_model')
    target_model_dir = os.path.join(args.ckpt_dir, 'TD3_target_model')
    create_dir(model_dir)
    create_dir(target_model_dir)
    timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime())

    docking_config = get_docking_config_for_vina(args.receptor_file)
    predictor = DockingVina(docking_config)

    env = SynthesisEnv()
    # with open('data/matched_bbs.txt', 'r') as f:
    #     starting_smi = [l.strip() for l in f.readlines()]
    #     print(len(starting_smi))
    # with open('data/rxn_set_filter.txt', 'r') as f:
    #     rxns = [l for l in f.readlines()]
    #     args.t_dim = len(rxns)

    with open(args.match_brick_txt, 'r') as f:
        starting_smi = [l.strip() for l in f.readlines()]
        print(len(starting_smi))
    with open(args.match_rules, 'r') as f:
        rxns = [l for l in f.readlines()]
        args.t_dim = len(rxns)

    env.init(args, start_smis=starting_smi, predictor=predictor, max_action=args.max_action)
    td3 = TD3(env, state_dim=args.state_dim, t_dim=args.t_dim, action_dim=args.act_dim,
                ckpt_dir=args.ckpt_dir, gamma=args.gamma, tau=args.tau, action_noise=args.action_noise,
                policy_noise=args.policy_noise, policy_noise_clip=args.policy_noise_clip,
                delay_time=args.delay_time, max_size=int(args.max_size), batch_size=args.batch_size,
                max_episodes=args.max_episodes, max_action=args.max_action, temperature=args.temp)
    td3.train(timestamp)
    #td3.resume_train(timestamp,resume_ep=6200)
    env.close()
