import pickle
import numpy as np
import pandas as pd
import random
import gym
import copy
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem import QED
try:
    from rdkit.Contrib.SA_Score import sascorer
    SA_AVAILABLE = True
    print("SA_Score module loaded successfully")
except ImportError:
    SA_AVAILABLE = False
    print("Warning: SA_Score not available, using alternative SA score calculation")
    sascorer = None
from data_utils import ReactionSet
from utils import get_reaction_mask, get_available_list, search_with_tanimoto, get_morgen_fingerprint


def get_rewards(args, predictor, smiles):
    """
    Calculate rewards for generated molecules.

    Args:
        args: Command line arguments containing predictor configuration
        predictor: Reward predictor object (e.g., DockingVina)
        smiles: List of SMILES strings to evaluate

    Returns:
        numpy array of reward scores
    """
    if args.predictor == 'vina':
        docking_reward = - np.array(predictor.predict(smiles))

        # Check if multi-objective optimization is enabled
        if hasattr(args, 'multi_objective') and args.multi_objective:
            # Calculate molecular descriptors
            descriptors = calculate_molecular_descriptors(smiles)

            # Set default weights if not provided
            weights = getattr(args, 'objective_weights', {})
            default_weights = {
                'docking': 0.4,      # Primary: docking score
                'qed': 0.2,          # Drug-likeness
                'sa_score': 0.15,    # Synthetic accessibility
                'logp': 0.1,         # Lipophilicity
                'tpsa': 0.1,         # Polar surface area
                'mol_weight': 0.05   # Molecular weight
            }

            # Merge user-provided weights with defaults
            for key, value in default_weights.items():
                if key not in weights:
                    weights[key] = value

            # Combine rewards using multi-objective approach
            combined_rewards = combine_multi_objective_rewards(docking_reward, descriptors, weights)

            # Optional: Normalize final rewards
            if hasattr(args, 'normalize_final_rewards') and args.normalize_final_rewards:
                min_val, max_val = np.min(combined_rewards), np.max(combined_rewards)
                if max_val - min_val > 1e-8:
                    combined_rewards = (combined_rewards - min_val) / (max_val - min_val)
                    # Scale back to similar range as original docking rewards
                    combined_rewards = combined_rewards * np.std(docking_reward) + np.mean(docking_reward)

            return combined_rewards
        else:
            # Traditional single-objective docking only
            return docking_reward
    else:
        # Placeholder for future predictor types
        raise NotImplementedError(f"Predictor type '{args.predictor}' not implemented")

def get_mw(mol):
    return round(ExactMolWt(mol), 2)

def calculate_molecular_descriptors(smiles_list):
    """
    Calculate multiple molecular descriptors for a list of SMILES strings.

    Args:
        smiles_list: List of SMILES strings

    Returns:
        dict: Dictionary containing descriptor values for each SMILES
    """
    descriptors = {
        'qed': [],
        'sa_score': [],
        'logp': [],
        'tpsa': [],
        'num_hbd': [],
        'num_hba': [],
        'num_rotatable_bonds': [],
        'mol_weight': []
    }

    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                # Set default values for invalid SMILES
                descriptors['qed'].append(0.0)
                descriptors['sa_score'].append(10.0)  # Poor SA score
                descriptors['logp'].append(-5.0)
                descriptors['tpsa'].append(0.0)
                descriptors['num_hbd'].append(0)
                descriptors['num_hba'].append(0)
                descriptors['num_rotatable_bonds'].append(0)
                descriptors['mol_weight'].append(0.0)
                continue

            # Calculate QED (Quantitative Estimate of Drug-likeness)
            qed_score = QED.qed(mol)
            descriptors['qed'].append(qed_score)

            # Calculate SA (Synthetic Accessibility) Score
            if SA_AVAILABLE and sascorer is not None:
                try:
                    sa_score = sascorer.calculateScore(mol)
                except Exception as e:
                    print(f"SA_Score calculation failed: {e}, using alternative")
                    sa_score = estimate_sa_score(mol)
            else:
                # Use alternative SA score calculation
                sa_score = estimate_sa_score(mol)
            descriptors['sa_score'].append(sa_score)

            # Calculate Lipinski descriptors
            descriptors['logp'].append(Descriptors.MolLogP(mol))
            descriptors['tpsa'].append(Descriptors.TPSA(mol))
            descriptors['num_hbd'].append(Descriptors.NumHDonors(mol))
            descriptors['num_hba'].append(Descriptors.NumHAcceptors(mol))
            descriptors['num_rotatable_bonds'].append(Descriptors.NumRotatableBonds(mol))
            descriptors['mol_weight'].append(ExactMolWt(mol))

        except Exception as e:
            print(f"Error calculating descriptors for {smi}: {e}")
            # Set default values for errors
            descriptors['qed'].append(0.0)
            descriptors['sa_score'].append(10.0)
            descriptors['logp'].append(-5.0)
            descriptors['tpsa'].append(0.0)
            descriptors['num_hbd'].append(0)
            descriptors['num_hba'].append(0)
            descriptors['num_rotatable_bonds'].append(0)
            descriptors['mol_weight'].append(0.0)

    return descriptors

def estimate_sa_score(mol):
    """
    Simple SA score estimation when sascorer is not available.
    Higher score means harder to synthesize.
    """
    # Simple heuristic based on molecular weight and complexity
    mw = ExactMolWt(mol)
    num_rings = rdMolDescriptors.CalcNumRings(mol)
    num_aromatic = rdMolDescriptors.CalcNumAromaticRings(mol)

    # Base score increases with molecular weight
    score = min(mw / 50, 8.0)  # Scale MW to 0-8 range

    # Add complexity penalties
    score += num_rings * 0.5
    score += num_aromatic * 0.3

    # Cap at 10
    return min(score, 10.0)

def normalize_rewards(reward_dict, normalization_method='min_max'):
    """
    Normalize rewards to combine them properly.

    Args:
        reward_dict: Dictionary of reward arrays
        normalization_method: 'min_max', 'z_score', or 'none'

    Returns:
        dict: Normalized rewards
    """
    normalized = {}

    for key, values in reward_dict.items():
        values = np.array(values)

        if normalization_method == 'min_max':
            # Min-max normalization to [0, 1]
            min_val, max_val = np.min(values), np.max(values)
            if max_val - min_val > 1e-8:
                normalized[key] = (values - min_val) / (max_val - min_val)
            else:
                normalized[key] = np.zeros_like(values)

        elif normalization_method == 'z_score':
            # Z-score normalization
            mean_val, std_val = np.mean(values), np.std(values)
            if std_val > 1e-8:
                normalized[key] = (values - mean_val) / std_val
            else:
                normalized[key] = np.zeros_like(values)

        else:  # 'none'
            normalized[key] = values

    return normalized

def combine_multi_objective_rewards(docking_rewards, descriptors, weights):
    """
    Combine multiple reward components using weighted sum approach.

    Args:
        docking_rewards: Array of docking scores (already negated)
        descriptors: Dictionary of molecular descriptors
        weights: Dictionary of weights for each component

    Returns:
        np.array: Combined rewards
    """
    # Start with docking rewards as the base
    combined = weights.get('docking', 0.5) * docking_rewards

    # Add QED reward (higher is better, so we use positive weight)
    if 'qed' in weights:
        combined += weights['qed'] * np.array(descriptors['qed'])

    # Add SA reward (lower SA score is better, so we invert it)
    if 'sa_score' in weights:
        # Normalize SA score: 10 (worst) -> 0, 1 (best) -> 1
        sa_normalized = 1.0 - (np.array(descriptors['sa_score']) - 1.0) / 9.0
        sa_normalized = np.clip(sa_normalized, 0.0, 1.0)
        combined += weights['sa_score'] * sa_normalized

    # Add LogP reward (optimal range 1-3)
    if 'logp' in weights:
        logp_vals = np.array(descriptors['logp'])
        # Gaussian-like reward centered around 2.0
        logp_reward = np.exp(-((logp_vals - 2.0) ** 2) / 2.0)
        combined += weights['logp'] * logp_reward

    # Add TPSA reward (optimal range 20-130 Å² for oral bioavailability)
    if 'tpsa' in weights:
        tpsa_vals = np.array(descriptors['tpsa'])
        # Reward function that favors TPSA in the optimal range
        tpsa_reward = np.where(
            (tpsa_vals >= 20) & (tpsa_vals <= 130),
            1.0,
            np.exp(-np.minimum(np.abs(tpsa_vals - 20), np.abs(tpsa_vals - 130)) / 20.0)
        )
        combined += weights['tpsa'] * tpsa_reward

    # Add molecular weight penalty/reward (optimal range 150-500)
    if 'mol_weight' in weights:
        mw_vals = np.array(descriptors['mol_weight'])
        # Penalty for too small or too large molecules
        mw_reward = np.where(
            (mw_vals >= 150) & (mw_vals <= 500),
            1.0,
            np.exp(-np.minimum(np.abs(mw_vals - 150), np.abs(mw_vals - 500)) / 100.0)
        )
        combined += weights['mol_weight'] * mw_reward

    return combined

class SynthesisEnv(gym.Env):
    metadata = {'render.modes': ['human']}
    
    def init(self, args, start_smis, predictor, max_action=5):    
        # init smi
        self.args = args
        self.state_dim = args.state_dim
        self.mol_mw = 500
        # with open(self.args.match_brick_pkl, 'rb') as file:
        #     self.bb_emb = pickle.load(file)
        self.bb_emb = np.load(self.args.match_brick_npy)
        self.building_blocks = [line.strip() for line in open(self.args.match_brick_txt, 'r')]
        self.bb_dict = {self.building_blocks[i]: i for i in range(len(self.building_blocks))}
        
        rxn_set = ReactionSet()
        rxn_set.load(args.rule_json_path)
        self.rxns = rxn_set.rxns
        self.rxn_class = len(self.rxns)
        print('rxn num', self.rxn_class)
        self.reward_predictor = predictor
        
        self.cand_smiles = start_smis
        self.starting_smi = random.choice(self.cand_smiles)
        self.smi = self.starting_smi 
        self.mol_recent = Chem.MolFromSmiles(self.smi)
        self.rxn_mask = get_reaction_mask(self.smi, self.rxns)  # 只有0，1 能和不能反应
        
        self.max_action = max_action
        self.counter = 0
        self.smiles_list = []
        
    def seed(self,seed):
        np.random.seed(seed=seed)
        random.seed(seed)
    
    def step(self, ob, act, rxn_hot):
        ob_ = {'smi': None, 'ecfp': get_morgen_fingerprint(None, self.state_dim)}
        reward = 0.0
        done = False
        info = []
        self.smi_old = ob['smi']
        
        rxn_id = np.argmax(rxn_hot)    
        select_rxn = self.rxns[rxn_id]
                
        if self.counter >= self.max_action: 
            done = True
            print('counter >= max action {}'.format(self.max_action))
            
        if get_mw(self.mol_recent) > self.mol_mw:
            done = True
            print('molecule weight > max mw')
            
        if not done:
            if select_rxn.num_reactant == 1: 
                flag = select_rxn.is_reactant_first(self.mol_recent)
                if flag:
                    product = select_rxn.run_reaction([self.mol_recent, None])
                    if product:
                        reward = get_rewards(self.args, self.reward_predictor, [product])[0]
                        if reward < 0:
                            print('reward is None')
                            self.mol_recent = None
                            done = True
                        else:
                            ob_.update(self.get_observation(product))
                            self.mol_recent = Chem.MolFromSmiles(product)
                            if get_mw(self.mol_recent) > self.mol_mw:
                                print('product molecule weight > max mw')
                                self.mol_recent = None
                                done = True
                            else:
                                # info[str(self.counter)] = [self.smi_old, str(rxn_id), None, product, str(reward)]
                                info = [self.smi_old, str(rxn_id), None, product, str(reward)]
                                self.counter += 1
                                self.smiles_list.append(product)
                    else:
                        print('product is None')
                        self.mol_recent = None
                        done = True
                else:  
                    print('no match template')
                    self.mol_recent = None
                    done = True
            else: 
                f1 = select_rxn.is_reactant_first(self.mol_recent)
                f2 = select_rxn.is_reactant_second(self.mol_recent)
                if f1 and (not f2):
                    tid = 0
                elif (not f1) and f2:
                    tid = 1
                else:
                    print('no match template')
                    self.mol_recent = None
                    done = True
                    return ob_, reward, done, info
                cand_r2s = self.get_valid_reactants(tid, select_rxn, act)
                if cand_r2s:
                    products = self.forward_reaction(select_rxn, cand_r2s)
                    try:
                        rewards = get_rewards(self.args, self.reward_predictor, products)
                        print('rewards', rewards, len(rewards))
                        reward = rewards[np.argmax(rewards)]
                        if reward == -99.9:
                            print('all rewards were None')
                            self.mol_recent = None
                            done = True
                            return ob_, reward, done, info
                        r2_smi = cand_r2s[np.argmax(rewards)]
                        product = products[np.argmax(rewards)]  
                        ob_.update(self.get_observation(product))
                        self.mol_recent = Chem.MolFromSmiles(product) 
                        if get_mw(self.mol_recent) > self.mol_mw:
                            print('product molecule weight > max mw')
                            self.mol_recent = None
                            done = True
                        else:
                            # info[str(self.counter)] = [self.smi_old, str(rxn_id), r2_smi, product, str(reward)]
                            info = [self.smi_old, str(rxn_id), r2_smi, product, str(reward)]
                            self.counter += 1
                            self.smiles_list.append(product)
                    except Exception as e:
                        print(e)
                        self.mol_recent = None
                        done = True
                else:
                    print('no second reactant')
                    self.mol_recent = None
                    done = True

        return ob_, reward, done, info
    
    def reset(self, smile=None): 
        self.smiles_list = []
        if smile:
            self.smi = smile
        else:
            self.smi = random.choice(self.cand_smiles)
        self.smiles_list.append(self.smi)
        self.counter = 0
        self.mol_recent = Chem.MolFromSmiles(self.smi)
        self.rxn_mask = get_reaction_mask(self.smi, self.rxns)
        a = np.array(self.rxn_mask)
        ob = self.get_observation(smi=self.smi)
        
        return ob
        
    def render(self, mode='human', close=False):
        return
    
    def get_observation(self, smi):
        ob = {}
        
        if smi:
            ecfp = get_morgen_fingerprint(smi, self.state_dim)
        else:
            mol = copy.deepcopy(self.mol)
            try:
                Chem.SanitizeMol(mol)
                smi = Chem.MolToSmiles(mol)
                ecfp = get_morgen_fingerprint(smi, self.state_dim)
            except:
                smi = None
                ecfp = None
        
        ob['smi'] = smi
        ob['ecfp'] = ecfp

        return ob
    
    def get_valid_reactants(self, tid, rxn, query_emb):
        available = get_available_list(tid, rxn) 
        try:
            available = [self.bb_dict[available[i]] for i in range(len(available))]
        except KeyError as e:
            print(e)
            return []
        
        if len(available) == 0:
            print('length of available is 0.')
            return []
        else:
            temp_emb = self.bb_emb[available]
            ind = search_with_tanimoto(query_emb, temp_emb)
            cand_r2s = [self.building_blocks[available[idx]] for idx in ind]
            return cand_r2s
    
    def forward_reaction(self, rxn, cand_r2s):
        mol2s = [Chem.MolFromSmiles(cand) for cand in cand_r2s]
        products = []
        for mol2 in mol2s:
            prod = rxn.run_reaction([self.mol_recent, mol2])
            try:
                mprod = Chem.MolFromSmiles(prod)
                products.append(prod)
            except:
                products.append(None)
            
        return products