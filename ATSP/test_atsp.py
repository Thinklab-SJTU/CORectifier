##########################################################################################
# Machine Environment Config

USE_CUDA = True
CUDA_DEVICE_NUM = 0


##########################################################################################
# Path Config

import os
import sys
import torch
import numpy as np
import random

os.chdir(os.path.dirname(os.path.abspath(__file__)))


##########################################################################################
# import

from ATSPTester import ATSPTester as Tester


##########################################################################################
# parameters

TEST_DATA = ('ATSP', 'uniform', 50)
NODES_NUM = TEST_DATA[-1]
NUM_AUG = 16
USE_TWO_OPT = True

WEIGHT_DICT = {('ATSP', 'uniform', 50): '../weights/atsp/atsp50.pt',
 ('ATSP', 'uniform', 100): '../weights/atsp/atsp100.pt',
 ('ATSP', 'uniform', 200): '../weights/atsp/atsp200.pt',
 ('ATSP', 'uniform', 500): '../weights/atsp/atsp500.pt'}

TEST_PATH_DICT = {
    ("ATSP", "uniform", 50): "../data/test/atsp/atsp50_uniform_lkh_1000_1.5545.txt",
    ("ATSP", "uniform", 100): "../data/test/atsp/atsp100_uniform_lkh_1000_1.5660.txt",
    ("ATSP", "uniform", 200): "../data/test/atsp/atsp200_uniform_lkh_1000_1.5647.txt",
    ("ATSP", "uniform", 500): "../data/test/atsp/atsp500_uniform_lkh_1000_1.5734.txt",
}

NUM_INSTANCES_DICT = {
    ('ATSP', 'uniform', 50): 2500,
    ('ATSP', 'uniform', 100): 2500,
    ('ATSP', 'uniform', 200): 100,
    ('ATSP', 'uniform', 500): 100,
}

env_params = {
    "test_type": TEST_DATA,
    "init_solver": "nn",
    "pos_embedding_dim": 256,
    "node_cnt": TEST_DATA[2],
    "pomo_size": NODES_NUM,
}

model_params = {
    "pos_embedding_dim": env_params["pos_embedding_dim"],
    "embedding_dim": 256,
    "sqrt_embedding_dim": 256**(1/2),
    "encoder_layer_num": 5,
    "qkv_dim": 16,
    "sqrt_qkv_dim": 16**(1/2),
    "head_num": 16,
    "logit_clipping": 10,
    "ff_hidden_dim": 512,
    "ms_hidden_dim": 16,
    "ms_layer1_init": (1/2)**(1/2),
    "ms_layer2_init": (1/16)**(1/2),
    "eval_type": "argmax",
}

tester_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'model_load': WEIGHT_DICT[TEST_DATA],
    'test_file': TEST_PATH_DICT[TEST_DATA],
    'augmentation_enable': True,
    'aug_factor': NUM_AUG,
    'use_2opt': USE_TWO_OPT,
    'num_instances': NUM_INSTANCES_DICT[TEST_DATA],
    'rectify_ratio': 0.1,
    'rectify_lens': 1,
    'rectify_iters': 1,
}

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

##########################################################################################
# main

def main():
    setup_seed(1234)

    _print_config()

    tester = Tester(env_params=env_params,
                    model_params=model_params,
                    tester_params=tester_params)
    tester.run()

def _print_config():
    print("[Test Config] Dataset:", TEST_DATA)
    print("[Test Config] Instances:", tester_params['num_instances'])
    print("[Test Config] Decoding:", model_params["eval_type"])
    print("[Test Config] N_Aug:", NUM_AUG)
    print("[Test Config] 2-OPT:", USE_TWO_OPT)
    print("[Test Config] Weight:", WEIGHT_DICT[TEST_DATA])


##########################################################################################

if __name__ == "__main__":
    main()
