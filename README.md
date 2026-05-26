We use the cryoSBI and NPE-PFN repositories in our package for experiments:
- clone https://github.com/flatironinstitute/cryoSBI.git in ./externals
- clone https://github.com/mackelab/npe-pfn.git in ./externals

# Data Generation
## Gaussian
uv run scripts/generate.data.py

uv run scripts/generate_data.py n_train=0 dim=2 n_obs=100 "misspec_scenarios=[{type: contamination_shift, levels: [1.0, 2.0, 3.0, 4.0, 5.0], fixed_epsilon: 0.2}]"


uv run scripts/generate_data.py -m n_train=0 dim=10,50,100,200 "misspec_scenarios=[{type: contamination, levels: [0.0, 0.3]}]"

uv run scripts/generate_data.py -m n_train=0 n_obs=10,50,200 "misspec_scenarios=[{type: contamination, levels: [0.0, 0.3]}]"

uv run scripts/generate_data.py n_train=0 dim=2 n_obs=100 "misspec_scenarios=[{type: contamination_shift, levels: [3.0], fixed_epsilon: 0.1}]"
uv run scripts/generate_data.py n_train=0 dim=2 n_obs=100 "misspec_scenarios=[{type: contamination_shift, levels: [3.0], fixed_epsilon: 0.2}]"
uv run scripts/generate_data.py n_train=0 dim=2 n_obs=100 "misspec_scenarios=[{type: contamination_shift, levels: [3.0], fixed_epsilon: 0.3}]"
uv run scripts/generate_data.py n_train=0 dim=2 n_obs=100 "misspec_scenarios=[{type: contamination_shift, levels: [3.0], fixed_epsilon: 0.5}]"

## OUP
uv run scripts/generate.data.py --config-name oup_config

## SIR
uv run scripts/generate.data.py --config-name sir_config

## Cyro-EM
uv run scripts/generate.data.py --config-name cyro_em_config
uv run scripts/generate.data.py n_train=0 --config-name cyro_em_config

# Training

## Gaussian
### NPE
uv run scripts/train.py -m --config-name gaussian_config \
    dim=2,10,50,100,200 \
    n_obs=100 \
    +method=npe

uv run scripts/train.py -m --config-name gaussian_config \
    dim=2 \
    n_obs=10,50,100,200 \
    +method=npe

### NNPE
uv run scripts/train.py -m --config-name gaussian_config \
    dim=2,10,50,100,200 \
    n_obs=100 \
    +method=npe_noisy

uv run scripts/train.py -m --config-name gaussian_config \
    dim=2 \
    n_obs=10,50,100,200 \
    +method=npe_noisy

### NPE-RS
uv run scripts/train.py --multirun \
    +method=npe_rs \
    +lambda_reg=0.1,1.0,5.0,10.0 \
    +misspec.type=none

uv run scripts/train.py -m \
    +method=npe_rs \
    +lambda_reg=0.1,1.0,5.0,10.0 \
    +misspec.type=contamination \
    +misspec.contamination_eps=0.1,0.2,0.3,0.5 \
    +misspec.contamination_shift=3.0

uv run scripts/train.py -m \
    +method=npe_rs \
    +lambda_reg=0.1,1.0,5.0,10.0 \
    +misspec.type=contamination \
    +misspec.contamination_eps=0.2 \
    +misspec.contamination_shift=1.0,2.0,3.0,4.0,5.0

## OUP
uv run scripts/train.py \
    --config-name oup_config \
    +method=npe

uv run scripts/train.py \
    --config-name oup_config \
    +method=npe_noisy

## SIR
uv run scripts/train.py \
    --config-name sir_config \
    +method=npe

uv run --no-sync scripts/train.py \
    --config-name cyro_em_config \
    +method=npe

## OC-SVM
uv run scripts/train_ocsvm.py --config-name=gaussian_config
uv run scripts/train_ocsvm.py --config-name=sir_config
uv run scripts/train_ocsvm.py --config-name=oup_config
uv run scripts/train_ocsvm.py --config-name=cyro_em_config

# Eval
uv run --no-sync scripts/benchmark.py 

uv run --no-sync scripts/benchmark.py --config-name oup_config

uv run --no-sync scripts/benchmark.py --config-name=oup_config

uv run --no-sync scripts/benchmark.py --config-name sir_config

uv run --no-sync scripts/benchmark.py --config-name cyro_em_config