# model_score_10.7
-----------------------------------------
| rollout/                |             |
|    ep_len_mean          | 1e+03       |
|    ep_rew_mean          | 4.1         |
| time/                   |             |
|    fps                  | 21          |
|    iterations           | 30          |
|    time_elapsed         | 11067       |
|    total_timesteps      | 240000      |
| train/                  |             |
|    approx_kl            | 0.010022168 |
|    clip_fraction        | 0.0937      |
|    clip_range           | 0.2         |
|    entropy_loss         | 0.0698      |
|    explained_variance   | 0.938       |
|    learning_rate        | 3e-05       |
|    loss                 | -0.00597    |
|    n_updates            | 870         |
|    policy_gradient_loss | -0.0205     |
|    std                  | 0.265       |
|    value_loss           | 0.0496      |
-----------------------------------------
Evaluation: mean return -1.27, max return 7.82, mean checkpoints 9.2, max checkpoints 12


# model_30
python run_assignment.py train-bc-ppo --bc-policy tmp/bc_human_policy/policy.zip --max-steps 1000 --num-workers 32 --n-steps 1000 --batch-size 1000 --n-epochs 5 --timesteps 320000 --output-model tmp/bc_ppo_finetuned/model_30.zip
/opt/miniconda3/envs/aiar-rl-explore-gpu/bin/python Explore_PPO_SB3_finetune.py --bc-policy tmp/bc_human_policy/policy.zip --output-model tmp/bc_ppo_finetuned/model_30.zip --metadata-path tmp/bc_ppo_finetuned/metadata.json --timesteps 320000 --learning-rate 3e-05 --n-steps 1000 --batch-size 1000 --n-epochs 5 --gamma 0.99 --gae-lambda 0.95 --clip-range 0.2 --entropy-coeff 0.01 --vf-coef 0.5 --max-grad-norm 0.5 --num-workers 32 --vec-env auto --seed 0 --device auto --eval-episodes 5 --eval-steps 1000 --env-name 2d_checkpoint_exploration --reward-mode coverage --max-steps 1000 --spawn-mode random --spawn-index 0
Using cuda device
Initialized PPO policy weights from BC policy: tmp/bc_human_policy/policy.zip

------------------------------------------
| rollout/                |              |
|    ep_len_mean          | 1e+03        |
|    ep_rew_mean          | 2.66         |
| time/                   |              |
|    fps                  | 189          |
|    iterations           | 10           |
|    time_elapsed         | 1688         |
|    total_timesteps      | 320000       |
| train/                  |              |
|    approx_kl            | 0.0051695276 |
|    clip_fraction        | 0.0392       |
|    clip_range           | 0.2          |
|    entropy_loss         | -0.0312      |
|    explained_variance   | 0.88         |
|    learning_rate        | 3e-05        |
|    loss                 | 0.0285       |
|    n_updates            | 45           |
|    policy_gradient_loss | -0.00477     |
|    std                  | 0.275        |
|    value_loss           | 0.0784       |
------------------------------------------

Evaluation: mean return -3.45, max return 8.12, mean checkpoints 6.8, max checkpoints 12