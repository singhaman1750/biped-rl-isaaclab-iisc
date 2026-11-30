#!/bin/bash
# C0 replays of context/quadruped_copt_gait_improvement.md section 7.1, run inside isaac-lab-base-shreyas-gpu0.
set -u
cd /workspace/isaaclab
mkdir -p /tmp/c0path && ln -sfn /workspace/isaaclab/biped/design_generator /tmp/c0path/design_generator
export PYTHONPATH=/workspace/isaaclab/biped/co_optimisation:/tmp/c0path
L=/workspace/isaaclab/logs/rsl_rl/quadruped_copt
BASE="--task Isaac-Quadruped-Copt-MoRAL-Rough-Play-v0 --video --seed 42 --enable_cameras --headless --device cuda:0 --policy-type COPT-MORAL --num_envs 32"
FIX="--video_length 1000 --fixed_command 0.6 0 0 --flat_terrain"
DEF="--video_length 3000"
run() {  # name run ckpt design_flag cond_args out_subdir
  local name=$1 run=$2 ckpt=$3 flag=$4 cond=$5 sub=$6
  echo "=== $name start $(date -u +%H:%M:%S)"
  ./isaaclab.sh -p biped/scripts/rsl_rl/play.py $BASE --checkpoint_path $L/$run/$ckpt $flag $cond
  echo "=== $name exit $? $(date -u +%H:%M:%S)"
  local d=$L/$run/$sub
  [ -d $d/data/42 ] && mv $d/data/42 $d/data/42_$name
  [ -d $d/videos/play/42 ] && mv $d/videos/play/42 $d/videos/play/42_$name
}
run A_flat06 2026-10-26_04-55-55 model_18000.pt --copt_best_design "$FIX" best_design/model_18000
run B_flat06 2026-10-26_04-55-55 model_18000.pt --copt_baseline_design "$FIX" baseline_design/model_18000
run C_flat06 2026-11-25_07-05-47 model_2399.pt --copt_baseline_design "$FIX" baseline_design/model_2399
run D_sampled 2026-10-26_04-55-55 model_18000.pt --copt_best_design "$DEF" best_design/model_18000
run E_sampled 2026-11-25_07-05-47 model_2399.pt --copt_baseline_design "$DEF" baseline_design/model_2399
echo "=== all done"
