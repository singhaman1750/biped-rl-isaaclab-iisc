#!/bin/bash
# Reruns of A, B, D on the MJCF the run trained on, see --copt_design_xml.
set -u
cd /workspace/isaaclab
mkdir -p /tmp/c0path && ln -sfn /workspace/isaaclab/biped/design_generator /tmp/c0path/design_generator
export PYTHONPATH=/workspace/isaaclab/biped/co_optimisation:/tmp/c0path
L=/workspace/isaaclab/logs/rsl_rl/quadruped_copt
BASE="--task Isaac-Quadruped-Copt-MoRAL-Rough-Play-v0 --video --seed 42 --enable_cameras --headless --device cuda:0 --policy-type COPT-MORAL --num_envs 32"
FIX="--video_length 1000 --fixed_command 0.6 0 0 --flat_terrain"
DEF="--video_length 3000"
run() {
  local name=$1 run=$2 ckpt=$3 flag=$4 xml=$5 cond=$6 sub=$7
  echo "=== $name start $(date -u +%H:%M:%S)"
  ./isaaclab.sh -p biped/scripts/rsl_rl/play.py $BASE --checkpoint_path $L/$run/$ckpt $flag --copt_design_xml $xml $cond
  echo "=== $name exit $? $(date -u +%H:%M:%S)"
  local d=$L/$run/$sub
  [ -d $d/data/42 ] && mv $d/data/42 $d/data/42_$name
  [ -d $d/videos/play/42 ] && mv $d/videos/play/42 $d/videos/play/42_$name
  [ -d $d/copt_usds ] && mv $d/copt_usds $d/copt_usds_$name
}
run A2_flat06 2026-10-26_04-55-55 model_18000.pt --copt_best_design /workspace/isaaclab/logs/rsl_rl/quadruped_copt/2026-10-26_04-55-55/copt_usds/gen_0044/individual_0009.xml "$FIX" best_design/model_18000
run B2_flat06 2026-10-26_04-55-55 model_18000.pt --copt_baseline_design /workspace/isaaclab/logs/rsl_rl/quadruped_copt/2026-10-26_04-55-55/copt_usds/gen_0000/individual_0009.xml "$FIX" baseline_design/model_18000
run D2_sampled 2026-10-26_04-55-55 model_18000.pt --copt_best_design /workspace/isaaclab/logs/rsl_rl/quadruped_copt/2026-10-26_04-55-55/copt_usds/gen_0044/individual_0009.xml "$DEF" best_design/model_18000
echo "=== all done"
