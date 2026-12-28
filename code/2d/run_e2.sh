#!/bin/bash
cd /workspace/d1p_2d
mkdir -p e2out logs
for m in orth skew; do
  for l in bj grad; do
    nohup python3 e2.py --mesh "$m" --lim "$l" --nr 24 --nth 72 --r1 1.2 \
      --minf 0.9 --alpha 0 --nsteps 12000 --mmax 64 --out e2out \
      > "logs/${m}_${l}.log" 2>&1 &
  done
done
sleep 3
ls -l logs/
