cd /workspace/d1p_2d
python3 e1.py --nx 128 --lim minmod  --out e1out > e1out/log_128_minmod.txt 2>&1
python3 e1.py --nx 128 --lim vanleer --out e1out > e1out/log_128_vanleer.txt 2>&1
python3 e1.py --nx 256 --lim minmod  --out e1out --one-lu > e1out/log_256_minmod.txt 2>&1
echo ALLDONE
