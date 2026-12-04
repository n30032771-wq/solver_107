#!/bin/bash
cd /home/trong/PC/solver/sn107_analysis
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-27T154600_0000_92.32 --plan first_pass --only 'B0,mbq=29' --parallel 2 --cpus 3 > holdout_chr18_a.log 2>&1 &
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-27T154600_0000_92.32 --base 'min_base_quality_score=20' --plan first_pass --only 'mbq=20' --parallel 1 --cpus 3 > holdout_chr18_b.log 2>&1 &
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-27T154600_0000_92.32 --base 'min_base_quality_score=10;contamination_fraction_to_filter=0.0' --grid 'pcr_indel_model=CONSERVATIVE;dont_use_soft_clipped_bases=false' --parallel 1 --cpus 3 > holdout_chr18_c.log 2>&1 &
wait
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-31T143400_0000_84.89 --plan first_pass --only 'B0,pcr=CONSERVATIVE,nosc=F,contam=0' --parallel 3 --cpus 3 > holdout_chr11_a.log 2>&1 &
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-31T143400_0000_84.89 --base 'min_base_quality_score=20' --plan first_pass --only 'mbq=20' --parallel 1 --cpus 3 > holdout_chr11_b.log 2>&1 &
wait
