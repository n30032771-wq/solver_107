#!/bin/bash
cd /home/trong/PC/solver/sn107_analysis
run_round() {
  R=$1; T=$2
  python3 sweep.py --round $R --plan first_pass --only 'mbq=29' --parallel 1 --cpus 3 > typeA_${T}_c1.log 2>&1 &
  python3 sweep.py --round $R --base 'min_base_quality_score=20' --plan first_pass --only 'mbq=20,mbq=10,mbq=20_pcr=CONSERVATIVE' --parallel 3 --cpus 3 > typeA_${T}_c234.log 2>&1 &
  python3 sweep.py --round $R --base 'min_base_quality_score=10;contamination_fraction_to_filter=0.0' --grid 'pcr_indel_model=CONSERVATIVE;dont_use_soft_clipped_bases=false' --parallel 1 --cpus 3 > typeA_${T}_c5.log 2>&1 &
  wait
}
run_round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-28T023400_0000_92.48 chr18b &
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-27T154600_0000_92.32 --base 'min_base_quality_score=20' --plan first_pass --only 'mbq=10,mbq=20_pcr=CONSERVATIVE' --parallel 2 --cpus 3 > typeA_chr18a_c34.log 2>&1 &
wait
run_round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-27T181000_0000_83.81 chr22b
