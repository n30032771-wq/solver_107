#!/bin/bash
cd /home/trong/PC/solver/sn107_analysis
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/2026-10-31T143400_0000_84.89 --grid 'min_base_quality_score=25,33,36' --ref B0 --parallel 3 --cpus 3 > typeB_chr11_mbq.log 2>&1
python3 sweep.py --round /home/trong/PC/SN_107_test/round_logs/round_data/round_180cf0d68bb83a79_86.80 --grid 'min_base_quality_score=25,33,36' --ref B0 --parallel 3 --cpus 3 > typeB_chr12_mbq.log 2>&1
