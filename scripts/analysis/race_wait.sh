#!/bin/bash
# race_wait.sh YYYYMMDD JCD RNO HH:MM  展示とオリ展を待って（締切5分前で打ち切り）、採点・今節ST・オッズを出す
cd "$(dirname "$0")/../.."; D=$1; J=$2; R=$3; RR=$(printf %02d $R); END=$(( $(TZ=Asia/Tokyo date -d "$D $4" +%s) - 300 )); O=data/web_cache/live_${D}_${J}_$RR.txt
while [ $(date +%s) -lt $END ]; do
  if curl -s -m 15 "https://race.boatcast.jp/txt/$J/bc_oriten_${D}_${J}_$RR.txt" | head -c 5 | grep -q "data="; then
    timeout 60 python scripts/analysis/race_score.py live --date $D --jcd $J --rno $R > $O 2>&1; grep -q "オリ展あり 展示あり" $O && break
  fi; sleep 20; done
(timeout 60 python scripts/analysis/race_score.py live --date $D --jcd $J --rno $R > $O 2>&1) & (timeout 40 python scripts/analysis/race_now.py --jcd $J --rno $R --date $D | grep "市場\|頭[1-6]:" > $O.odds) & (timeout 60 python scripts/analysis/meet_st.py --jcd $J --from ${5:-$D} --date $D --rno $R > $O.st) & (timeout 60 python scripts/analysis/motor_mark.py --jcd $J --from ${5:-$D} --date $D --rno $R > $O.mk 2>&1) & (timeout 60 python scripts/analysis/exh_adj.py --jcd $J --from ${5:-$D} --date $D --rno $R > $O.adj 2>&1) & wait
TZ=Asia/Tokyo date +%T; grep -v "^妙味順" $O; cat $O.adj $O.odds $O.st $O.mk
