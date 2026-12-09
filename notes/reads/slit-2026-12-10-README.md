# slit-2026-12-10.csv の列（蒲郡G1準優 12/10 9〜11R、18人）

- race, lane（号艇）, course_planned（想定進入＝枠なり。10R⑥守田は前づけの可能性あり）, racer, racer_no
- pos_boatlen / pos_m: 想定スリット位置。そのレースで最も後ろの艇を0とした前方向の距離（艇身／m）。直近1年・全場で同じレースの隣の艇と付けた（付けられた）スタート差の平均を内から積み上げ、時速80km（22.2m/秒）・1艇身3mで換算
- adj_sec: 今節の調子・直近90日・F持ちによる補正（秒、−ほど速くなる）。過去62万走の回帰（scripts/analysis/slit_form.py）: 今節の偏差×0.153、直近90日の偏差×0.247、F持ち+0.0126秒
- f_mochi: 今期（2026-11-01〜）のF持ち ／ dev365・dev90・dev_meet: 全国のコース平均に対するST偏差（1年・90日・今節、−ほど速い）
- pos_boatlen は adj_sec を入れた後の位置
- nozoki_prob: 内隣の艇より0.05秒以上前に出る見込み（実際の回数から。1号艇は空）
- course_st_1y: 明日のコースでの平均ST（直近1年）／ st_1y・st_sd_1y: 全コースの平均と標準偏差 ／ st_90d ／ st_meet（今節）
- st_rank_avg: 明日のコースでの6艇中のST順位の平均 ／ st_top2_rate: 1〜2番手の割合 ／ nozoki_rate_own: そのコースで内隣を0.05秒以上のぞいた割合 ／ hekomi_rate: 両隣より0.05秒以上遅れた割合
- race_minus_exhibition_st: 本番ST−展示ST の平均（＋ほど展示の方が速い）／ waku_nari_rate: その枠のとき枠どおり入った割合
- f_count_1y, last_f, st_after_f（最後のF以降の平均ST。毒島は今期F持ち）
- straight_rank_1y / straight_rank_meet: 直線タイムの6艇中順位の平均（小さいほど伸びる）／ nobikaeshi_rate: ST4〜6番手なのに直線1〜2位だった割合
- motor_no, motor_straight_rank / motor_st_rank: そのモーターの蒲郡・現モーター期（2026-08-11〜）での直線順位・ST順位の平均（乗り手問わず）
- 艇の色: 1白 2黒 3赤 4青 5黄 6緑
