"""知らせの表示名（Ban 2026-12-08「名前がわかりにくいから記録も含めてわかりやすく」）。
プログラム内の名前（lap・score…、ログの result 列の（score4）など）はそのまま。LINE・ban-log・board-all・報告に出すときだけこの名前にする。"""
NAMES = {
    "lap": "イン逃げA",     # ①頭 3連単1点（t3-lap-one-v1）
    "score": "イン逃げB",   # ①頭 3連単1点（t3-score-one-v1）
    "score4": "イン逃げC",  # ①頭 3連単1点（t3-score4-v1）
    "p6a": "2コース頭",     # ②頭 3連単1点（t3-p6-2head-v1）
    "p6b": "4コース頭",     # ④頭 3連単2点（t3-p6-4head-v1）
    "p6c": "3コース頭",     # ③頭 3連単1点（t3-p6-3head-v1）
    "tan4": "単勝",         # 単勝1点（ex141k-1-v1）
}
ORDER = list(NAMES)


def disp(key: str) -> str:
    """lap → イン逃げA。知らない名前（その4 ml など）はそのまま返す。表示名を渡してもそのまま。"""
    return NAMES.get(key.strip(), key.strip())
