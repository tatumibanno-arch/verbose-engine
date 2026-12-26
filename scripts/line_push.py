"""LINE Messaging API の push だけを行う小さなモジュール（重い依存なし。GitHub Actions からも使う）。

環境変数:
  LINE_USER_ID        送り先（U から始まるID）。無ければ何もしない
  LINE_CHANNEL_TOKEN  チャネルアクセストークン（長期）。無い場合はネットワークシークレットで
                      api.line.me に Authorization を付ける設定を想定してヘッダー無しで送る
  LINE_CHANNEL_TOKEN_ALERT  締切前の知らせ（live_alert.py）専用のアカウント bantatu のトークン。
                      account="alert" のときに使い、無ければ LINE_CHANNEL_TOKEN を使う
                      （2026-12-26 Ban。知らせ＝bantatu、G1・SG などの手動送信＝ban に分ける）

送り先の user ID は、どちらのアカウントも同じプロバイダー ban の中なので同じ。
"""
from __future__ import annotations

import os

import requests

LINE_PUSH_URL = "https://api.line.me/v2/bot/message/push"
LINE_TEXT_MAX = 4900        # LINE のテキスト1通の上限は5000文字
LINE_MESSAGES_MAX = 5       # push 1回で送れるのは5通まで


def chunks(text: str, size: int = LINE_TEXT_MAX) -> list[str]:
    """行の途中で切らずに size 文字以内に分ける。"""
    out, cur = [], ""
    for line in text.split("\n"):
        if cur and len(cur) + 1 + len(line) > size:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


def send_line(text: str, account: str = "default") -> bool:
    """送れたら True。LINE_USER_ID が無ければ False。失敗は例外。
    account="alert" は締切前の知らせ用（LINE_CHANNEL_TOKEN_ALERT）。それ以外は LINE_CHANNEL_TOKEN。"""
    to = os.environ.get("LINE_USER_ID")
    if not to:
        return False
    parts = chunks(text)
    if len(parts) > LINE_MESSAGES_MAX:
        parts = parts[:LINE_MESSAGES_MAX - 1] + ["…長いので残りは notes/ を見てください"]
    headers = {"Content-Type": "application/json"}
    token = (os.environ.get("LINE_CHANNEL_TOKEN_ALERT") if account == "alert" else None) \
        or os.environ.get("LINE_CHANNEL_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.post(LINE_PUSH_URL, headers=headers, timeout=15,
                      json={"to": to, "messages": [{"type": "text", "text": t} for t in parts]})
    if r.status_code != 200:
        raise RuntimeError(f"LINE push failed: HTTP {r.status_code} {r.text[:200]}")
    return True


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="テキストファイルの中身を LINE に送る")
    ap.add_argument("--file", required=True)
    a = ap.parse_args()
    text = open(a.file, encoding="utf-8").read().strip()
    if not send_line(text):
        print("WARN: LINE_USER_ID が空なので送っていません", file=sys.stderr)
        sys.exit(1)
    print(f"LINE に送信しました: {a.file}")
