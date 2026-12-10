#!/usr/bin/env bash
# 安装 launchd 常驻服务
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="com.example.feishu-bot"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG_DIR="$HOME/Library/Logs/feishu-bot"

mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR"
sed -e "s|__ROOT__|$ROOT|g" -e "s|__LOGDIR__|$LOG_DIR|g" \
    "$ROOT/deploy/$LABEL.plist" > "$PLIST"
chmod 644 "$PLIST"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
launchctl kickstart -k "gui/$(id -u)/$LABEL"

echo "已安装并启动：$LABEL"
echo "日志：$LOG_DIR/{out,err}.log"
echo "状态：./botctl status"
