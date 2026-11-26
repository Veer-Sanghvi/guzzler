#!/usr/bin/env sh
# Re-render the README banner from the three.js scene in this folder.
# Needs: python3, node with Playwright (npx playwright), network for the pinned
# three@0.160.0 CDN import. Output: ../banner.png at 1280x400.
#
# The numbers on the tags are the training-median row of the reference split
# (train_test_split random_state=42) and the monotone model's prediction for
# it; regenerate them with:
#   ./.venv/bin/python assets/readme/scene/median_row.py
set -eu
cd "$(dirname "$0")"
python3 -m http.server 8799 --bind 127.0.0.1 >/dev/null 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
sleep 1
npx playwright screenshot --browser chromium --wait-for-selector '#host[data-ready]' \
  --viewport-size 1280,400 http://127.0.0.1:8799/ ../banner.png
echo "wrote $(cd .. && pwd)/banner.png"
