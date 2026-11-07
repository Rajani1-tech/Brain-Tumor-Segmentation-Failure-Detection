#!/bin/bash
echo "inhibit launches (want exactly 1): $(pgrep -fc 'systemd-inhibit.*03_train')"
echo "latest: $(tr '\r' '\n' < logs/train_unet3d_seed42.log | grep -av Warning | tail -1)"
echo "--- last epochs"
column -s, -t < results/unet3d_seed42/train_log.csv | cut -c1-150 | tail -4
