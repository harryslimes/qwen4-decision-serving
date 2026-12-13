#!/usr/bin/env bash
# Stop the decision model and its shim (only these two units).
systemctl --user stop qwen4-decision-shim-8094.service qwen4-decision-8096.service 2>/dev/null; echo stopped
