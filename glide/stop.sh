#!/usr/bin/env bash
# Stop GLiDE-2B and its shim (only these two units; the Qwen4 decision server is untouched).
systemctl --user stop glide-decision-shim-8099.service glide-decision-8098.service 2>/dev/null; echo stopped
