#!/usr/bin/env bash
# Stop Flide (GLiDE-2B) and its shim: only these two units; 8094/8096 and 8098/8099 are untouched.
systemctl --user stop flide-glide-shim-8103.service flide-glide-8101.service 2>/dev/null; echo stopped
