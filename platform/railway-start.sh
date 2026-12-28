#!/bin/sh
set -eu

: "${RAILWAY_PUBLIC_DOMAIN:?Create a Railway public domain before deployment}"
: "${RAILWAY_VOLUME_MOUNT_PATH:?Attach a persistent Railway volume before deployment}"

export SCENESEEK_PLATFORM_DATA="$RAILWAY_VOLUME_MOUNT_PATH"
export SCENESEEK_PUBLIC_URL="https://$RAILWAY_PUBLIC_DOMAIN"
export SCENESEEK_PUBLIC_SUBMIT_BIND=0.0.0.0
export SCENESEEK_PUBLIC_SUBMIT_PORT="${PORT:-8080}"
export SCENESEEK_FFMPEG=/usr/bin/ffmpeg
exec node server.mjs
