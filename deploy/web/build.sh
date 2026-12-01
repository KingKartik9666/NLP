#!/bin/sh
# Render static-site build (Root Directory: deploy/web, Build Command: sh build.sh, Publish Directory: public).
# Copies the page into public/. If STANCE_API_URL is set in the Render dashboard, writes public/config.js
# from it; otherwise ships the committed config.js (edit it with the Modal API address and push).
set -eu
rm -rf public
mkdir public
cp index.html app.js style.css public/
if [ -n "${STANCE_API_URL:-}" ]; then
  url="${STANCE_API_URL%/}"
  case "$url" in
    https://*.modal.run) ;;
    *) echo "STANCE_API_URL must look like https://<workspace>--<app>-api.modal.run, got: $url" >&2; exit 1 ;;
  esac
  case "$url" in
    *[\"\'\\\<\>\ ]*) echo "STANCE_API_URL contains a character that is not allowed in a URL" >&2; exit 1 ;;
  esac
  printf 'window.STANCE_API_URL = "%s";\n' "$url" > public/config.js
else
  cp config.js public/config.js
fi
echo "public/config.js:"
cat public/config.js
