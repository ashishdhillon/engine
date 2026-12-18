#!/bin/sh
# Syntax-check dure-mem.conf with `nginx -t` in a throwaway nginx container, laid out as the operator doc asks:
# the template in conf.d and the image's default site removed. Needs docker and openssl. The certificate is a
# self-signed one made for the check and deleted afterwards.
set -eu

NGINX_IMAGE="${NGINX_IMAGE:-nginx:1.28-alpine}"
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj "/CN=mem.example.com" \
    -keyout "$work/privkey.pem" -out "$work/fullchain.pem" 2>/dev/null

docker run --rm \
    -v "$here/dure-mem.conf:/etc/nginx/conf.d/dure-mem.conf:ro" \
    -v "$work:/etc/nginx/tls/mem.example.com:ro" \
    "$NGINX_IMAGE" sh -c 'rm /etc/nginx/conf.d/default.conf && nginx -t'
