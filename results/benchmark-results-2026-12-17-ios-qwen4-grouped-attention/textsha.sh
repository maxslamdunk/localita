#!/bin/zsh
# SHA-256 (first 16 hex) of each harness log's generated text: the quoted
# `text` chunks, joined without separators, so chunking cannot change it.
for f in "$@"; do
  printf '%s %s\n' "$(awk '/^\[[^]]*\] text "/{sub(/^\[[^]]*\] text /,""); printf "%s", $0}' $f | shasum -a 256 | cut -c1-16)" ${f:t}
done
