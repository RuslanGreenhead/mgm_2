#!/usr/bin/env bash
# Prepare the clean reference and the patched checkout at the pinned revision.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
revision="$(cat "$here/upstream.rev")"
upstream="$root/external/mgm-author"
patched="$root/external/mgm-author-ot"

mkdir -p "$root/external"
if [[ ! -e "$upstream" ]]; then
    git clone https://github.com/daniil-shlenskii/mgm.git "$upstream"
    git -C "$upstream" checkout --detach "$revision"
fi
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$revision" ||
      -n "$(git -C "$upstream" status --porcelain --untracked-files=no)" ]]; then
    echo "Expected a clean upstream checkout at $revision in $upstream" >&2
    exit 1
fi

if [[ ! -e "$patched" ]]; then
    git clone --no-hardlinks "$upstream" "$patched"
    git -C "$patched" checkout --detach "$revision"
fi
if [[ "$(git -C "$patched" rev-parse HEAD)" != "$revision" ]]; then
    echo "Patched checkout is at the wrong revision: $patched" >&2
    exit 1
fi

patch="$here/patches/mgm-pairing.patch"
if git -C "$patched" apply --reverse --check "$patch" 2>/dev/null; then
    echo "Integration patch already applied"
else
    git -C "$patched" apply --check "$patch"
    git -C "$patched" apply "$patch"
fi
cp "$here/coupling.py" "$patched/training/ot_coupling.py"
echo "Prepared author and OT checkouts at $revision"
