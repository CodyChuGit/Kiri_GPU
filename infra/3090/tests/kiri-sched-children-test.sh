#!/bin/sh
# Unit test for bin/kiri-sched-children with a fake `docker` on PATH (no Kiri, no GPU, no root).
#   sh infra/3090/tests/kiri-sched-children-test.sh
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/stacks/lab"
# Fake docker: answers `ps -aq --filter X` from $tmp/ps.<filter>, records `rm -f ...` in $tmp/rm.log.
cat > "$tmp/bin/docker" <<'FAKE'
#!/bin/sh
d=$(dirname "$0")/..
if [ "$1" = ps ]; then f=$(echo "$4" | tr '/=^$?' '_____'); cat "$d/ps.$f" 2>/dev/null; exit 0; fi
if [ "$1" = rm ]; then shift 2; echo "$*" >> "$d/rm.log"; exit 0; fi
exit 1
FAKE
chmod +x "$tmp/bin/docker"
run() { PATH="$tmp/bin:$PATH" KIRI_STACKS="$tmp/stacks" sh "$here/bin/kiri-sched-children" "$@"; }
fail() { echo "FAIL: $*"; exit 1; }

# 1. nothing to remove: no docker rm call
run lab >/dev/null; [ ! -e "$tmp/rm.log" ] || fail "rm called with nothing to remove"
# 2. a parent-labelled child and two containers started by hand under the lease (runtime label), one listed twice
echo aaa > "$tmp/ps.label_dev.kiri.sched.parent_lab"
printf 'bbb\nccc\naaa\n' > "$tmp/ps.label_dev.kiri.sched.runtime_lab"
run lab >/dev/null
[ "$(tr ' ' '\n' < "$tmp/rm.log" | sort | tr '\n' ' ')" = "aaa bbb ccc " ] || fail "expected aaa bbb ccc once each, got: $(cat "$tmp/rm.log")"
# 3. another runtime's leftovers are not touched
rm -f "$tmp/rm.log"; printf 'zzz\n' > "$tmp/ps.label_dev.kiri.sched.runtime_other"
rm -f "$tmp"/ps.label_dev.kiri.sched.*_lab; run lab >/dev/null
[ ! -e "$tmp/rm.log" ] || fail "removed containers of another runtime: $(cat "$tmp/rm.log")"
# 4. bad stack names are refused
run ../x >/dev/null 2>&1 && fail "accepted ../x"; run '' >/dev/null 2>&1 && fail "accepted empty name"
echo "kiri-sched-children: 4/4 PASS"
