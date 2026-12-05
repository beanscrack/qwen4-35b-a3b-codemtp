# cardlock.sh -- serialize the campaign's queue scripts on ONE card.
# Source it, then: card_acquire LABEL || exit 3; trap card_release EXIT
#
# WHY: every queue script gated on "no other bash p6q*.sh process is alive". That serializes a chain of
# two, but as soon as three or more queues are staged at once they all wait on each other and NOTHING
# starts (observed 2026-11-08 22:52 with v5 running and v7/v8/v9/v11 all staged -- a real deadlock, not
# a slow start). A lock directory is the correct mechanism: mutual exclusion, not "everyone else exited".
# Stale locks are stolen when the owner PID is gone (queues get killed by the operator mid-campaign).
LOCKDIR=${CARDLOCK:-/tmp/gpu-card.lock}
CLOG=/tmp/gpu-card.log

card_acquire(){ local lab=${1:-queue} prio=${2:-50} t0; t0=$(date +%s)
  local tag; tag="$(printf '%03d' "$prio")-$lab"
  mkdir -p "$LOCKDIR/wait" 2>/dev/null; : > "$LOCKDIR/wait/$tag"
  echo "$(date -u +%FT%TZ) [cardlock] $lab (prio $prio) queued for the card" >> "$CLOG"
  while :; do
    # lowest-PRIO waiter takes the lock, so launch order/intent survives a simultaneous release
    local low; low=$(ls "$LOCKDIR/wait" 2>/dev/null | sort | head -1)
    if [ "$low" = "$tag" ] && mkdir "$LOCKDIR/holder" 2>/dev/null; then
      low=$(ls "$LOCKDIR/wait" 2>/dev/null | sort | head -1)
      if [ "$low" = "$tag" ]; then
        rm -f "$LOCKDIR/wait/$tag"
        echo "$$ $lab $(date -u +%FT%TZ)" > "$LOCKDIR/holder/owner"
        echo "$(date -u +%FT%TZ) [cardlock] $lab acquired the card (pid $$, prio $prio)" >> "$CLOG"
        return 0
      fi
      rmdir "$LOCKDIR/holder" 2>/dev/null
    fi
    local op; op=$(awk '{print $1}' "$LOCKDIR/holder/owner" 2>/dev/null)
    if [ -n "$op" ] && ! kill -0 "$op" 2>/dev/null 2>&1; then
      echo "$(date -u +%FT%TZ) [cardlock] $lab stealing stale lock from dead pid $op" >> "$CLOG"
      rm -f "$LOCKDIR/holder/owner"; rmdir "$LOCKDIR/holder" 2>/dev/null; continue
    fi
    if [ $(( $(date +%s) - t0 )) -ge 28800 ]; then
      rm -f "$LOCKDIR/wait/$tag"
      echo "$(date -u +%FT%TZ) [cardlock] $lab gave up after 8h in the queue" >> "$CLOG"; return 1
    fi
    sleep 30
  done; }

card_release(){ local op; op=$(awk '{print $1}' "$LOCKDIR/holder/owner" 2>/dev/null)
  if [ "$op" = "$$" ]; then
    echo "$(date -u +%FT%TZ) [cardlock] card released by $$ ($(awk '{print $2}' "$LOCKDIR/holder/owner" 2>/dev/null))" >> "$CLOG"
    rm -f "$LOCKDIR/holder/owner"; rmdir "$LOCKDIR/holder" 2>/dev/null
  fi; }
