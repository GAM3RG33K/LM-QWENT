#!/bin/zsh
# Runs a heavy command under a watchdog that stops it before it can hurt the machine.
# usage: guarded_run.sh LOG MAX_MINUTES -- command args...
# Aborts (TERM, then KILL) when: free memory below 12%, swap use grows by more than 1.5 GB or passes 3.5 GB,
# less than 5 GB of disk is free, the CPU speed limit drops below 70% (thermal), the log has not grown for
# STALL_MINUTES (default 12), or MAX_MINUTES have passed. Keeps the Mac awake while it runs.
LOG=$1; MAXMIN=$2; shift 3
STALL=${STALL_MINUTES:-12}
swap_used() { sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used") {v=$(i+2); u=substr(v,length(v)); n=v+0; if(u=="G") n*=1024; printf "%d", n}}'; }   # MB
free_pct() { memory_pressure 2>/dev/null | awk '/free percentage/ {gsub("%","",$NF); print $NF}'; }
disk_free_gb() { df -g /System/Volumes/Data | awk 'NR==2 {print $4}'; }
speed_limit() { pmset -g therm 2>/dev/null | awk '/CPU_Speed_Limit/ {print $NF}'; }
SW0=$(swap_used); START=$(date +%s); : > "$LOG"
echo "guard: start $(date) swap0=${SW0}MB cmd: $*" >> "$LOG.guard"
nice -n 10 "$@" >> "$LOG" 2>&1 &
PID=$!
caffeinate -i -w $PID &
reason=""; LASTSZ=0; LASTCHG=$START; PEAKSW=$SW0; MINFREE=100
while kill -0 $PID 2>/dev/null; do
  sleep 5; NOW=$(date +%s)
  F=$(free_pct); [ -n "$F" ] && { [ "$F" -lt "$MINFREE" ] && MINFREE=$F; [ "$F" -lt 12 ] && reason="free memory ${F}%"; }
  S=$(swap_used); [ -n "$S" ] && { [ "$S" -gt "$PEAKSW" ] && PEAKSW=$S; [ $((S - SW0)) -gt 1536 ] && reason="swap grew to ${S}MB"; [ "$S" -gt 3584 ] && reason="swap ${S}MB"; }
  D=$(disk_free_gb); [ -n "$D" ] && [ "$D" -lt 5 ] && reason="disk free ${D}GB"
  L=$(speed_limit); [ -n "$L" ] && [ "$L" -lt 70 ] && reason="thermal CPU speed limit ${L}%"
  SZ=$(stat -f %z "$LOG"); [ "$SZ" != "$LASTSZ" ] && { LASTSZ=$SZ; LASTCHG=$NOW; }
  [ $((NOW - LASTCHG)) -gt $((STALL * 60)) ] && reason="no output for ${STALL} min (hang?)"
  [ $((NOW - START)) -gt $((MAXMIN * 60)) ] && reason="time limit ${MAXMIN} min"
  if [ -n "$reason" ]; then
    echo "guard: ABORT $(date): $reason" >> "$LOG.guard"; kill -TERM $PID; sleep 15; kill -KILL $PID 2>/dev/null; break
  fi
  [ $(( (NOW - START) % 60 )) -lt 5 ] && echo "guard: $(date +%T) free=${F}% swap=${S}MB disk=${D}GB limit=${L:-100}" >> "$LOG.guard"
done
wait $PID 2>/dev/null; RC=$?
echo "guard: end rc=$RC reason='${reason}' minfree=${MINFREE}% peakswap=${PEAKSW}MB elapsed=$(( $(date +%s) - START ))s" >> "$LOG.guard"
