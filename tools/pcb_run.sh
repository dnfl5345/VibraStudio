# One shot on both PCs: pcb_shot.py (this PC) and the RDI camera laptop through \\192.168.0.161\RDI_share.
# usage: PCB_CTRL=dir PCB_OUT=D:/PCB_test/yyyymmdd bash tools/pcb_run.sh NO NAME SECONDS      (run from the repository root)
# pcb_shot.py must already run with its input fed from $PCB_CTRL/pcb_cmd.txt and its output in $PCB_CTRL/pcb_out.txt:
#   : > $PCB_CTRL/pcb_cmd.txt; tail -n 0 -f $PCB_CTRL/pcb_cmd.txt | .venv312/Scripts/python.exe tools/pcb_shot.py --out $PCB_OUT > $PCB_CTRL/pcb_out.txt 2>&1 &
# Send "live" first and start only when it answers STEADY at the wanted frequency.
S="${PCB_CTRL:?set PCB_CTRL to the folder holding pcb_cmd.txt and pcb_out.txt}"; OUT="${PCB_OUT:?set PCB_OUT to the test folder}"
echo "$1 $2" >> "$S/pcb_cmd.txt"; sleep 3; tail -1 "$S/pcb_out.txt" | cut -c1-60
.venv312/Scripts/python.exe - "$2" "$3" <<'PY'
import json,os,sys,time
S=r"\\192.168.0.161\RDI_share"; rid=sys.argv[1]; dur=float(sys.argv[2])
req={"command":"record","name":rid,"duration_sec":dur,"save":True}
tmp=os.path.join(S,"requests",rid+".tmp"); json.dump(req,open(tmp,"w",encoding="utf-8")); os.replace(tmp,os.path.join(S,"requests",rid+".json"))
t0=time.time(); print("camera request sent",time.strftime("%H:%M:%S")); p=os.path.join(S,"status",rid+".json"); last=None
while time.time()-t0<dur+60:
    try: st=json.load(open(p,encoding="utf-8"))
    except Exception: st=None
    if st and st.get("state")!=last:
        last=st.get("state"); print("  %.1fs %s"%(time.time()-t0,last), {k:st[k] for k in ("total_images","rdi_file","error","message") if k in st}, st.get("settings",{}).get("framerate_fps","") if last=="recording" else "")
    if last in("done","error"): break
    time.sleep(0.3)
else: print("  camera: no final state")
PY
sleep 3; echo "" >> "$S/pcb_cmd.txt"; sleep 5
sed -n "/RECORDING $2 /,\$p" "$S/pcb_out.txt" | grep -v "^\[" | cut -c1-200
F=$(ls -t "$OUT"/*/$2*.npz | grep -v cl3000 | head -1)
PYTHONIOENCODING=utf-8 .venv312/Scripts/python.exe tools/pcb_axes.py "$F"
