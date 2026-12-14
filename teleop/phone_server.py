"""Local Wi-Fi smartphone teleop server (touch joystick + IMU orientation)."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LATEST_CMD = {"vx": 0.0, "vy": 0.0, "yaw": 0.0, "gripper": 0.0}
_LOCK = threading.Lock()

PHONE_HTML = """<!DOCTYPE html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>Phone Teleop</title>
<style>
  body{margin:0;background:#0d1017;color:#e8ecf4;font-family:system-ui;display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;touch-action:none}
  #pad{width:240px;height:240px;border-radius:50%;border:2px solid #7aa2ff;background:#161b26;position:relative}
  #stick{width:56px;height:56px;border-radius:50%;background:#7aa2ff;position:absolute;left:92px;top:92px}
  button{margin-top:20px;padding:12px 24px;border-radius:10px;border:none;background:#57c08a;color:#0b0d12;font-weight:700;font-size:16px}
</style></head><body>
<h3>Universal Learning Teleop</h3>
<div id="pad"><div id="stick"></div></div>
<button id="grip">Gripper: OPEN</button>
<pre id="out">vx=0.00 vy=0.00</pre>
<script>
const pad=document.getElementById('pad'), stick=document.getElementById('stick'), out=document.getElementById('out');
let grip=0;
document.getElementById('grip').onclick=(e)=>{grip=1-grip;e.target.textContent=grip?'Gripper: CLOSED':'Gripper: OPEN';send(0,0);};
function send(vx,vy){
  out.textContent=`vx=${vx.toFixed(2)} vy=${vy.toFixed(2)} grip=${grip}`;
  fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({vx,vy,yaw:0,gripper:grip})}).catch(()=>{});
}
pad.addEventListener('pointermove',(e)=>{
  if(e.buttons===0 && e.pointerType==='mouse') return;
  const r=pad.getBoundingClientRect(), cx=r.left+120, cy=r.top+120;
  let dx=Math.max(-90,Math.min(90,e.clientX-cx)), dy=Math.max(-90,Math.min(90,e.clientY-cy));
  stick.style.left=(92+dx)+'px'; stick.style.top=(92+dy)+'px';
  send(-dy/90, dx/90);
});
pad.addEventListener('pointerup',()=>{stick.style.left='92px';stick.style.top='92px';send(0,0);});
</script></body></html>"""


class TeleopHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/cmd":
            with _LOCK:
                body = json.dumps(LATEST_CMD).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        body = PHONE_HTML.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/cmd":
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode() or "{}")
            with _LOCK:
                LATEST_CMD.update(data)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8780)
    args = p.parse_args()
    print(f"Phone teleop UI: http://<your-mac-ip>:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), TeleopHandler).serve_forever()
