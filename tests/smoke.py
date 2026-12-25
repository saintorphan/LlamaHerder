"""Runs the real window against a real llama-server with a tiny model: launch, chat, image storage, one instance only,
stop, and settings kept over a restart. Usage: smoke.py LLAMA_SERVER MODEL.gguf OUTPUT_DIR"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

server, model, out = (os.path.abspath(p) for p in sys.argv[1:4])
home = tempfile.mkdtemp(prefix="llamaherder tést ")      # a space and a non-English letter, as in many user names
os.environ["HOME"] = os.environ["USERPROFILE"] = home
os.makedirs(out, exist_ok=True)
os.makedirs(os.path.join(home, "models"))
os.makedirs(os.path.join(home, ".config", "llamaherder"))
shutil.copy(model, os.path.join(home, "models", "Tiny-1B-Q4_K_M.gguf"))
PORT = 18080
with open(os.path.join(home, ".config", "llamaherder", "config.json"), "w") as f:
    json.dump({"llama_server": server, "server_port": PORT}, f)

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
import llamaherder as L  # noqa: E402

for box in ("warning", "information", "critical"):
    setattr(L.QMessageBox, box, staticmethod(lambda *a, **k: print("BOX:", a[1:3], flush=True)))
app = L.QApplication([])
L._apply_theme(app, "dark")


def pump(check, seconds, what):
    end = time.time() + seconds
    while not check():
        app.processEvents()
        time.sleep(0.01)
        assert time.time() < end, f"timed out: {what}"


def server_up():
    try:
        with L.urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
            return r.status == 200
    except OSError:
        return False


def say(chat, text):
    before = len(chat.chat["messages"])
    chat.input.setPlainText(text)
    chat.send()
    pump(lambda: chat._thread is None, 90, "reply")
    assert len(chat.chat["messages"]) == before + 2, chat.status.text()
    return chat.chat["messages"][-1]["content"]


print("RAM free MB:", L.local_ram_available_mb(), "| VRAM:", L.local_vram(), flush=True)
assert L.local_ram_available_mb() > 100

# a process that looks like the renderer is found, and nothing else is
fake = os.path.join(home, "wgp.py")
with open(fake, "w") as f:
    f.write("import time; time.sleep(60)")
assert not L.renderer_running(["wgp.py"])
p = subprocess.Popen([sys.executable, fake])
pump(lambda: L.renderer_running(["wgp.py"]), 10, "renderer found")
p.kill()
p.wait()
print("renderer detection ok", flush=True)

one = L.SingleInstance()
assert one.first
w = L.LauncherWindow(L._load_config())
w.show()
shown = []
one.listen(lambda: shown.append(1))
two = subprocess.Popen([sys.executable, os.path.join(root, "llamaherder.py")], env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, sys.path))))
pump(lambda: shown and two.poll() is not None, 40, "second start shows the first window and exits")
assert two.returncode == 0
print("single instance ok", flush=True)

assert w._model_name() == "Tiny-1B-Q4_K_M.gguf", w._model_name()
w._on_launch()
assert w.server_proc, w.status_label.text()
pid = w.server_proc.pid
pump(server_up, 90, "server start: " + w.status_label.text())
print("server up", flush=True)
c = w.chat
reply = say(c, "Once upon a time")
print("reply:", repr(reply[:80]), "|", c.status.text(), flush=True)
assert reply.strip()
c.notes_edit.setPlainText("Zoë is tall — ok")
pump(lambda: not c._save_timer.isActive(), 10, "notes saved")
say(c, "héllo ✓")

image = L.QImage(3000, 1000, L.QImage.Format_RGB32)
image.fill(0x3366CC)
folder = L.image_folder(c.chat)
name = L.store_image(image, folder)
assert os.path.isfile(os.path.join(folder, name))
app.processEvents()
w.grab().save(os.path.join(out, "window.png"))
w.slide.set_open(True)
opened = time.time()
pump(lambda: time.time() > opened + 1.5, 5, "panel")
w.grab().save(os.path.join(out, "controls.png"))

w._on_stop()
pump(lambda: not server_up(), 20, "server stop")
print("stop ok", flush=True)
w._on_launch()
pump(server_up, 90, "second server start")
if L.WINDOWS and os.environ.get("CI"):
    w._on_unload()                      # kills every llama-server on the machine, so not on a developer's own
else:
    w._on_stop()
pump(lambda: not server_up(), 20, "unload")
w._tray = None
chat_id, count = c.chat["id"], len(c.chat["messages"])
w.close()

again = L.LauncherWindow(L._load_config())
again._tray = None
assert again._model_name() == "Tiny-1B-Q4_K_M.gguf"
assert again.chat.chat["id"] == chat_id and len(again.chat.chat["messages"]) == count
assert again.chat.chat["notes"] == "Zoë is tall — ok"
assert again.chat.chat["messages"][2]["content"] == "héllo ✓"
again.close()
print("restart ok\nPASS", flush=True)
os._exit(0)
