# Android entry point (python-for-android "webview" bootstrap):
# starts the bot's Flask server on 127.0.0.1:5000 and the app window shows it in a WebView.
import os, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ANDROID_PRIVATE") or HERE   # writable app folder (results / state / cache live here)
os.chdir(DATA)
sys.path.insert(0, HERE)

import quantbot_india as q  # noqa: E402

for lane in q.LN.values():  # resume a lane's paper bot if the app was closed while it was running
    d = lane.load()
    if d and d.get("was_running") and d.get("cfg"):
        threading.Thread(target=lane.bot_worker, args=(d["cfg"],), daemon=True).start()

q.app.run(host="127.0.0.1", port=5000, threaded=True, use_reloader=False)
