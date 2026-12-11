
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.environ.get("ANDROID_PRIVATE") or HERE

os.chdir(DATA)
sys.path.insert(0, HERE)

import quantbot_india as q

# Resume paper-trading workers when saved state says they were running.
for lane in q.LN.values():
    d = lane.load()

    if d and d.get("was_running") and d.get("cfg"):
        threading.Thread(
            target=lane.bot_worker,
            args=(d["cfg"],),
            daemon=True
        ).start()

q.app.run(
    host="127.0.0.1",
    port=5000,
    threaded=True,
    use_reloader=False
)
