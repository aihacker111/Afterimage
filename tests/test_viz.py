"""Live viewer: telemetry snapshots are complete and JSON-safe, the server streams them."""
import base64
import json
import urllib.request

from wmctta.agent import Agent
from wmctta.data.synthetic import SyntheticStream
from wmctta.viz.server import Control, LiveServer
from wmctta.viz.telemetry import Telemetry


def _snaps(cfg, wm, n=6, method="ours"):
    agent = Agent(cfg.override([f'online.method="{method}"']), wm)
    tel = Telemetry(agent, img_width=96)
    out = []
    for frame, tgt in SyntheticStream(cfg.experts.img_h, cfg.experts.img_w, [("night", n)], seed=0):
        out.append(json.loads(json.dumps(tel.snapshot(frame, agent.step(frame), tgt))))
    return out


def test_snapshot_contents(cfg, wm):
    snaps = _snaps(cfg, wm)
    s = snaps[-1]
    assert s["img"].startswith("data:image/jpeg;base64,")
    assert s["t"] == len(snaps) and s["domain"] == "night"
    cells = base64.b64decode(s["bev"]["cells"])
    assert len(cells) == s["bev"]["nx"] * s["bev"]["ny"]
    assert all((c & 3) in (0, 1, 2) for c in cells)
    n_raw = len(s["raw"])
    assert all(len(f) == 7 for f in s["fused"])
    assert all(f[6] == (i >= n_raw) for i, f in enumerate(s["fused"]))  # coasting boxes come after raw ones
    b = s["brain"]
    assert len(b["genome"]) == cfg.core.n_slots and b["budget"] > 0
    assert {"op", "src", "mask"} <= set(b["genome"][0])
    assert s["learn"] is not None and "paused" in s["learn"]


def test_snapshot_without_world_model(cfg, wm):
    s = _snaps(cfg, wm, n=3, method="raw")[-1]
    assert s["brain"] is None and s["learn"] is None and s["events"] == []
    assert len(s["fused"]) == len(s["raw"])


def test_server_routes(cfg, wm):
    control = Control(0)
    server = LiveServer("127.0.0.1", 0, control)
    port = server.httpd.server_address[1]
    server.start()
    try:
        for s in _snaps(cfg, wm, n=3):
            server.publish(s)
        base = f"http://127.0.0.1:{port}"
        assert b"Afterimage" in urllib.request.urlopen(base + "/").read()
        back = json.loads(urllib.request.urlopen(base + "/backlog").read())
        assert len(back["history"]) == 3 and "img" not in back["history"][0]
        st = json.loads(urllib.request.urlopen(base + "/control?cmd=pause&fps=5").read())
        assert st == {"paused": True, "fps": 5.0} and control.paused
        with urllib.request.urlopen(base + "/stream", timeout=5) as r:
            line = r.readline()
        assert line.startswith(b"data: ") and json.loads(line[6:])["t"] == 3
    finally:
        server.close()
