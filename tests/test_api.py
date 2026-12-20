from fastapi.testclient import TestClient
from app.main import app
from app.model import make_image, inspect_array
import numpy as np, io
from PIL import Image
c=TestClient(app)
def test_health(): assert c.get("/health").json()["status"]=="ok"
def test_metrics():
    m=c.get("/metrics").json(); assert m["accuracy"]>0.9 and m["samples"]==2000
def test_demo_defect(): assert c.get("/demo/defect").json()["result"] in ("DEFECT","PASS")
def test_inspect_upload():
    buf=io.BytesIO(); Image.fromarray(make_image(np.random.default_rng(1),1)).save(buf,format="PNG")
    r=c.post("/inspect",files={"file":("x.png",buf.getvalue(),"image/png")}); assert r.status_code==200 and "defect_probability" in r.json()
def test_invalid(): assert c.post("/inspect",files={"file":("x.txt",b"hi","text/plain")}).status_code==400
def test_model_direct():
    r=inspect_array(make_image(np.random.default_rng(3),0)); assert 0<=r["confidence"]<=1
