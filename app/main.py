from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
import io, numpy as np
from app.model import inspect_array, get_model, make_image
app=FastAPI(title="InspectAI Pro",description="Industrial quality inspection AI by Syed Hammad Ali",version="1.0.0")
@app.get("/health")
def health(): return {"status":"ok","service":"InspectAI Pro"}
@app.get("/metrics")
def metrics(): return get_model()[1]
@app.post("/inspect")
async def inspect(file:UploadFile=File(...)):
    try: img=Image.open(io.BytesIO(await file.read())).convert("RGB").resize((64,64))
    except Exception: raise HTTPException(400,"Invalid image file")
    return inspect_array(np.array(img))
@app.get("/demo/{kind}")
def demo(kind:str):
    rng=np.random.default_rng(7); return inspect_array(make_image(rng,1 if kind=="defect" else 0))
@app.get("/",response_class=HTMLResponse)
def home(): return """<html><head><title>InspectAI Pro</title><style>body{font-family:Arial;background:#07140f;color:#eafff3;text-align:center;padding:50px}button{background:#00c853;color:white;border:0;padding:14px 28px;border-radius:10px;font-size:18px}</style></head><body><h1>InspectAI Pro</h1><p>Industrial Quality Inspection AI — PASS / DEFECT in milliseconds</p><input type=file id=f accept=image/*><br><br><button onclick=go()>Inspect Product</button><pre id=o></pre><script>async function go(){let d=new FormData();d.append('file',f.files[0]);let r=await fetch('/inspect',{method:'POST',body:d});o.textContent=JSON.stringify(await r.json(),null,2)}</script></body></html>"""
