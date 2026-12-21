import os
import re
import uuid
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, request, render_template_string, send_file
from werkzeug.utils import secure_filename
import imageio_ffmpeg

BASE = Path(__file__).resolve().parent
RAW_VIDEO = BASE / "raw_video.mp4"
WORK = Path("/tmp/dp_video_work")
OUTPUTS = Path("/tmp/dp_video_outputs")
WORK.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

HTML = r'''
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Username + DP Video Generator</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101318;color:#f4f6fa;font:15px system-ui,-apple-system,Segoe UI,sans-serif}
main{width:min(620px,100%);margin:auto;padding:22px 14px 50px}h1{font-size:28px;margin:0 0 5px}.muted{color:#aeb7c6}
.card{margin-top:18px;padding:18px;border:1px solid #2b3442;border-radius:16px;background:#1a1f28;box-shadow:0 10px 30px #0003}
label{display:grid;gap:7px;font-weight:700;margin:14px 0}input{width:100%;padding:11px;border-radius:9px;border:1px solid #3b4758;background:#0f1218;color:#fff}
button{width:100%;margin-top:10px;padding:13px;border:0;border-radius:10px;background:#4d70ed;color:white;font-weight:800;font-size:16px;cursor:pointer}button:disabled{opacity:.5}
progress{width:100%;margin-top:14px}.status{min-height:22px;color:#c6d0de}.result-video{display:block;width:100%;margin-top:15px;border-radius:12px;background:#000}.download{display:block;margin-top:15px;padding:13px;text-align:center;border-radius:10px;background:#249b68;color:white;text-decoration:none;font-weight:800}
.note{font-size:12px;color:#aeb7c6;line-height:1.5}
</style></head>
<body><main>
<h1>Username + DP Video Generator</h1>
<p class="muted">Upload a DP, enter a username, and generate the edited video.</p>
<section class="card">
<form id="form">
<label>DP image<input id="dp" name="dp" type="file" accept="image/*" required></label>
<label>Username<input id="username" name="username" type="text" value="_its_arohi_2198" maxlength="40" required></label>
<button id="button" type="submit">Generate Video</button>
</form>
<progress id="progress" hidden max="1" value="0"></progress>
<p id="status" class="status">Ready. The source video is raw_video.mp4.</p>
<div id="result"></div>
<p class="note">Processing happens on the Python server. Keep this page open until the MP4 is ready.</p>
</section>
<script>
const form=document.querySelector('#form'),button=document.querySelector('#button'),status=document.querySelector('#status'),progress=document.querySelector('#progress'),result=document.querySelector('#result');
form.addEventListener('submit',async(e)=>{
 e.preventDefault(); button.disabled=true; progress.hidden=false; progress.value=.05; result.innerHTML=''; status.textContent='Uploading and starting render…';
 const body=new FormData(form);
 try{const r=await fetch('/generate',{method:'POST',body}); if(!r.ok){let msg='Generation failed';try{msg=(await r.json()).error||msg}catch(e){}throw new Error(msg)} const blob=await r.blob(); const url=URL.createObjectURL(blob); progress.value=1; status.textContent='Video ready. Preview it first, then download.'; result.innerHTML=`<video class="result-video" controls playsinline src="${url}"></video><a class="download" download="generated_video.mp4" href="${url}">Download generated MP4</a>`;}
 catch(err){status.textContent=err.message;}
 finally{button.disabled=false;}
});
</script></main></body></html>
'''


def run(cmd):
    cmd = list(cmd)
    if cmd and cmd[0] == "ffmpeg":
        cmd[0] = FFMPEG_BIN
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def get_fps(video):
    # The bundled raw_video.mp4 is the fixed 1903500/63653 (~29.904 fps) source.
    # Avoid ffprobe because Vercel does not provide it by default.
    return "1903500/63653"


def extract_frames(video, directory):
    directory.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vsync", "0", str(directory / "%04d.png")])


def ecc_refine(Hs, frames, ref_gray, box):
    x0, y0, x1, y1 = box
    template = ref_gray[y0:y1, x0:x1].astype(np.float32)
    Sc = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)

    def corr(H, gray):
        w = cv2.warpPerspective(gray, H, (478, 850), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        a = w[y0:y1, x0:x1].astype(float)
        b = template.astype(float)
        a -= a.mean(); b -= b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))

    for i in sorted(Hs):
        gray = cv2.cvtColor(cv2.imread(str(frames / f"{i:04d}.png")), cv2.COLOR_BGR2GRAY)
        best = (corr(Hs[i], gray), Hs[i])
        try:
            W0 = Hs[i] @ Sc; W0 /= W0[2, 2]
            _, W = cv2.findTransformECC(template, gray.astype(np.float32), W0.astype(np.float32).copy(), cv2.MOTION_HOMOGRAPHY, crit, None, 5)
            Hn = W.astype(float) @ np.linalg.inv(Sc)
            score = corr(Hn, gray)
            if score > best[0]: best = (score, Hn)
        except cv2.error:
            pass
        Hs[i] = best[1]
    return Hs


def track_username(frames):
    ref_i = 150
    ref = cv2.imread(str(frames / f"{ref_i:04d}.png"))
    g0 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(g0); mask[250:700, 45:350] = 255
    sift = cv2.SIFT_create(4000, contrastThreshold=0.01)
    k0, d0 = sift.detectAndCompute(g0, mask)
    bf = cv2.BFMatcher(); result = {}
    for i in range(20, 330):
        im = cv2.imread(str(frames / f"{i:04d}.png"))
        if im is None: continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); k, d = sift.detectAndCompute(g, None)
        if d is None: continue
        matches = bf.knnMatch(d0, d, k=2)
        good = [a for a, b in (x for x in matches if len(x) == 2) if a.distance < .75 * b.distance]
        if len(good) < 12: continue
        src = np.float32([k0[a.queryIdx].pt for a in good]); dst = np.float32([k[a.trainIdx].pt for a in good])
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if H is None: continue
        w = cv2.warpPerspective(im, H, (478, 850), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        a = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)[431:447, 145:272].astype(float)
        b = g0[431:447, 145:272].astype(float); a -= a.mean(); b -= b.mean()
        ncc = (a*b).sum() / np.sqrt((a*a).sum()*(b*b).sum()+1e-9)
        if 29 <= i <= 283 and ncc > .6: result[i] = H
    if 76 in result and 78 in result: result[77] = (result[76] + result[78]) / 2
    for i in range(28, 23, -1):
        a = cv2.imread(str(frames / f"{i+1:04d}.png")); b = cv2.imread(str(frames / f"{i:04d}.png"))
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        s = cv2.SIFT_create(3000, contrastThreshold=.01)
        ka, da = s.detectAndCompute(ga, (ga > 150).astype(np.uint8)*255); kb, db = s.detectAndCompute(gb, None)
        if da is None or db is None: continue
        mm = bf.knnMatch(da, db, k=2); good = [x for x,y in (z for z in mm if len(z)==2) if x.distance < .75*y.distance]
        if len(good) >= 8:
            G, _ = cv2.findHomography(np.float32([ka[x.queryIdx].pt for x in good]), np.float32([kb[x.trainIdx].pt for x in good]), cv2.RANSAC, 2.0)
            if G is not None and i+1 in result: result[i] = G @ result[i+1]
    return ecc_refine(result, frames, g0, (125,414,350,458))


def track_feed(frames):
    ref_i = 350
    ref = cv2.imread(str(frames / f"{ref_i:04d}.png")); g0 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(g0); mask[245:715,138:358] = 255
    sift = cv2.SIFT_create(4000, contrastThreshold=.01); k0, d0 = sift.detectAndCompute(g0, mask); bf = cv2.BFMatcher()
    regions = {"top": (138,296,212,364), "bot": (292,686,356,714)}; result = {}
    crit = (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
    for i in range(276,424):
        im = cv2.imread(str(frames / f"{i:04d}.png")); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        k,d = sift.detectAndCompute(g,None)
        if d is None: continue
        mm=bf.knnMatch(d0,d,k=2); good=[a for a,b in (x for x in mm if len(x)==2) if a.distance<.75*b.distance]
        if len(good)<12: continue
        H,inl=cv2.findHomography(np.float32([k0[a.queryIdx].pt for a in good]),np.float32([k[a.trainIdx].pt for a in good]),cv2.RANSAC,2.0)
        if H is None: continue
        record={}
        for name,box in regions.items():
            x0,y0,x1,y1=box; tpl=g0[y0:y1,x0:x1].astype(np.float32); Sc=np.array([[1,0,x0],[0,1,y0],[0,0,1]],float)
            def score(Hm):
                w=cv2.warpPerspective(g,Hm,(478,850),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)[y0:y1,x0:x1].astype(float); a=w-w.mean(); b=tpl-tpl.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1e-9)
            best=(score(H),H)
            try:
                W0=H@Sc; W0/=W0[2,2]; _,W=cv2.findTransformECC(tpl,g.astype(np.float32),W0.astype(np.float32).copy(),cv2.MOTION_HOMOGRAPHY,crit,None,5); Hn=W.astype(float)@np.linalg.inv(Sc); c=score(Hn)
                if c>best[0]: best=(c,Hn)
            except cv2.error: pass
            record[name]=best[1]
        result[i]=record
    return result


def make_dp_patch(image_path):
    img = cv2.imread(str(image_path))
    if img is None: raise ValueError("Could not read DP image")
    h,w=img.shape[:2]; side=min(h,w); img=img[(h-side)//2:(h-side)//2+side,(w-side)//2:(w-side)//2+side]
    return img


def render(video_path, dp_path, username, output_path):
    job = WORK / uuid.uuid4().hex; frames=job/"all"; out=job/"out"; frames.mkdir(parents=True); out.mkdir()
    try:
        extract_frames(video_path, frames); fps=get_fps(video_path)
        Huser=track_username(frames); Hfeed=track_feed(frames); dp=make_dp_patch(dp_path)
        font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font=ImageFont.truetype(font_path, int(10.6*8))
        # Render username mask in reference coordinates.
        PAD=4; X0,Y0,X1,Y1=136,427,284,452; S=8
        img=Image.new('L',(478*S,850*S),0); ImageDraw.Draw(img).text((145.3*S,440.2*S),username,font=font,fill=255,anchor='ls')
        text_mask=np.array(img.crop((X0*S,Y0*S,X1*S,Y1*S)).resize((X1-X0,Y1-Y0),Image.Resampling.LANCZOS)).astype(float)/255
        alpha=np.zeros((Y1-Y0,X1-X0)); alpha[PAD:-PAD,PAD:-PAD]=1; alpha=cv2.GaussianBlur(alpha,(0,0),.7)
        Sm=np.array([[1,0,X0],[0,1,Y0],[0,0,1]],float)
        for i in range(1,424):
            im=cv2.imread(str(frames/f"{i:04d}.png"));
            if im is None: continue
            if i in Huser:
                H=Huser[i]; W=cv2.warpPerspective(im,H,(478,850),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_CUBIC); crop=W[Y0:Y1,X0:X1]; strip=np.median(W[Y0:Y1,290:332].astype(float),1); bg=np.repeat(strip[:,None,:],X1-X0,1)
                lum=crop.astype(float).mean(2); bgl=bg.mean(2); lm=cv2.medianBlur(np.clip(lum,0,255).astype(np.uint8),9).astype(float); f=np.clip((.80*bgl-lm)/(.80*bgl-20),0,1); f[f<.12]=0; f=cv2.GaussianBlur(f.astype(np.float32),(0,0),.8)
                patch=bg*(1-text_mask[...,None]*.85)+bg*.60*(text_mask[...,None]*.85); patch=patch*(1-f[...,None])+np.array([18,18,20])*f[...,None]; M=H@Sm; P=cv2.warpPerspective(cv2.GaussianBlur(patch.astype(np.float32),(0,0),.45),M,(478,850),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); A=cv2.warpPerspective(alpha.astype(np.float32),M,(478,850),flags=cv2.INTER_LINEAR)[...,None]; im=(im*(1-A)+P*A).clip(0,255).astype(np.uint8)
            if i in Hfeed and i>=284:
                for name,cx,cy,r in [('top',169.,329.3,22.2),('bot',336.,697.3,8.5)]:
                    H=Hfeed[i][name]; box=(140,296,212,364) if name=='top' else (318,682,354,712); x0,y0,x1,y1=box; bw,bh=x1-x0,y1-y0; patch=cv2.resize(dp,(bw,bh),interpolation=cv2.INTER_AREA).astype(np.float32); yy,xx=np.ogrid[:bh,:bw]; al=(((xx+x0-cx)**2+(yy+y0-cy)**2)<=(r*.94)**2).astype(np.float32); al=cv2.GaussianBlur(al,(0,0),.7)[...,None]; M=H@np.array([[1,0,x0],[0,1,y0],[0,0,1]],float); P=cv2.warpPerspective(patch,M,(478,850),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); A=cv2.warpPerspective(al,M,(478,850),flags=cv2.INTER_LINEAR)[...,None]; im=(im*(1-A)+P*A).clip(0,255).astype(np.uint8)
            cv2.imwrite(str(out/f"{i:04d}.png"),im)
        run(["ffmpeg","-v","error","-y","-framerate",fps,"-i",str(out/"%04d.png"),"-i",str(video_path),"-map","0:v:0","-map","1:a?","-c:v","libx264","-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-c:a","copy","-movflags","+faststart",str(output_path)])
    finally:
        shutil.rmtree(job,ignore_errors=True)


@app.get('/')
def index():
    return render_template_string(HTML)


@app.post('/generate')
def generate():
    if not RAW_VIDEO.exists(): return {"error":"raw_video.mp4 is missing beside app.py"},400
    dp=request.files.get('dp'); username=request.form.get('username','').strip()
    if not dp or not username: return {"error":"DP image and username are required"},400
    if not re.fullmatch(r'[A-Za-z0-9._-]{1,40}',username): return {"error":"Username can contain only letters, numbers, dot, underscore and hyphen"},400
    job=uuid.uuid4().hex; dp_path=WORK/f"{job}_{secure_filename(dp.filename or 'dp.jpg')}"; output=OUTPUTS/f"{job}.mp4"; dp.save(dp_path)
    try:
        render(RAW_VIDEO,dp_path,username,output)
        return send_file(output, mimetype="video/mp4", as_attachment=False, download_name="generated_video.mp4")
    except Exception as e:
        return {"error":f"Render failed: {e}"},500
    finally:
        dp_path.unlink(missing_ok=True)


@app.get('/download/<name>')
def download(name):
    safe=secure_filename(name)
    if safe!=name: return "Invalid file",400
    path=OUTPUTS/safe
    if not path.exists(): return "Not found",404
    return send_file(path,as_attachment=True,download_name="generated_video.mp4",mimetype="video/mp4")


if __name__ == '__main__':
    if not RAW_VIDEO.exists(): print('WARNING: place raw_video.mp4 beside app.py')
    app.run(host='0.0.0.0',port=int(os.environ.get('PORT','5000')),debug=False)
