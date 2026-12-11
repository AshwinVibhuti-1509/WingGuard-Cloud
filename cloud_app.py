"""Private review and gated read-only cloud distribution of WingGuard R5.
No serial, upload, arbitrary file or persistent mutation endpoint is registered.
"""
from pathlib import Path
import json, math, os, tempfile
from urllib.parse import urlsplit
from fastapi.responses import RedirectResponse
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from studio.api.app import create_app
from studio.api import schemas
from studio.api.lab_r4 import FRF_UNAVAILABLE

ROOT=Path(__file__).resolve().parent
UI=ROOT/'ui'/'dist'
SNAP=ROOT/'snapshots'
MANIFEST=json.loads((ROOT/'evidence-manifest.json').read_text())
IDS={x['id']:x for x in MANIFEST}
PAIR={next(x['id'] for x in MANIFEST if x['group']==g) for g in ('Reference','Modified')}
ALL=set(IDS)
LIB=json.loads((SNAP/'library.json').read_text())

def failure(message, code=422):
    raise HTTPException(code,detail={'message':message})

def load(name):
    return json.loads((SNAP/name).read_text())

def file_id(ident):
    if ident not in IDS: failure('Unknown recorded experiment.',404)
    return ROOT/ident

async def body(req):
    buf=bytearray()
    async for chunk in req.stream():
        buf.extend(chunk)
        if len(buf)>65536: failure('Request exceeds 64 KiB.',413)
    try: data=json.loads(buf,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('non-finite')))
    except (ValueError,RecursionError): failure('Invalid JSON.')
    count=0
    def guard(v,depth=0):
        nonlocal count
        count+=1
        if count>15000 or depth>12: failure('Request too complex.')
        if isinstance(v,(float,int)) and not isinstance(v,bool):
            if abs(v)>1e10 or not math.isfinite(v): failure('Number outside public calculation limits.')
        elif isinstance(v,str) and len(v)>512: failure('Text too long.')
        elif isinstance(v,list):
            for x in v: guard(x,depth+1)
        elif isinstance(v,dict):
            for k,x in v.items(): guard(k,depth+1);guard(x,depth+1)
    if not isinstance(data,dict): failure('Expected a JSON object.')
    guard(data)
    return data

MODELS={'sdof':schemas.SDOFRequest,'modes':schemas.ModesRequest,'spatial':schemas.SpatialRequest,'mac':schemas.MACRequest,'frf':schemas.FRFPrereqRequest}

def make_app(review=False, private_downloads=None):
    app=FastAPI(title='WingGuard Cloud Review',docs_url=None,redoc_url=None,openapi_url=None)
    # Keep the original local engine isolated. Register only explicitly permitted functions below.
    tmp=tempfile.TemporaryDirectory(prefix='wingguard-cloud-')
    old=os.environ.get('WINGGUARD_LAB_DIR'); os.environ['WINGGUARD_LAB_DIR']=str(Path(tmp.name)/'lab')
    try: engine=create_app(data_dir=Path(tmp.name)/'store',geometry_dir=ROOT/'geometry',historical_dir=Path(tmp.name)/'empty',ui_dist_dir=UI)
    finally:
        if old is None: os.environ.pop('WINGGUARD_LAB_DIR',None)
        else: os.environ['WINGGUARD_LAB_DIR']=old
    app.state.temp=tmp
    app.state.engine=engine
    funcs={r.path:r.endpoint for r in engine.routes if hasattr(r,'endpoint') and hasattr(r,'path')}
    @app.middleware('http')
    async def gate(req,call_next):
        if not review and os.getenv('WINGGUARD_PUBLIC_APPROVED')!='YES':
            return JSONResponse({'detail':{'message':'Public release locked pending team, privacy and licensing approval.'}},status_code=403)
        response=await call_next(req)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['X-Frame-Options']='DENY'
        return response
    @app.get('/healthz')
    def healthz(): return {'status':'ok','edition':'recorded-only','review':review}
    @app.get('/api/v1/health')
    def health():
        h=funcs['/api/v1/health'](); h['data_dir_writable']=False;h['components']['pyserial']=False;h['active_port']=None
        return h
    @app.get('/api/v1/trials')
    def trials(): return {'trials':[],'count':0}
    @app.get('/api/v1/analyses')
    def analyses(): return {'analyses':[],'count':0}
    @app.get('/api/v1/setups')
    def setups(): return {'setups':[],'conditions':{}}
    @app.get('/api/v1/reports')
    def reports(): return {'reports':[]}
    @app.get('/api/v1/specimens/{specimen_id}')
    def specimen(specimen_id:str):
        if specimen_id not in ('WingGuard_W01_PLA','W01'): failure('Unknown specimen.',404)
        return funcs['/api/v1/specimens/{specimen_id}'](specimen_id)
    @app.get('/api/v1/specimens/{specimen_id}/mesh')
    def mesh(specimen_id:str):
        if specimen_id not in ('WingGuard_W01_PLA','W01'): failure('Unknown specimen.',404)
        return FileResponse(ROOT/'geometry'/'WingGuard_W01_PLA_review_mm.stl',media_type='model/stl')
    @app.get('/api/v1/specimens/{specimen_id}/markers')
    def markers(specimen_id:str):
        if specimen_id not in ('WingGuard_W01_PLA','W01'): failure('Unknown specimen.',404)
        return {'specimen_id':specimen_id,'markers':[]}
    @app.post('/api/v1/simulations/{kind}')
    async def sim(kind:str,req:Request):
        if kind not in MODELS: failure('Unavailable simulation.',404)
        data=await body(req)
        try: model=MODELS[kind].model_validate(data)
        except ValidationError: failure('Invalid theoretical simulation parameters.')
        if kind=='spatial':
            if max(len(model.x_nodes),len(model.y_nodes))>32 or max(len(model.query_x),len(model.query_y))>101: failure('Grid exceeds cloud limits.')
            model.provenance='SIMULATED_ILLUSTRATIVE_SCALAR_FIELD'
        if kind=='sdof' and model.duration_s*model.fs_hz>20000: failure('Simulation sample limit exceeded.')
        if kind=='mac' and max(len(model.vector_a.values_real),len(model.vector_b.values_real))>128: failure('MAC vector limit exceeded.')
        try:
            result=await run_in_threadpool(funcs['/api/v1/simulations/'+kind],model)
            return JSONResponse(result)
        except (ArithmeticError,ValueError): failure('Simulation outside numerical limits.')
    @app.get('/api/r4/recordings')
    def recordings(): return LIB
    @app.get('/api/r4/recording')
    def recording(id:str): return load('recordings/'+file_id(id).stem+'.json')
    @app.get('/api/r4/recording/raw')
    def raw(id:str):
        p=file_id(id); return FileResponse(p,media_type='text/plain',filename='sanitized-'+p.name)
    @app.get('/api/r4/ports')
    def ports(): return {'pyserial':False,'ports':[],'note':'Cloud cannot access local USB; use desktop edition.'}
    @app.get('/api/r4/capture/status')
    def capture_status(): return {'state':'idle','note':'Cloud is recorded-only.'}
    @app.get('/api/r4/frf')
    def frf(): return FRF_UNAVAILABLE
    @app.post('/api/r4/compare')
    async def compare(req:Request):
        data=await body(req); r=data.get('reference');m=data.get('modified')
        if not isinstance(r,list) or not isinstance(m,list) or not all(isinstance(i,str) and i in IDS for i in r+m): failure('Select recorded evaluation trials.')
        if len(r+m)!=len(set(r+m)) or any(IDS[i]['group']!='Reference' for i in r) or any(IDS[i]['group']!='Modified' for i in m): failure('Invalid condition or duplicate trial.')
        if data.get('mass_g') is not None or data.get('setup'): failure('Cloud review uses archived setup metadata only.')
        ids=set(r+m)
        if ids==ALL:return load('all_trials.json')
        if ids==PAIR:return load('comparison.json')
        failure('Cloud supports the fixed All 24 trials and Original pair comparisons. For custom subsets use the local application.')
    @app.post('/api/r4/report')
    async def report(req:Request):
        d=await body(req); ident=d.get('id')
        if not isinstance(ident,str): failure('Unknown recording.')
        p=file_id(ident); return {'report_url':f'/evaluation_reports/{IDS[ident]["group"]}/{p.stem}/report.html','zip_url':f'/downloads/{p.stem}.zip'}
    @app.get('/wing.svg')
    def wing():return FileResponse(UI/'wing.svg',media_type='image/svg+xml')
    @app.get('/evaluation_reports/comparison/compare_report.pdf')
    @app.get('/evaluation_reports/com10/report.html')
    @app.get('/evidence/offline_verification_R3/index.html')
    def excluded(): return HTMLResponse('<h1>Private evidence omitted</h1><p>This recorded-only review excludes internal hardware logs and original PDFs. See <a href="/evaluation_reports/index.html">sanitized reports</a>.</p>')
    app.mount('/assets',StaticFiles(directory=UI/'assets'))
    app.mount('/geometry',StaticFiles(directory=UI/'geometry'))
    app.mount('/evaluation_reports',StaticFiles(directory=ROOT/'evaluation_reports',html=True))
    app.mount('/downloads',StaticFiles(directory=ROOT/'downloads'))
    @app.get('/cloud-mode.js')
    def script():return FileResponse(UI/'cloud-mode.js',media_type='application/javascript')
    # The download directory is explicitly passed only by the localhost review launcher.
    # The cloud entry point never receives it, even if the files exist on disk.
    approved_download=os.getenv('WINGGUARD_WINDOWS_RELEASE_URL','')
    try:
        parsed=urlsplit(approved_download)
        if parsed.scheme!='https' or not parsed.netloc or parsed.username or parsed.password:
            approved_download=''
    except ValueError:
        approved_download=''
    private=Path(private_downloads).resolve() if review and private_downloads else None
    names={'windows':'WingGuard-R5-Unified-Evaluation.zip','launcher':'WingGuard-Desktop-Launcher.zip'}
    @app.get('/api/launchpad')
    def launchpad():
        return {'review':review,'windows_download':bool((private and (private/names['windows']).is_file()) or (not review and approved_download)), 'launcher_download':bool(private and (private/names['launcher']).is_file())}
    @app.get('/get/{edition}')
    def get_edition(edition:str):
        if edition not in names: failure('Unknown edition.',404)
        if private and (private/names[edition]).is_file():
            return FileResponse(private/names[edition],media_type='application/zip',filename=names[edition])
        if not review and edition=='windows' and approved_download:
            return RedirectResponse(approved_download,status_code=303)
        failure('No approved download configured.',404)
    @app.get('/portal.css')
    def portal_css():return FileResponse(UI/'portal.css',media_type='text/css')
    @app.get('/portal.js')
    def portal_js():return FileResponse(UI/'portal.js',media_type='application/javascript')
    @app.get('/studio')
    def studio_home():return FileResponse(UI/'index.html')
    @app.get('/')
    def home():return FileResponse(UI/'portal.html')
    return app

app=make_app()
