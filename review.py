import uvicorn
from pathlib import Path
from cloud_app import make_app
if __name__=='__main__':
    uvicorn.run(make_app(review=True,private_downloads=Path(__file__).resolve().parent.parent/'Private-Windows-Downloads'),host='127.0.0.1',port=8015,workers=1)
