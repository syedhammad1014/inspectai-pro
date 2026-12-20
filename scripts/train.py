import json,sys; sys.path.insert(0,'.')
from app.model import train
m,metrics=train(); print(json.dumps(metrics,indent=2)); json.dump(metrics,open('metrics.json','w'),indent=2)
