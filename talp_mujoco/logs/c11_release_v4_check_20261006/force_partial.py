import importlib.util, json, os, time
from pathlib import Path
source=Path('talp_c11_kaggle.py').resolve()
spec=importlib.util.spec_from_file_location('c11_resume',source)
c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
config=json.loads(Path('partial_fakeclock.json').read_text(encoding='utf-8'))
original=time.monotonic; start=original(); ticks=[0]
def clock():
 ticks[0]+=.01
 return start+ticks[0]
expected=c.code_fingerprint()
time.monotonic=clock
assert c.code_fingerprint()==expected
c.main(config)
