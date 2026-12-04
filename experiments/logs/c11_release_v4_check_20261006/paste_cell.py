from pathlib import Path
import sys
source=Path('talp_c11_kaggle.py').read_text(encoding='utf-8')
sys.argv=['ipykernel_launcher.py','-f','kernel-paste.json','--irrelevant']
namespace={'__name__':'__main__','In':[source]}
exec(compile(source,'<kaggle-cell>','exec'),namespace)
assert '__file__' not in namespace
assert namespace['source_text']()==source
assert namespace['torch'].get_default_device().type=='cpu'
